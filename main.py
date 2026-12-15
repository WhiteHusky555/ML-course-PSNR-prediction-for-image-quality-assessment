"""Запуск пайплайна: загрузка данных, кросс-валидация моделей, сабмит лучшей из них."""
import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.combinations import add_combinations
from src.data import attach_features, check_feature_table, feature_columns, load_data
from src.ensemble import PREDICTION_PREFIX, read_predictions
from src.features import extract_features, find_images
from src.models import build_model, expand_grid, model_columns, uses_images
from src.tuning import tune_models
from src.validation import cross_validate, make_folds

FEATURE_FLOAT_FORMAT = "%.7g"


def prepare_feature_table(features_config, names, id_column):
    """Читает готовую таблицу признаков или пересчитывает её по изображениям."""
    path = Path(features_config["table"])
    if features_config["recompute"]:
        table = extract_features(names, features_config["images_dir"], id_column)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format=FEATURE_FLOAT_FORMAT)
    else:
        table = pd.read_csv(path)
    check_feature_table(table, names, id_column)
    combinations = features_config.get("combinations", False)
    if not isinstance(combinations, bool):
        raise ValueError("features.combinations должен быть true или false")
    if combinations:
        table = add_combinations(table)
        check_feature_table(table, names, id_column)
    return table


def attach_predictions(train, test, files, id_column):
    """Добавляет прогнозы базовых моделей как столбцы для ансамбля: out-of-fold на train, прогнозы на test.

    Out-of-fold прогнозы должны быть получены на тех же фолдах, на которых оценивается ансамбль:
    тогда прогноз каждой строки train сделан моделью, которая эту строку не видела.
    """
    oof, test_predictions = read_predictions(files, id_column)
    train = train.merge(oof, on=id_column, how="left", validate="one_to_one")
    test = test.merge(test_predictions, on=id_column, how="left", validate="one_to_one")
    added = [column for column in oof.columns if column != id_column]
    if train[added].isna().any().any() or test[added].isna().any().any():
        raise ValueError("Прогнозы базовых моделей есть не для всех изображений train или test")
    return train, test


def config_folds(config, train, target, seed):
    """Разбиение на фолды по разделу validation с заданным seed."""
    validation = config["validation"]
    return make_folds(train, target, validation["n_splits"], validation["n_bins"], seed, validation.get("group", True))


def evaluate_models(models, folds, train, test, columns, target):
    """Оценивает модели на общих фолдах.

    Возвращает таблицу по возрастанию MAE и для каждой модели пару из out-of-fold предсказаний
    на train и среднего прогноза моделей фолдов на test.
    """
    rows, predictions = [], {}
    for name, spec in models.items():
        scores = cross_validate(lambda: build_model(spec), train, model_columns(spec, columns), folds, target,
                                spec.get("fold_jobs", 1), test)
        print(f"{name}: MAE {scores['mae']:.4f}", flush=True)
        by_variant = {f"mae_{variant}": mae for variant, mae in scores["mae_by_variant"].items()}
        rows.append({"model": name, "mae": scores["mae"], "fold_std": scores["fold_std"],
                     "train_mae": scores["train_mae"], **by_variant})
        predictions[name] = scores["predictions"], scores["test_predictions"]
    return pd.DataFrame(rows).sort_values("mae", ignore_index=True), predictions


def save_predictions(predictions, train, test, id_column, target, output_dir):
    """Сохраняет out-of-fold предсказания и прогнозы на test всех моделей: по столбцу на модель."""
    oof = train[[id_column, target]].assign(**{name: values for name, (values, _) in predictions.items()})
    test_table = test[[id_column]].assign(**{name: values for name, (_, values) in predictions.items()})
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    test_table.to_csv(output_dir / "test_predictions.csv", index=False)


def average_over_seeds(tables):
    """Усредняет таблицы результатов, полученные на разных разбиениях.

    При нескольких разбиениях добавляется столбец seed_std — разброс MAE между ними.
    """
    if len(tables) == 1:
        return tables[0]
    combined = pd.concat(tables).groupby("model", sort=False)
    results = combined.mean().assign(seed_std=combined["mae"].std())
    return results.sort_values("mae").reset_index()


def run(config):
    """Выполняет пайплайн и сохраняет таблицу результатов и сабмит лучшей модели."""
    id_column = config["data"]["id_column"]
    target = config["data"]["target"]
    train, test = load_data(config["data"])
    names = pd.concat([train[id_column], test[id_column]], ignore_index=True)
    table = prepare_feature_table(config["features"], names, id_column)
    train = attach_features(train, table, id_column)
    test = attach_features(test, table, id_column)
    if "predictions" in config:
        train, test = attach_predictions(train, test, config["predictions"], id_column)
    columns = feature_columns(train, id_column, target)

    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = config["features"]["images_dir"]
    models = {name: {**spec, "params": {**spec.get("params", {}), "images_dir": images_dir}} if uses_images(spec)
              else spec for name, spec in expand_grid(config["models"]).items()}
    seeds = [config["validation"]["seed"]]
    if "tuning" in config:
        # Параметры ищутся на фолдах основного seed, а модели сравниваются на фолдах других seed,
        # чтобы оценка подобранных моделей не была завышена отбором по тем же разбиениям.
        search_folds = config_folds(config, train, target, seeds[0])
        models.update(tune_models(models, train, columns, search_folds, target, config["tuning"], seeds[0],
                                  output_dir))
        seeds = config["tuning"]["check_seeds"]
    evaluated = [evaluate_models(models, config_folds(config, train, target, seed), train, test, columns, target)
                 for seed in seeds]
    results = average_over_seeds([table for table, _ in evaluated])
    # Прогнозы сохраняются по первому разбиению: на нём модели обучены, и out-of-fold предсказания согласованы.
    predictions = evaluated[0][1]
    save_predictions(predictions, train, test, id_column, target, output_dir)
    # Сабмит — среднее прогнозов моделей пяти фолдов лучшей модели: отдельное обучение на всём train не нужно.
    submission = test[[id_column]].assign(**{target: predictions[results.loc[0, "model"]][1]})

    results.to_csv(output_dir / "results.csv", index=False)
    submission.to_csv(output_dir / "submission.csv", index=False)
    return results


def archived_inputs(config):
    """Метки и порядок строк берём из тех же CSV, на которых получен результат прогона 11."""
    archive = Path("runs/11-features")
    data = config["data"]
    key, target = data["id_column"], data["target"]
    train, test = load_data({**data, "dir": archive, "train_file": "oof_base.csv", "test_file": "test_base.csv"})
    files = [{"oof": archive / "oof_base.csv", "test": archive / "test_base.csv"}, *config["predictions"][1:]]
    return attach_predictions(train[[key, target, "source", "variant"]], test[[key]], files, key)


def retrain_inputs(config, data_dir):
    """Проверяет входы до обучения и выбирает пять табличных моделей и две EfficientNetB0."""
    key = config["data"]["id_column"]
    train, test = load_data({**config["data"], "dir": data_dir})
    names = pd.concat([train[key], test[key]], ignore_index=True)
    find_images(names, data_dir)
    table = prepare_feature_table(config["features"], names, key)
    models = load_config("experiments/ensemble_base.yaml")["models"]
    cnn = load_config("experiments/cnn.yaml")["models"]
    for name in ("cnn_efficientnet", "cnn_efficientnet_crop"):
        models[name] = {**cnn[name], "params": {**cnn[name]["params"], "images_dir": data_dir}}
    return attach_features(train, table, key), attach_features(test, table, key), models


def run_best_ensemble(*, retrain=False, seeds=None, data_dir="data"):
    """Воспроизводит прогон 11 или заново обучает ансамбль на каждом групповом разбиении."""
    config = load_config("experiments/ensemble.yaml")
    key, target = config["data"]["id_column"], config["data"]["target"]
    name = "stacking_predictions"
    stack = config["models"][name]
    root = Path("outputs/best_ensemble") / ("retrain" if retrain else "archived")
    fold_seed = config["validation"]["seed"]
    stack_seed = stack["params"]["random_state"]
    if retrain:
        train, test, models = retrain_inputs(config, data_dir)
        columns = feature_columns(train, key, target)
        runs = [(seed, stack_seed) for seed in (seeds or [fold_seed])]
    else:
        train, test = archived_inputs(config)
        runs = [(fold_seed, seed) for seed in (seeds or [stack_seed])]

    scores = []
    for fold_seed, stack_seed in runs:
        print(f"Разбиение: seed {fold_seed}, стекер: seed {stack_seed}", flush=True)
        folds = config_folds(config, train, target, fold_seed)
        run_dir = root / (f"fold_seed_{fold_seed}" if retrain else f"stack_seed_{stack_seed}")
        run_dir.mkdir(parents=True, exist_ok=True)
        stack_train, stack_test = train, test
        if retrain:
            base_results, base = evaluate_models(models, folds, train, test, columns, target)
            base_dir = run_dir / "base"
            base_dir.mkdir(exist_ok=True)
            base_results.to_csv(base_dir / "results.csv", index=False)
            save_predictions(base, train, test, key, target, base_dir)
            stack_train = train.assign(**{PREDICTION_PREFIX + k: oof for k, (oof, _) in base.items()})
            stack_test = test.assign(**{PREDICTION_PREFIX + k: pred for k, (_, pred) in base.items()})

        inputs = model_columns(stack, stack_train.columns)
        if len(inputs) != 7:
            raise ValueError("Для стекинга прогона 11 нужны прогнозы семи моделей")
        model = {**stack, "params": {**stack["params"], "random_state": stack_seed}}
        results, predictions = evaluate_models({name: model}, folds, stack_train, stack_test, inputs, target)
        save_predictions(predictions, train, test, key, target, run_dir)
        test[[key]].assign(**{target: predictions[name][1]}).to_csv(
            run_dir / "submission.csv", index=False, lineterminator="\n")
        results.to_csv(run_dir / "results.csv", index=False)
        scores.append({"fold_seed": fold_seed, "stack_seed": stack_seed, **results.iloc[0].to_dict()})
        print(f"Сабмит сохранён в {run_dir / 'submission.csv'}", flush=True)

    per_seed = pd.DataFrame(scores)
    per_seed.to_csv(root / "seed_results.csv", index=False)
    metrics = ["count", "mean", "min", "max"]
    if len(scores) > 1:
        metrics.append("std")
    summary = per_seed["mae"].agg(metrics)
    summary.to_frame().T.to_csv(root / "seed_summary.csv", index=False)
    print(summary.to_string())
    return per_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", default="config.yaml", help="путь к файлу конфигурации")
    mode.add_argument("--best-ensemble", action="store_true", help="воспроизвести стекинг прогона 11")
    parser.add_argument("--retrain", action="store_true", help="переобучить все модели ансамбля")
    parser.add_argument("--seeds", nargs="+", type=int, help="seed групповых разбиений при --retrain")
    parser.add_argument("--stack-seeds", nargs="+", type=int, help="seed стекера на архивных прогнозах")
    parser.add_argument("--data-dir", help="каталог меток и изображений при --retrain")
    args = parser.parse_args()
    if args.retrain or args.seeds or args.stack_seeds or args.data_dir:
        if not args.best_ensemble:
            parser.error("эти параметры требуют --best-ensemble")
    if args.best_ensemble:
        if args.retrain and args.stack_seeds:
            parser.error("--stack-seeds используется с архивными прогнозами")
        if not args.retrain and (args.seeds or args.data_dir):
            parser.error("--seeds и --data-dir требуют --retrain")
        seeds = args.seeds if args.retrain else args.stack_seeds
        if seeds and (len(set(seeds)) != len(seeds) or not all(0 <= seed < 2**31 for seed in seeds)):
            parser.error("укажите уникальные seed от 0 до 2147483647")
        print(run_best_ensemble(retrain=args.retrain, seeds=seeds, data_dir=args.data_dir or "data").to_string(index=False))
    else:
        print(run(load_config(args.config)).to_string(index=False))


if __name__ == "__main__":
    main()
