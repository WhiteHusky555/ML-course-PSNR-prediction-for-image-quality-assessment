"""Проверка воспроизведения прогона 11 и независимости запусков на разных разбиениях."""
import sys
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

import main


def test_archived_ensemble_matches_run_11(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for folder in ("experiments", "runs/09-cnn", "runs/11-features"):
        Path(folder).mkdir(parents=True)
    copyfile(repo / "experiments/ensemble.yaml", "experiments/ensemble.yaml")
    for folder, suffix in (("11-features", "base"), ("09-cnn", "efficientnet"), ("09-cnn", "efficientnet_crop")):
        for part in ("oof", "test"):
            path = Path("runs") / folder / f"{part}_{suffix}.csv"
            copyfile(repo / path, path)
    config = main.load_config("experiments/ensemble.yaml")
    config["models"]["stacking_predictions"]["params"]["n_jobs"] = 2
    monkeypatch.setattr(main, "load_config", lambda path: config)
    monkeypatch.setattr(sys, "argv", ["main.py", "--best-ensemble"])
    main.main()

    root = Path("outputs/best_ensemble/archived")
    output = root / "stack_seed_0"
    assert pd.read_csv(output / "results.csv").mae.iloc[0] == pytest.approx(0.450787004, abs=1e-7)
    assert "std" not in pd.read_csv(root / "seed_summary.csv")
    for part, file, column in (("oof", "oof_predictions.csv", "stacking_predictions"),
                               ("test", "submission.csv", "PSNR")):
        expected = pd.read_csv(repo / "runs/11-features" / f"{part}_ensemble.csv")
        actual = pd.read_csv(output / file)
        assert actual.img_name.equals(expected.img_name)
        np.testing.assert_allclose(actual[column], expected.stacking_predictions, rtol=0, atol=1e-7)


def test_retrain_uses_fresh_predictions_on_shared_group_folds(config, tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    stack = main.load_config(repo / "experiments/ensemble.yaml")
    stack["features"] = config["features"]
    configs = {f"experiments/{name}.yaml": main.load_config(repo / f"experiments/{name}.yaml")
               for name in ("ensemble_base", "cnn")}
    configs["experiments/ensemble.yaml"] = stack
    monkeypatch.setattr(main, "load_config", configs.__getitem__)
    for name in pd.read_csv(config["features"]["table"]).img_name:
        (tmp_path / name).touch()
    splits = []

    def evaluate(models, folds, train, test, columns, target):
        if "stacking_predictions" in models:
            assert folds is splits[-1]
            assert len(columns) == 7 and all(c.startswith("pred_") for c in columns)
            assert (train[columns] == len(splits)).all().all()
            assert (test[columns] == -len(splits)).all().all()
        else:
            assert len(models) == 7 and columns == ["blur"]
            assert models["cnn_efficientnet_crop"]["params"]["images_dir"] == tmp_path
            for fit, valid in folds:
                assert set(train.iloc[fit].source).isdisjoint(train.iloc[valid].source)
            splits.append(folds)
        scores = pd.DataFrame({"model": list(models), "mae": len(splits)})
        return scores, {k: (np.full(len(train), len(splits)), np.full(len(test), -len(splits))) for k in models}

    monkeypatch.setattr(main, "evaluate_models", evaluate)
    scores = main.run_best_ensemble(retrain=True, seeds=[42, 43], data_dir=tmp_path)
    assert scores.fold_seed.tolist() == [42, 43]
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(*splits))
    summary = pd.read_csv("outputs/best_ensemble/retrain/seed_summary.csv")
    assert summary.loc[0, "std"] == pytest.approx(np.std([1, 2], ddof=1))


@pytest.mark.parametrize("args", [
    "--seeds 42", "--best-ensemble --seeds 43", "--best-ensemble --retrain --stack-seeds 1",
    "--best-ensemble --stack-seeds 2 2", "--best-ensemble --stack-seeds -1",
    "--best-ensemble --config config.yaml",
])
def test_invalid_ensemble_arguments(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", *args.split()])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2
