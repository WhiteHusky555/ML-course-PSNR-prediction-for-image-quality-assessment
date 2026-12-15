# Прогноз PSNR по одной фотографии без эталона

[![tests](https://github.com/WhiteHusky555/ML-course-PSNR-prediction-for-image-quality-assessment/actions/workflows/tests.yml/badge.svg)](https://github.com/WhiteHusky555/ML-course-PSNR-prediction-for-image-quality-assessment/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-psnr--iqa-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/psnr-iqa)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Курсовой проект по основам машинного обучения на материале соревнования [PSNR prediction for image quality assessment](https://www.kaggle.com/competitions/psnr-iqa).

[Ноутбук на Kaggle](https://www.kaggle.com/code/dxdfai/psnr-iqa-final-solution) · [Ноутбук с результатами на GitHub](psnr_iqa_solution.ipynb) · [Отчёт об экспериментах](docs/experiments.md) · [Графики и таблицы](runs/15-final-summary/README.md)

## Цель и данные

Обычно для расчёта PSNR (пикового отношения сигнала к шуму) сравнивают искажённое изображение с оригиналом. В этой задаче модель видит только искажённый снимок. Цель проекта — оценить PSNR без оригинала и выяснить, на каких типах искажений ансамбль из нейросетей и табличных моделей точнее отдельной свёрточной сети.

В обучающей выборке **13 210 изображений** из 2 642 исходных снимков, в тестовой — **3 310 изображений** из 662 снимков. У каждого снимка пять вариантов искажения. При кросс-валидации все варианты одного снимка попадают в один фолд. Это исключает ситуацию, когда базовая модель учится на одной версии фотографии, а проверяется на другой.

## Как устроен ансамбль

| Вход | Модели | Что они получают |
|---|---|---|
| 155 числовых признаков | LightGBM, XGBoost, CatBoost и две полносвязные сети (SiLU и ELU) | Оценки шума, резкости, текстуры, цвета и следов обработки |
| Пиксели изображения | Две EfficientNetB0 с начальными весами ImageNet | Одна сеть обучается на целых кадрах, вторая на вырезках 256 × 256. Обе оценивают целый кадр |

Каждая из семи моделей выдаёт свой прогноз PSNR. Отдельная модель LightGBM учится объединять эти прогнозы в одно число. Такой способ объединения называется стекингом. Для его обучения используются прогнозы, которые базовые модели сделали на отложенных фолдах (out-of-fold, OOF).

## Результаты

В таблице приведена средняя абсолютная ошибка (MAE) в децибелах. Чем меньше значение, тем точнее прогноз. В столбце CV показана оценка на пяти групповых фолдах, в двух остальных — оценки Kaggle на разных частях тестовой выборки.

| Модель или запуск | CV MAE | Kaggle Public | Kaggle Private |
|---|---:|---:|---:|
| [EfficientNetB0 на целых кадрах](runs/09-cnn/README.md) | 0,492996 | 0,42975 | 0,44666 |
| [Ансамбль, 141 признак и две CNN](runs/10-ensemble/README.md) | 0,460591 | 0,41629 | 0,42604 |
| [Ансамбль, 155 признаков и две CNN, прогон 11](runs/11-features/README.md) | **0,450787** | 0,41641 | **0,41627** |
| [Повторное обучение в ноутбуке, версия 3](runs/15-final-summary/README.md) | 0,456034 | **0,41615** | 0,41949 |

Наибольший выигрыш по сравнению с отдельной EfficientNetB0 ансамбль дал на снимках с изменённой яркостью и контрастом. Для этой группы ошибка снизилась с 0,726 до 0,614 дБ. [Разбор ошибок по типам искажений](runs/15-final-summary/05_errors.png).

Для воспроизведения выбран прогон 11 с наименьшей ошибкой на CV и Kaggle Private среди показанных запусков. В итоговом ноутбуке все модели обучались заново, поэтому его оценки отличаются. Оба набора прогнозов отправлены после завершения соревнования и не участвуют в рейтинге.

[Проверка пяти сидов LightGBM](runs/16-stability/README.md) дала среднюю CV MAE **0,450871 дБ** с выборочным стандартным отклонением **0,000265 дБ**. Прогнозы семи моделей и разбиение оставались фиксированными. Полное переобучение на трёх разбиениях пока не проводилось.

## Быстрый запуск на CPU

Из корня репозитория установите [зависимости](requirements.txt) в окружении Python 3.13.

```bash
python -m pip install -r requirements.txt
```

Чтобы воспроизвести лучший результат, выполните одну команду.

```bash
python main.py --best-ensemble
```

Команда читает сохранённые прогнозы семи моделей и обучает только итоговый LightGBM. Загружать изображения или веса нейросетей не нужно. Результат сохраняется в `outputs/best_ensemble/archived/stack_seed_0/submission.csv`. При локальной проверке его SHA-256 совпал с [контрольной суммой файла, отправленного на Kaggle](runs/11-features/submission_result.json).

## Другие варианты запуска

**Проверить пять сидов итогового LightGBM**

```bash
python main.py --best-ensemble --stack-seeds 0 1 2 3 4
```

**Обучить и сравнить 13 классических моделей, включая базовый прогноз по медиане**

С учётом перебора гиперпараметров из [config.yaml](config.yaml) программа проверяет 121 конфигурацию на пяти групповых фолдах. Всего это 605 обучений.

```bash
python main.py
```

**Подобрать параметры бустингов с Optuna**

```bash
python main.py --config experiments/tuning.yaml
```

**Сравнить полносвязные сети**

```bash
python main.py --config experiments/mlp.yaml
```

**Обучить свёрточные сети**

```bash
python main.py --config experiments/cnn.yaml
```

**Заново обучить семь моделей и стекинг**

```bash
python main.py --best-ensemble --retrain
```

**Повторить обучение на трёх разбиениях**

```bash
python main.py --best-ensemble --retrain --seeds 42 43 44
```

**Запустить тесты**

```bash
python -m pytest -q
```

**Для обучения табличных моделей** нужны `data/train.csv` и `data/sample_submission.csv` из [набора PSNR-IQA на Kaggle](https://www.kaggle.com/competitions/psnr-iqa/data). [Таблица признаков](features/features.csv.gz) уже есть в репозитории. Для обучения CNN и всего ансамбля дополнительно распакуйте PNG-изображения в `data/`. Для EfficientNetB0 рекомендуется GPU и нужен доступ к весам ImageNet или их локальная копия.

**Для запуска на Kaggle** откройте [итоговый ноутбук](https://www.kaggle.com/code/dxdfai/psnr-iqa-final-solution), подключите данные PSNR-IQA, включите GPU и доступ в интернет для загрузки весов ImageNet. Ноутбук сам рассчитывает 155 признаков из пикселей. Полный запуск версии 3 на Tesla T4 занял около 8 ч 55 мин.

## Материалы проекта

| Что посмотреть | Где найти |
|---|---|
| Данные и методика проверки | [Разведочный анализ](eda.ipynb) · [Группы признаков и валидация](docs/data.md) |
| Выбор моделей | [Модели и гиперпараметры](docs/models.md) · [Бустинги](runs/06-boosting/README.md) · [MLP](runs/08-mlp/README.md) · [CNN](runs/09-cnn/README.md) |
| Сравнение решений | [Отчёт](docs/experiments.md) · [155 и 167 признаков](runs/12-combinations/README.md) · [Линейный стекинг](runs/13-linear-ensemble/README.md) · [Voting](runs/14-voting/README.md) |
| Результаты и журналы | [Все 16 этапов](runs/README.md) · [Итоговые графики](runs/15-final-summary/README.md) · [Проверка устойчивости](runs/16-stability/README.md) |
| Код и запуск | [Инструкция и структура проекта](docs/reproduction.md) · [Конфигурации](experiments/) · [Исходный код](src/) · [Тесты](tests/) |
| Сохранённые нейросети | [20 моделей Keras и инструкция по применению](weights/README.md) |
