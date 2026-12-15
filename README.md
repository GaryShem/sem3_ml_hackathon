# Хакатон МТС — ML Engineer: Predictive Network Degradation & Root Cause

Репозиторий решения команды для кейса **Predictive Network Degradation & Root Cause** на данных временных рядов подключений абонентов к базовым станциям сотовой сети.

## Структура репозитория

```text
sem3_ml_hackathon/
├── pyproject.toml                       # Зависимости и конфигурация окружения (uv, Python 3.12)
├── xslx_data/                           # Исходные Excel-файлы датасета (не коммитятся)
├── parquet/                             # Кэш объединённого датасета (combined.parquet, processed.parquet)
├── src/
│   ├── 00_basic_eda/
│   │   └── eda.ipynb                    # Первичная сборка, валидация дат, очистка и маппинг user_id
│   ├── 02_tower_load/                    # ГОТОВОЕ РЕШЕНИЕ: Прогноз почасовой нагрузки базовых станций
│   │   └── tower_load.ipynb       # Полный ноутбук с EDA, baseline, CatBoost и результатами
│   ├── 04_movement_anomaly/             # ГОТОВОЕ РЕШЕНИЕ: Детекция аномалий передвижений и деградации БС
│   │   ├── README.md                    # Подробное описание подхода, формул, метрик и ограничений
│   │   ├── run.py                       # Воспроизводимый CLI-запуск пайплайна
│   │   ├── movement_anomaly_demo.ipynb  # Демонстрационный ноутбук с результатами и графиками
│   │   └── movement_anomaly/            # Модульный Python-пакет (config, data_loader, features, detectors, root_cause, benchmark, visualize, pipeline)
│   ├── 01_user_prediction/
│   ├── 03_user_clustering/
│   └── 05_tower_idle_alert/
└── tests/
    └── test_movement_anomaly.py         # Модульные и интеграционные тесты
```
## Модуль 01 - Предсказание сессий пользователей

```bash
# 1. Установка зависимостей
uv sync

# 2. Открыть ноутбук в Jupyter (или открыть его в VS Code и выбрать окружение проекта)
uv run jupyter lab src/01_user_prediction/current_session_prediction.ipynb

NB! Ноутбук содержит в себе код с комментариями, а также эксперименты с различными моделями. Повторный запуск без кеша может занять значительное время на обучение моделей.
```

## Быстрый старт (Модуль 04 — Аномалии передвижений пользователей)

```bash
# 1. Установка зависимостей
uv sync

# 2. Быстрый демо-запуск (генерирует отчёт output/04_movement_anomaly/demo_report.html и графики)
uv run python src/04_movement_anomaly/run.py --demo

# 3. Запуск на полном датасете (после сборки parquet/processed.parquet в src/00_basic_eda/eda.ipynb)
uv run python src/04_movement_anomaly/run.py

# 4. Проверка автотестов
uv run python tests/test_movement_anomaly.py
```

Подробная документация архитектуры, метрик Ablation Study и разбора первопричин (Root Cause) находится в [`src/04_movement_anomaly/README.md`](src/04_movement_anomaly/README.md).

## Модуль 02 — Загруженность базовых станций

Ноутбук [`src/02_tower_load/tower_load.ipynb`](src/02_tower_load/tower_load.ipynb) содержит обработку исходных Excel-файлов, формирование почасовой нагрузки, временную валидацию, два baseline, CatBoost, метрики и графики.

```bash
# 1. Установка зависимостей
uv sync

# 2. Открыть ноутбук в Jupyter (или открыть его в VS Code и выбрать окружение проекта)
uv run jupyter lab src/02_tower_load/tower_load.ipynb
```

По умолчанию ноутбук читает `Shanghai-Telcome-Six-Months-DataSet.zip` из папки `Downloads` текущего пользователя. Описание подхода, метрики и ограничения находятся внутри ноутбука.


## Модуль 03 — Кластеризация пользователей

В папке `src/03_user_clustering` находятся два ноутбука:

* [`src/03_user_clustering/feature_engineering.ipynb`](src/03_user_clustering/feature_engineering.ipynb) - построение нового датасета для задачи кластеризации.
* [`src/03_user_clustering/user_clustering.ipynb`](src/03_user_clustering/user_clustering.ipynb) - обучение моделей кластеризации и результат.

```bash
# 1. Установка зависимостей
uv sync

# 2. Для начала необходимо выполнить шаги базового EDA, чтобы сгенерировать набор очищенных данных.
#    Для этого нужно запустить ноутбук в Jupyter.
uv run jupyter lab src/00_basic_eda/eda.ipynb

# 3. Запустить ноутбук для генерации нового датасета для кластеризации.
uv run jupyter lab src/03_user_clustering/feature_engineering.ipynb

# 4. Запустить ноутбук для обучения моделей и получения результатов.
uv run jupyter lab src/03_user_clustering/user_clustering.ipynb
```

Описание логики и результатов смотреть в самих ноутбуках.
