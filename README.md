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
│   ├── 04_movement_anomaly/             # ГОТОВОЕ РЕШЕНИЕ: Детекция аномалий передвижений и деградации БС
│   │   ├── README.md                    # Подробное описание подхода, формул, метрик и ограничений
│   │   ├── run.py                       # Воспроизводимый CLI-запуск пайплайна
│   │   ├── movement_anomaly_demo.ipynb  # Демонстрационный ноутбук с результатами и графиками
│   │   └── movement_anomaly/            # Модульный Python-пакет (config, data_loader, features, detectors, root_cause, benchmark, visualize, pipeline)
│   ├── 01_user_prediction/
│   ├── 02_tower_load/
│   ├── 03_user_clustering/
│   └── 05_tower_idle_alert/
└── tests/
    └── test_movement_anomaly.py         # Модульные и интеграционные тесты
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
