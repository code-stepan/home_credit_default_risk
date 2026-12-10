# Кредитный скоринг: предсказание дефолта заёмщика

Пет-проект бинарной классификации на данных [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
(307 000 заявок, 100+ признаков). Построен полный цикл: от EDA до REST API.

## Задача
Предсказать вероятность дефолта по кредитной заявке и оценить модель
банковскими метриками (Gini, KS, PSI) с объяснимостью через SHAP.

## Результаты
| Модель | ROC-AUC (CV) | ROC-AUC (holdout) | Gini | KS | PSI |
|---|---|---|---|---|---|
| LogReg + WOE | 0.7508 | 0.7551 | 0.5103 | 0.3838 | 0.0001 |
| **CatBoost** | **0.7686** | **0.7737** | **0.5473** | **0.4096** | **0.0002** |

*Лучшая модель по всем ключевым метрикам качества — **CatBoost** (Gini = 0.5473, KS = 0.4096). Значения PSI < 0.01 для обеих моделей подтверждают высокую стабильность распределений между обучающей и отложенной выборками.*

## Что внутри
- EDA: дефолтность по возрасту/доходу/образованию, анализ пропусков (`notebooks/01_eda.ipynb`)
- Feature engineering: ратио-признаки (DTI), агрегаты кредитной истории из bureau,
  обработка аномалии DAYS_EMPLOYED=365243 (`src/features.py`)
- WOE/IV-биннинг с подсчётом Information Value (`src/woe.py`)
- Сравнение: интерпретируемая логрегрессия на WOE vs CatBoost (`src/train.py`)
- Валидация: стратифицированная 5-fold CV, holdout, PSI-мониторинг дрейфа (`src/evaluate.py`)
- Калибровка вероятностей: isotonic на отдельной калибровочной выборке, Brier и ECE
  на holdout, reliability-диаграмма (`src/train.py`, `reports/calibration.png`)
- Бизнес-порог: подбор порога по матрице стоимости ошибок (пропущенный дефолт дороже
  ложного отказа), F1-порог для сравнения (`src/evaluate.py:best_threshold_cost`)
- Бутстреп 95% CI на ROC-AUC holdout (`src/evaluate.py:bootstrap_auc_ci`)
- Объяснимость: SHAP summary и разбор отдельных заявок (`src/train.py`, `src/main.py`)
- Продакшн: FastAPI + Docker + CI (ruff, pytest, сборка образа), признаки собираются
  SQL-запросом (`sql/load_features.sql`)

## Запуск
```bash
pip install kagglehub
python download_data.py      # данные с Kaggle -> data/
python -m src.train          # обучение -> models/, reports/
uvicorn src.main:app         # API: Swagger на /docs
```

## Тесты и качество кода
```bash
pytest          # 34 теста: WOE, метрики, feature engineering, API, калибровка
ruff check src tests
```
CI: GitHub Actions — линтер, тесты и сборка Docker-образа на каждый PR и push в main.

## Стек
Python, Pandas, NumPy, scikit-learn, CatBoost, SHAP, FastAPI, Docker, PostgreSQL (SQL)
