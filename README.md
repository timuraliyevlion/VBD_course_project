# Housing Price Prediction Project

Полный цикл анализа данных и моделирования цены жилья на датасете `Housing.csv`.

## Структура
- `data/raw/Housing.csv` — исходные данные.
- `data/processed/` — очищенные данные и промежуточные файлы.
- `notebooks/analysis.ipynb` — основной ноутбук с EDA, предобработкой, моделями и выводами.
- `src/preprocessing.py` — вспомогательные функции для подготовки данных.
- `images/visualizations/` — сохранённые графики.

## Быстрый старт
1. Создайте и активируйте окружение:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```
2. Запустите ноутбук:
   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```
3. Выполните все ячейки сверху вниз. Графики сохраняются в `images/visualizations/`, обработанный датасет — в `data/processed/`.

## Задача
- Тип: регрессия. Целевая переменная — `price`.
- Цель: спрогнозировать стоимость жилья по характеристикам участка и удобствам.

## Модели
- Линейная регрессия (базовая).
- Lasso/Ridge (регуляризация).
- Random Forest Regressor.
- Gradient Boosting Regressor.
- Подбор гиперпараметров через `GridSearchCV` для Random Forest.

## Метрики
- RMSE и R² на тестовой выборке. Таблица сравнения моделей формируется в ноутбуке.

## Воспроизводимость
- Все шаги (EDA, очистка, моделирование) задокументированы в ноутбуке.
- Фиксированы random_state для повторяемости.

## Лицензия
Свободное использование в учебных целях.

