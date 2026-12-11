# Прогноз спроса на велопрокат

Ансамбль двух моделей CatBoost, обученных на конкурсных данных, получил **MAE 70,32576** на публичном лидерборде 11 декабря 2026 года. Ноутбук строит погодные признаки и обнуляет прогноз для часов, когда прокат закрыт. [Лидерборд Kaggle](https://www.kaggle.com/competitions/bike-rental-ml-hackathon-2026/leaderboard)

## Запуск прототипа

Выполните из папки `kaggle-bikes` с Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8002
```

Форма принимает день наблюдения от 1 до 365 и час от 0 до 23. Сервис берёт праздничный календарь, расписание и погодный контекст из сохранённого конкурсного набора. Прогноз относится к выбранному наблюдению в этом наборе. [Открыть форму](http://127.0.0.1:8002/) · [Описание API](http://127.0.0.1:8002/docs)

Новый интерфейс может отправлять JSON `{"day":172,"hour":17}` в `POST /predict`. Ответ содержит `predicted_rentals`, статус проката `open` и температуру `temperature_c`.

## Воспроизведение

Скачайте `train.csv`, `test.csv` и `sample_submission.csv` в `data/` и выполните `python -X utf8 train.py`. Скрипт проверяет ансамбль на отложенных целых днях, затем переобучает его на всей тренировочной выборке и сохраняет модель с погодными признаками. [Данные Kaggle](https://www.kaggle.com/competitions/bike-rental-ml-hackathon-2026/data)

- [Исходный ноутбук](leaderboard/bike-rental-weather-ensemble-comparison.ipynb) с моделью и сравнением экспериментов.
- [model.joblib](model.joblib) с двумя обученными моделями и подготовленными признаками для 365 дней.
- [metrics.json](metrics.json) с MAE **65,92690** на 62 отложенных днях и [submission.csv](submission.csv) с 1320 прогнозами. Все прогнозы совпали с локальным запуском исходного ноутбука.
- [Исходный CSV из Kaggle](leaderboard/submission_weather_ensemble.csv) с публичным MAE **70,32576**. Средняя абсолютная разница между исходной отправкой и локально воспроизведёнными прогнозами составляет 6,92 аренды.

Исходные данные предоставил S. V. Easwaramoorthy (2020) через UCI Machine Learning Repository. Организаторы Kaggle адаптировали данные для соревнования, а скрипт собирает из них погодные признаки. [Исходный набор](https://doi.org/10.24432/C5F62R) · [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
