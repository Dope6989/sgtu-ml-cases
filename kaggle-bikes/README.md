# Прогноз спроса на велопрокат

**Bike Rhythm** получил MAE **57,39542** на открытой части [Kaggle](https://www.kaggle.com/competitions/bike-rental-ml-hackathon-2026/leaderboard). Второй финальный вариант Bike Context получил 57,47636. Обе отправки выбраны для закрытого подсчёта. [Ноутбук двух моделей](final/solution.ipynb) · [Модели и CSV](final/) · [Сравнение на шести разбиениях по целым дням](final/validation.csv).

## Сайт и запуск

Сайт показывает 24 почасовых прогноза, суммарный спрос, пиковый час, погоду и часы работы. Можно сравнить два дня. Кнопки с примерами открывают сухой будний день, дождливый выходной и день, когда прокат закрыт.

Выполните из папки `kaggle-bikes` с Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8002
```

Сервис берёт праздничный календарь, расписание и погоду из конкурсного набора за 365 дней. [Открыть локальный сайт](http://127.0.0.1:8002/) · [Описание API](http://127.0.0.1:8002/docs)

`GET /days` возвращает список дней и демо-примеров. `GET /forecast/{day}` возвращает 24 почасовых прогноза. `POST /predict` принимает один день и час, например `{"day":172,"hour":17}`.

## Воспроизведение

Скачайте [файлы конкурса](https://www.kaggle.com/competitions/bike-rental-ml-hackathon-2026/data) в папку `data/`. В папке кейса выполните `python final/reproduce.py` для сверки модели или `python final/reproduce.py --train` для повторного обучения. Подробнее в [инструкции](final/README.md).

Сайт загружает `final/model.joblib` и `final/calendar.joblib`. Погодные признаки, вклад регрессий и поправка около полуночи рассчитаны заранее для фиксированного календаря. FastAPI запускает нейросети и CatBoost при запросе и объединяет результаты. Для пересборки календаря после замены модели выполните `python final/export_calendar.py`. Вне конкурсных дней качество не проверялось.

Прежние `train.py`, `model.joblib`, `metrics.json`, `submission.csv` в корне кейса и материалы `leaderboard/` относятся к базовой версии с двумя CatBoost. Сайт использует файлы из `final/`.

Исходные данные предоставил S. V. Easwaramoorthy (2020) через UCI Machine Learning Repository. Организаторы Kaggle адаптировали данные для соревнования, а скрипт собирает из них погодные признаки. [Исходный набор](https://doi.org/10.24432/C5F62R) · [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
