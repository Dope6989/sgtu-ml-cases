# Четыре задачи машинного обучения • СГТУ

Команда **«Мы не тестили» / We didn't test** · Kaggle **Halo6989** · СИБИНТЕК-СОФТ × СГТУ, 2026

Каждый сервис загружает одну основную модель. В четырёх папках сохранены все 11 финальных вариантов. В таблице приведены результаты на открытой части Kaggle за 12 декабря 2026 года. Для Macro-F1 и ROC-AUC большее значение лучше, для MAE — меньшее.

| Кейс и инструкция | Сайт | Основная модель | Публичный результат | Материалы |
|---|---|---|---|---|
| [Заменит ли ИИ человека?](kaggle-ai-jobs/) | [Заменит ли ИИ человека?](https://sgtu-ml-professions.onrender.com/) | Winner Mix | Macro-F1 **0,90511** | [Ноутбук](kaggle-ai-jobs/final/solution.ipynb) · [CSV](kaggle-ai-jobs/final/submission.csv) |
| [Станет ли компьютерная игра хитом?](kaggle-games/) | [Станет ли компьютерная игра хитом?](https://sgtu-ml-game-releases.onrender.com/) | Final Game · fint | ROC-AUC **0,88058** | [Ноутбук](kaggle-games/final/solution.ipynb) · [CSV](kaggle-games/final/submission.csv) |
| [Прогнозирование спроса на велопрокат](kaggle-bikes/) | [Прогнозирование спроса на велопрокат](https://sgtu-ml-bike-rentals.onrender.com/) | Bike Rhythm | MAE **57,39542** | [Ноутбук](kaggle-bikes/final/solution.ipynb) · [CSV](kaggle-bikes/final/submission.csv) |
| [Риск прекращения обучения](sgtu-dropout/) | [Поддержка студентов](https://sgtu-ml-student-support.onrender.com/) | Student Blend | Macro-F1 **0,81827** | [Ноутбук](sgtu-dropout/final/solution.ipynb) · [CSV](sgtu-dropout/final/submission.csv) |

## Локальная демонстрация

Установите Python 3.12. Из корня репозитория выполните команды ниже. Вместо `kaggle-games` можно выбрать любую папку из таблицы. Для запуска сервиса все данные и веса уже подготовлены.

```bash
cd kaggle-games
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-site.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

В Windows PowerShell замените команду активации на `.\.venv\Scripts\Activate.ps1`. Откройте [интерфейс](http://127.0.0.1:8000/) и выберите пример. В [документации API](http://127.0.0.1:8000/docs) можно отправить собственный запрос. Для одновременного запуска используйте разные порты.

## Проверка решения

В каждом кейсе `site/` содержит интерфейс, `app.py` — API и проверку ввода. В `final/` находятся ноутбук, обученные модели, результаты проверки и файлы прогнозов. Основной прогноз всегда называется `submission.csv`.

1. Откройте инструкцию кейса и скачайте выданные организаторами CSV из раздела Data на Kaggle. Сохраните их в `data/` внутри папки кейса. Исходные таблицы конкурса в репозиторий не входят.
2. Из папки кейса в активном окружении выполните `python -m pip install -r requirements.txt`, затем `python -m jupyterlab`.
3. Откройте `final/solution.ipynb` в новом ядре и выполните все ячейки по порядку. В играх и велопрокате по умолчанию идёт сверка сохранённых моделей. Для повторного обучения включите `RETRAIN = True`. Условия сверки и ограничения описаны в каждом кейсе.

Для проверки четырёх приложений без конкурсных CSV выполните из корня проекта в чистом окружении Python 3.12

```bash
python -m pip install -r kaggle-ai-jobs/requirements.txt -r kaggle-games/requirements.txt -r kaggle-bikes/requirements.txt -r sgtu-dropout/requirements.txt
python verify.py
```

Проверка запускает приложения в отдельных процессах, загружает страницы и ресурсы, выполняет прогнозы и проверяет отклонение некорректных запросов. Загружайте только доверенные файлы joblib.

[Материалы для защиты](presentation/) · [Конфигурация Render](render.yaml). Опубликованные сайты настроены на ветку `main`. Локальный запуск использует текущее состояние скачанной ветки.
