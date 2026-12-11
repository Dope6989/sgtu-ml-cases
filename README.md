# Четыре кейса машинного обучения СГТУ

## Сайты

- **Заменит ли ИИ человека?** — [открыть сайт](https://sgtu-ml-professions.onrender.com/) · [код интерфейса](kaggle-ai-jobs/site/).
- **Станет ли компьютерная игра хитом?** — [открыть сайт](https://sgtu-ml-game-releases.onrender.com/) · [код интерфейса](kaggle-games/site/).
- **Велопрокат** — [открыть сайт](https://sgtu-ml-bike-rentals.onrender.com/) · [код интерфейса](kaggle-bikes/site/).
- **Поддержка студентов** — [открыть сайт](https://sgtu-ml-student-support.onrender.com/) · [код интерфейса](sgtu-dropout/site/).

Команда **We didn't test**. Здесь собраны исходники, ноутбуки, сохранённые модели, прогнозы Kaggle и прототипы мини-сервисов. Результаты ниже зафиксированы 11 декабря 2026 года на публичных лидербордах.

| Кейс | Лучший результат команды | Автор отправки и метод | Основные материалы |
| --- | ---: | --- | --- |
| Кто вылетит из вуза? | Macro-F1 0,81749 | Halo6989, нейросеть MLP | [Код и сервис](sgtu-dropout/) · [Ноутбук](sgtu-dropout/round3/sgtu-dropout-alternative-models.ipynb) · [Kaggle](https://www.kaggle.com/competitions/sgtu-student-dropout-2026/leaderboard) |
| Станет ли компьютерная игра хитом? | ROC-AUC 0,87476 | andreyforever2008, ансамбль v7 | [Код и сервис](kaggle-games/) · [Модель v7](kaggle-games/leaderboard/model.joblib) · [Kaggle](https://www.kaggle.com/competitions/case3-game/leaderboard) |
| Заменит ли ИИ человека? | Macro-F1 0,88577 | Halo6989, гауссовский процесс с ядром Matérn | [Код и сервис](kaggle-ai-jobs/) · [Ноутбук](kaggle-ai-jobs/experiments/new-methods/ai-jobs-gaussian-process.ipynb) · [Kaggle](https://www.kaggle.com/competitions/will-ai-replace-humans/leaderboard) |
| Прогноз спроса на велопрокат | MAE 70,32576 | Halo6989, ансамбль двух CatBoost | [Код и сервис](kaggle-bikes/) · [Ноутбук](kaggle-bikes/leaderboard/bike-rental-weather-ensemble-comparison.ipynb) · [Kaggle](https://www.kaggle.com/competitions/bike-rental-ml-hackathon-2026/leaderboard) |

## Материалы для защиты

- Инструкции по локальному запуску кабинета куратора находятся в [README кейса про вуз](sgtu-dropout/).
- В [presentation/](presentation/) можно хранить презентацию, PDF, изображения и сценарий выступления.
- Исходные конкурсные CSV скачиваются из вкладки **Data** соответствующего конкурса и помещаются в `data/` нужного кейса. В Git хранятся код, метрики, прогнозы и документация к данным.

## Публикация сайтов

[Конфигурация Render](render.yaml) запускает четыре отдельных веб-сервиса на плане Free. Подключите этот репозиторий в разделе Blueprints и выберите ветку `main`. Каждому сервису Render выдаёт отдельный адрес. Для прогнозов используются сохранённые в репозитории модели. [Документация Render](https://render.com/docs/infrastructure-as-code)
