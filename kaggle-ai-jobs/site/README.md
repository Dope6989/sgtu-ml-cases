# Заменит ли ИИ человека?

`index.html` и `assets/` содержат отдельный сайт профессий. `../app.py` отдаёт страницу и считает прогнозы по сохранённой модели. `POST /predict` принимает один профиль, `POST /compare` — два. [Описание и запуск](../README.md)

Кнопка «+» в списке профилей открывает пустую форму. Сохранённый профиль можно открыть повторно, отредактировать и выбрать для сравнения. Профили хранятся в текущем браузере.

## Шаблон «топДизайн»

Подключите `assets/top-design.css` перед стилями кейса. В нём общая палитра, навигация, контейнер, панели, кнопки и адаптивный фотобаннер. Для фотобаннера добавьте класс `photo-banner` и задайте `--banner-image: url("имя-файла.webp")` в стилях кейса. Сетки профилей и графики этого сайта находятся в `assets/site.css`.

Фотографии сохранены в WebP. [Работа в офисе · Alex Kotliarskyi](https://unsplash.com/photos/people-doing-office-works-QBpZGqEMsKg) · [Обучение на рабочем месте · Vitaly Gariev](https://unsplash.com/photos/two-colleagues-collaborating-on-a-computer-screen-0xvyG-lW0oE) · [Экран с графиками · Stephen Dawson](https://unsplash.com/photos/turned-on-monitoring-screen-qwtCeJ5cLYs) · [Лицензия Unsplash](https://unsplash.com/license)
