"""Schema and fictional release profiles for the v7 comparison site."""

from leaderboard.v7 import AGE_RATINGS, RANGES


GENRES = {
    "Action": "Экшен", "Adventure": "Приключения", "Horror": "Хоррор", "Platformer": "Платформер",
    "Puzzle": "Головоломка", "RPG": "Ролевая игра", "Racing": "Гонки", "Shooter": "Шутер",
    "Simulation": "Симулятор", "Sports": "Спорт", "Strategy": "Стратегия", "Survival": "Выживание",
}
ENGINE_NAME_MAX_LENGTH = 80
EXTRA_AGE_RATINGS = {0: min(AGE_RATINGS), 21: max(AGE_RATINGS)}
ENGINES = ["Unity", "Unreal Engine", "Godot", "GameMaker", "Custom engine", "Other"]
INTEGER = {"year", "team", "languages"}
CORE = {
    "genre": "Жанр", "price": "Цена, $", "wishlist": "Список желаемого, тыс.",
    "trailer": "Просмотры трейлера, тыс.",
}
DETAILS = {
    "team": "Размер команды", "budget": "Бюджет издателя, тыс.", "year": "Год релиза",
    "engine": "Игровой движок", "age": "Возрастное ограничение", "languages": "Количество языков",
    "size": "Размер игры, ГБ", "indie": "Инди-игра", "multi": "Мультиплеер",
    "early": "Ранний доступ", "pad": "Поддержка контроллеров",
}
FLAGS = {"indie", "multi", "early", "pad"}
PRESETS = (
    ("valley", "Тихая долина", dict(genre="Adventure", year=2025, indie=1, team=8, price=14.99,
                                    multi=0, early=0, pad=1, languages=6, size=3.2, wishlist=12,
                                    trailer=38, engine="Godot", age=12, budget=220)),
    ("orbit", "Орбитальный рубеж", dict(genre="Strategy", year=2025, indie=1, team=22, price=24.99,
                                        multi=1, early=1, pad=1, languages=9, size=8.5, wishlist=55,
                                        trailer=160, engine="Unity", age=12, budget=980)),
    ("night", "Ночной контур", dict(genre="Shooter", year=2025, indie=0, team=34, price=29.99,
                                    multi=1, early=0, pad=1, languages=12, size=24, wishlist=75,
                                    trailer=280, engine="Unreal Engine", age=16, budget=2100)),
    ("woodland", "Лесная тропа", dict(genre="Platformer", year=2024, indie=1, team=5, price=9.99,
                                       multi=0, early=0, pad=1, languages=7, size=1.6, wishlist=22,
                                       trailer=72, engine="GameMaker", age=7, budget=140)),
    ("case-file", "Дело №17", dict(genre="Puzzle", year=2025, indie=1, team=4, price=7.99,
                                    multi=0, early=0, pad=0, languages=4, size=0.8, wishlist=7,
                                    trailer=24, engine="Godot", age=12, budget=90)),
    ("workshops", "Город мастерских", dict(genre="Simulation", year=2023, indie=1, team=16,
                                           price=19.99, multi=0, early=1, pad=0, languages=8, size=6,
                                           wishlist=31, trailer=90, engine="Unity", age=3, budget=510)),
    ("sunrise", "Трасса рассвета", dict(genre="Racing", year=2024, indie=0, team=45, price=39.99,
                                        multi=1, early=0, pad=1, languages=14, size=38, wishlist=44,
                                        trailer=210, engine="Unreal Engine", age=7, budget=3100)),
    ("lights-out", "Дом без света", dict(genre="Horror", year=2025, indie=1, team=9, price=12.99,
                                         multi=0, early=0, pad=1, languages=5, size=5, wishlist=28,
                                         trailer=180, engine="Unreal Engine", age=18, budget=350)),
)


def build_form(input_columns):
    headers = {key: column for column, key in input_columns.items()}
    fields = {}
    for key, label in (CORE | DETAILS).items():
        spec = {"label": label, "kind": "number"}
        if key in RANGES:
            spec.update(min=RANGES[key][0], max=RANGES[key][1], step=1 if key in INTEGER else "any")
        elif key == "genre":
            spec.update(kind="category", options=list(GENRES), option_labels=GENRES)
        elif key == "engine":
            spec.update(kind="category", options=ENGINES, custom_max_length=ENGINE_NAME_MAX_LENGTH)
        elif key == "age":
            ratings = sorted((*AGE_RATINGS, *EXTRA_AGE_RATINGS))
            spec.update(options=ratings, option_labels={age: f"{age}+" for age in ratings})
        elif key in FLAGS:
            spec.update(options=[0, 1], option_labels={0: "Нет", 1: "Да"})
        else:
            spec.update(min=0, max=1_000_000, step="any")
        spec["example"] = PRESETS[0][2][key]
        fields[headers[key]] = spec

    return {
        "fields": fields,
        "core": [headers[key] for key in CORE],
        "details": [headers[key] for key in DETAILS],
        "presets": [{"id": slug, "name": name, "values": {headers[key]: value for key, value in values.items()}}
                    for slug, name, values in PRESETS],
    }
