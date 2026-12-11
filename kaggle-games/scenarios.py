"""Schema and fictional release profiles for the v7 comparison site."""

from leaderboard.v7 import AGE_RATINGS, RANGES


GENRES = {
    "Action": "Экшен", "Adventure": "Приключения", "Horror": "Хоррор", "Platformer": "Платформер",
    "Puzzle": "Головоломка", "RPG": "Ролевая игра", "Racing": "Гонки", "Shooter": "Шутер",
    "Simulation": "Симулятор", "Sports": "Спорт", "Strategy": "Стратегия", "Survival": "Выживание",
}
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
            spec.update(kind="category", options=ENGINES)
        elif key == "age":
            spec.update(options=AGE_RATINGS, option_labels={age: f"{age}+" for age in AGE_RATINGS})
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
