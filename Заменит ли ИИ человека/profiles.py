"""Field metadata and fictional examples for the profession assessment."""

import re


REFERENCE = {
    "f01": 7.94, "f02": 3.76, "f03": 3.3, "f04": 3.32, "f05": 3.36, "f06": 17.86,
    "f07": 2.88, "f08": 0, "f09": 2.38, "f10": 1, "f11": 13.86, "f12": 4.83,
    "f13": 2.165, "f14": 54.07, "f15": 30.43, "f16": 3.87, "f17": 3.13, "f18": 1.545,
    "f19": 12.9, "f20": 3, "f21": 14.81, "f22": 0, "f23": 19.05, "f24": 17.87,
    "f25": 1.5, "f26": 14.31, "f27": 0, "f28": 2.025, "f29": 0, "f30": 0,
    "f31": 13.33, "f32": 3.35, "f33": 35.81, "f34": 74.31, "f35": 4.155, "f36": 3.89,
    "f37": 12.5, "f38": 1.25, "f39": 2.38, "f40": 4.33, "f41": 30.19, "f42": 20,
    "f43": 2.38, "f44": 7.83, "f45": 10.12, "f46": 17.44, "f47": 3.84, "f48": 3.91,
    "f49": 2, "f50": 2,
}
FIELDS = tuple(REFERENCE)
QUICK_FIELDS = ("f48", "f25", "f05", "f38")
SHORT_LABELS = {
    "f48": "Работа с компьютером",
    "f25": "Программирование",
    "f05": "Объяснение информации",
    "f38": "Обслуживание оборудования",
    "f49": "Профессиональные интересы (RIASEC)",
}
GROUPS = (
    ("Навыки и технологии", "f02 f07 f13 f16 f18 f20 f25 f27 f36 f39 f43 f48"),
    ("Общение и ответственность", "f03 f05 f11 f15 f17 f21 f24 f28 f32 f35 f40 f41 f44 f47 f49"),
    ("Условия и характер работы", "f04 f06 f08 f09 f10 f12 f14 f19 f23 f26 f29 f30 f31 f33 f34 f38"),
    ("Опыт и образование", "f01 f22 f37 f42 f45 f46 f50"),
)
RIASEC = ["Не указан", "Практический", "Исследовательский", "Творческий", "Социальный",
          "Предпринимательский", "Работа с данными и процедурами"]


def preset(key, name, summary, **overrides):
    return {"id": key, "name": name, "summary": summary, "values": REFERENCE | overrides}


PROFILES = (
    preset("analysis", "Аналитик данных", "Данные и отчёты", f02=4.5, f13=3, f16=4.6,
           f24=0, f25=4.8, f27=0.5, f34=95, f36=3.7, f38=1, f39=4, f48=4.9, f49=2, f06=0, f23=0),
    preset("equipment", "Техник", "Монтаж и обслуживание", f02=2.2, f04=3, f06=30,
           f09=4.1, f10=3.5, f14=15, f16=3, f18=3, f19=25, f20=4, f23=61, f24=40, f25=1,
           f27=4.8, f33=12, f34=36, f38=4.8, f48=1.5, f49=1),
    preset("learning", "Методист", "Обучение и программы", f02=4.2, f03=4.7, f05=4.8,
           f07=5.1, f13=3.5, f16=4.8, f17=31, f25=1.5, f32=4.3, f40=5.4, f48=4.1, f49=4),
    preset("accounting", "Бухгалтер", "Документы, счета и сверки", f05=3.3, f25=1.3, f34=90,
           f38=1, f48=4.8, f49=6),
    preset("editing", "Редактор", "Тексты, правки и публикации", f05=4.7, f25=1, f34=86,
           f38=1, f48=4.6, f49=3),
    preset("dispatch", "Диспетчер", "Графики, логистика и координация", f05=4.6, f25=1.1,
           f34=72, f38=1.4, f48=4.2, f49=6),
)


def build_form(dictionary):
    labels = dict(re.findall(r"^\| `(f\d{2})` \| (.*?) \|$", dictionary, re.M))
    fields = {}
    for key in FIELDS:
        description = labels[key]
        scale = re.search(r"\((\d+)[–-](\d+)\)", description)
        minimum, maximum = map(int, scale.groups()) if scale else (0, 100)
        if key == "f49":
            minimum, maximum = 0, len(RIASEC) - 1
        fields[key] = {
            "example": REFERENCE[key], "kind": "number", "min": minimum, "max": maximum,
            "label": SHORT_LABELS.get(key, description.rstrip(".")), "description": description,
            "unit": "%" if description.endswith("%.") else "",
        }
    fields["f49"]["options"] = [{"value": i, "label": label} for i, label in enumerate(RIASEC)]
    return {
        "fields": fields, "labels": labels, "quick_fields": QUICK_FIELDS, "presets": PROFILES,
        "groups": [{"title": title, "fields": keys.split()} for title, keys in GROUPS],
    }
