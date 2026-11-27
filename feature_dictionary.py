"""
Словарь признаков модели: понятные названия и описания для оператора и для объяснений (/explain).
Описания совпадают с тем, как признаки считаются в compare_models.py и serving.py.
"""
from typing import Any, Dict

FEATURES: Dict[str, Dict[str, str]] = {
    "amt": {"title": "Сумма операции", "description": "Сумма транзакции в условных единицах (USD).", "unit": "USD"},
    "log_amt": {"title": "Логарифм суммы", "description": "ln(1 + сумма): сглаживает очень большие суммы.", "unit": ""},
    "hour": {"title": "Час операции", "description": "Час суток 0-23 по времени операции; ночные часы чаще связаны с мошенничеством.", "unit": "ч"},
    "dow": {"title": "День недели", "description": "0 = понедельник, 6 = воскресенье.", "unit": ""},
    "month": {"title": "Месяц операции", "description": "Номер месяца 1-12.", "unit": ""},
    "is_weekend": {"title": "Выходной день", "description": "1, если операция совершена в субботу или воскресенье.", "unit": ""},
    "age": {"title": "Возраст клиента", "description": "Полных лет на момент операции.", "unit": "лет"},
    "dist_km": {"title": "Расстояние до продавца", "description": "Расстояние между домом клиента и точкой продавца по формуле гаверсинуса.", "unit": "км"},
    "city_pop": {"title": "Население города", "description": "Население города клиента.", "unit": "чел."},
    "lat": {"title": "Широта клиента", "description": "Широта места жительства клиента.", "unit": ""},
    "long": {"title": "Долгота клиента", "description": "Долгота места жительства клиента.", "unit": ""},
    "merch_lat": {"title": "Широта продавца", "description": "Широта точки продавца.", "unit": ""},
    "merch_long": {"title": "Долгота продавца", "description": "Долгота точки продавца.", "unit": ""},
    # признаки по истории карты (считаются только по прошлым операциям этой карты)
    "card_log_n_prev": {"title": "Опыт карты", "description": "ln(1 + число прошлых операций карты): у новой карты значение 0.", "unit": ""},
    "card_amt_z": {"title": "Отклонение суммы от привычной", "description": "z-оценка суммы относительно прошлых сумм карты; при истории короче 5 операций равна 0.", "unit": ""},
    "card_amt_ratio_mean": {"title": "Сумма к среднему чеку", "description": "Сумма операции, делённая на средний чек карты.", "unit": "раз"},
    "card_amt_ratio_max": {"title": "Сумма к максимальному чеку", "description": "Сумма операции, делённая на максимальный прошлый чек карты.", "unit": "раз"},
    "card_log_dt_prev": {"title": "Пауза после прошлой операции", "description": "ln(1 + часы с прошлой операции карты).", "unit": ""},
    "card_tx_1h": {"title": "Операций за последний час", "description": "Сколько операций было у карты за предыдущий час.", "unit": "шт."},
    "card_tx_24h": {"title": "Операций за последние сутки", "description": "Сколько операций было у карты за предыдущие 24 часа.", "unit": "шт."},
    "card_speed_kmh": {"title": "Скорость перемещения", "description": "Скорость, с которой пришлось бы переместиться от прошлой точки продавца до текущей (ограничена 2000 км/ч).", "unit": "км/ч"},
    "card_dist_z": {"title": "Отклонение расстояния от привычного", "description": "z-оценка расстояния до продавца относительно прошлых операций карты.", "unit": ""},
    "card_hour_share": {"title": "Привычность времени суток", "description": "Доля прошлых операций карты в этом 4-часовом окне суток.", "unit": "доля"},
    "card_cat_share": {"title": "Привычность категории", "description": "Доля прошлых операций карты в этой категории покупок.", "unit": "доля"},
    "card_new_merchant": {"title": "Новый продавец", "description": "1, если карта раньше не покупала у этого продавца.", "unit": ""},
    # признаки FP-Growth
    "fp_count": {"title": "Сработавшие паттерны", "description": "Сколько найденных FP-Growth паттернов мошенничества совпало с операцией.", "unit": "шт."},
    "fp_max_lift": {"title": "Сила лучшего паттерна", "description": "Максимальный lift среди сработавших паттернов (во сколько раз паттерн повышает долю фрода).", "unit": "раз"},
}

PREFIXES = {
    "category_": ("Категория: {v}", "Категория покупки; значение 1 означает, что операция относится к категории «{v}»."),
    "gender_": ("Пол клиента: {v}", "Пол клиента; значение 1 означает «{v}»."),
    "state_": ("Штат: {v}", "Штат клиента; значение 1 означает «{v}»."),
}


def describe(feature: str) -> Dict[str, str]:
    if feature in FEATURES:
        return FEATURES[feature]
    for prefix, (title, desc) in PREFIXES.items():
        if feature.startswith(prefix):
            v = feature[len(prefix):]
            return {"title": title.format(v=v), "description": desc.format(v=v), "unit": ""}
    return {"title": feature, "description": "Признак модели без отдельного описания.", "unit": ""}


def is_flag(feature: str) -> bool:
    return feature.startswith(tuple(PREFIXES)) or feature in ("is_weekend", "card_new_merchant")


def fmt_value(feature: str, value: float) -> str:
    """Значение признака в виде, удобном для текста (числа совпадают с теми, что попадают в факты для LLM)."""
    if is_flag(feature):
        return "да" if value >= 0.5 else "нет"
    if abs(value - round(value)) < 1e-9 and abs(value) < 1e9:
        return f"{int(round(value)):,}".replace(",", " ")
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def as_json() -> Dict[str, Any]:
    return FEATURES
