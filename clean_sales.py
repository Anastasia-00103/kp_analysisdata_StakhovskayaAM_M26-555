"""Очистка продаж автомобилей в Казахстане за 2019 год."""

import argparse
from pathlib import Path

import pandas as pd

COLUMNS_TO_DROP = [
    "Наименование дилерского центра",
    "Форма расчета",
    "Сегмент",
    "Сегментация Eng",
    "Локализация производства",
    "Тип клиента",
    "Модификация",
]

COLUMN_NAMES = {
    "Год": "year",
    "Месяц": "month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Год выпуска": "model_year",
    "Страна-производитель": "country",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_volume",
    "Коробка передач": "transmission",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Количество": "quantity",
    "Цена, USD": "unit_price",
    "Продажа, USD": "total_price",
    "Область": "province",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "class_2013",
}

MONTH_NUMBERS = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}

COUNTRY_MAP = {
    "республика казахстан": "KAZ",
    "российская федерация": "RUS",
    "япония": "JPN",
    "турция": "TUR",
    "таиланд": "THA",
    "сша": "USA",
    "германия": "DEU",
    "uk": "GBR",
    "австрия": "AUT",
    "узбекистан": "UZB",
    "китай": "CHN",
    "корея": "KOR",
    "швеция": "SWE",
    "нидерланды": "NLD",
    "испания": "ESP",
    "польша": "POL",
    "бельгия": "BEL",
    "венгрия": "HUN",
    "белоруссия": "BLR",
}

FUEL_MAP = {
    "бензин": "F",
    "дизель": "D",
    "гибрид": "HYB",
    "электро": "E",
    "электричество": "E",
}

DRIVE_MAP = {
    "4wd": "4WD",
    "awd": "4WD",
    "полный": "4WD",
    "quattro": "4WD",
    "4motion": "4WD",
    "4x4": "4WD",
    "передний": "FWD",
    "передний(ff)": "FWD",
    "ff": "FWD",
    "fwd": "FWD",
    "задний": "RWD",
    "rwd": "RWD",
    "2wd": "2WD",
    "4x2": "2WD",
}

def normalize_text(series):
    """Убирает лишние пробелы и приводит текст к единому регистру."""
    return (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
        .replace("", pd.NA)
    )


CATEGORY_COLUMNS = ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]
MERCUR_PATTERN = r"mercur|меркур"  # ловит «Mercur Auto», «Mercur Autos», «Меркур Авто»
MERCUR_NAME = "Меркур Авто"
EXPORT_REGION = "Экспорт"
# Для Chevrolet Niva в исходнике встречаются 1,7 л и аномальный ряд от 2,7 до 26,7 л.
NIVA_BROKEN_VOLUMES = [n + 0.7 for n in range(2, 27)]
NIVA_TRUE_VOLUME = 1.7
# Допустимый диапазон объёма (л): от квадроцикла до магистрального тягача
MIN_VOLUME, MAX_VOLUME = 0.5, 16.0
DEFAULT_OUTPUT = "autokz2019_clean.csv"


def read_sales(path):
    """Читает исходный CSV курса."""
    return pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")


def parse_number(series):
    """Приводит запись с пробелами и десятичной запятой к числу."""
    text = series.astype("string").str.replace(r"\s+", "", regex=True)
    return pd.to_numeric(text.str.replace(",", ".", regex=False), errors="coerce")


def select_sales(raw, dedup="raw"):
    """Удаляет пустые строки, дубли и лишние столбцы.

    dedup="raw": дубли ищутся по всем исходным столбцам (в т.ч. по дилерскому центру).
    dedup="selected": дубли ищутся уже после удаления столбцов, как в задании курса.
    """
    missing = (set(COLUMN_NAMES) | set(COLUMNS_TO_DROP)).difference(raw.columns)
    if missing:
        raise ValueError(f"В исходном CSV отсутствуют столбцы: {', '.join(sorted(missing))}")
    data = raw.dropna(how="all")
    if dedup == "raw":
        data = data.drop_duplicates()
    data = data.loc[:, list(COLUMN_NAMES)].rename(columns=COLUMN_NAMES)
    if dedup == "selected":
        data = data.drop_duplicates()
    return data.copy()


def transmission_type(series):
    """Сводит коробки к механическим и автоматическим, включая вариаторы и роботы."""
    key = normalize_text(series)
    short_key = key.str.replace(r"[\s./-]+", "", regex=True).str.translate(
        str.maketrans({"а": "a", "м": "m", "т": "t"})
    )
    manual = short_key.str.fullmatch(r"\d*mt|\d+m", na=False) | key.str.contains(
        r"мех|мкп", na=False
    )
    automatic = short_key.str.fullmatch(r"\d*at|\d+a", na=False) | key.str.contains(
        r"cvt|вариатор|amt|амт|dsg|dct|pdk|tronic|powershift|акп|автомат", na=False
    )
    result = pd.Series(pd.NA, index=series.index, dtype="string")
    result.loc[manual & ~automatic] = "Механика"
    result.loc[automatic & ~manual] = "Автомат"
    return result


def engine_volume(data):
    """Возвращает объём в литрах и словарь счётчиков исправлений для журнала очистки."""
    text = normalize_text(data["engine_volume"])
    liters = parse_number(text.str.extract(r"(\d+[.,]?\d*)")[0])  # берём число, отбрасывая L, MPI, GDI, T, G
    brand = normalize_text(data["brand"])
    model = normalize_text(data["model"])

    # Мощность в л.с. вместо объёма (Jaguar I-Pace «400 Л.С.»): число есть, объёма нет
    horsepower = text.str.contains(r"л\.?\s*с|hp|квт|kw", na=False)
    niva = (
        brand.eq("chevrolet")
        & model.isin(["niva", "нива"])
        & liters.isin(NIVA_BROKEN_VOLUMES)
    ).fillna(False)
    liters = liters.mask(niva, NIVA_TRUE_VOLUME).mask(horsepower)

    # Нулевой и невозможный объём не бывает: для ДВС это ошибка ввода, для электро это NaN
    impossible = liters.notna() & ~liters.between(MIN_VOLUME, MAX_VOLUME)
    liters = liters.mask(impossible)
    stats = {
        "niva_fixed": int(niva.sum()),
        "horsepower_in_volume": int(horsepower.sum()),
        "out_of_range_to_nan": int(impossible.sum()),
        "unparsed_to_nan": int((text.notna() & liters.isna() & ~horsepower & ~impossible).sum()),
    }
    return liters, stats


def clean_sales(raw, dedup="raw"):
    """Возвращает очищенную таблицу с датами, числовыми полями и категориями."""
    data = select_sales(raw, dedup)
    for column in ["quantity", "unit_price", "total_price"]:
        data[column] = parse_number(data[column])
    data["model_year"] = parse_number(data["model_year"]).astype("Int64")
    data["country"] = normalize_text(data["country"]).map(COUNTRY_MAP).astype("string")
    data["fuel_type"] = normalize_text(data["fuel_type"]).map(FUEL_MAP)
    drive = normalize_text(data["drive_type"]).str.replace("х", "x", regex=False)
    data["drive_type"] = drive.str.replace(" ", "", regex=False).map(DRIVE_MAP)
    company = data["company"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    is_mercur = normalize_text(company).str.contains(MERCUR_PATTERN, na=False)
    data["company"] = company.mask(is_mercur, MERCUR_NAME)
    for column in ["region", "province"]:
        data[column] = normalize_text(data[column]).str.title()

    year = parse_number(data["year"])
    month = normalize_text(data["month"]).map(MONTH_NUMBERS)
    date = pd.to_datetime({"year": year, "month": month, "day": 1}, errors="coerce")
    if date.isna().any():
        invalid = data.loc[date.isna(), ["year", "month"]].drop_duplicates()
        raise ValueError(f"Нераспознанные год или месяц:\n{invalid.to_string(index=False)}")
    data["sale_date"] = date + pd.offsets.MonthEnd(0)
    data = data.drop(columns=["year", "month"])

    data["transmission"] = transmission_type(data["transmission"])
    data["engine_volume"], volume_stats = engine_volume(data)
    data["is_export"] = data["region"].eq(EXPORT_REGION)  # экспорт не относится к региональному рынку
    data.attrs["cleaning_log"] = {"engine_volume": volume_stats, "mercur_rows": int(is_mercur.sum())}
    for column in CATEGORY_COLUMNS:
        data[column] = data[column].astype("category")
    return data


def write_sales(data, path):
    """Сохраняет CSV с заголовками и датами ISO."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Путь к исходному CSV")
    parser.add_argument("output", nargs="?", default=DEFAULT_OUTPUT, help="Путь к итоговому CSV")
    parser.add_argument("--dedup", choices=["raw", "selected"], default="raw",
                        help="Когда удалять дубли: по всем исходным столбцам или после их отбора")
    args = parser.parse_args()
    data = clean_sales(read_sales(args.source), args.dedup)
    write_sales(data, args.output)
    print(f"Сохранено {len(data):,} строк в {args.output}")


if __name__ == "__main__":
    main()
