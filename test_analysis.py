import pandas as pd

import analysis as a


def _raw():
    return pd.DataFrame({
        "name": ["Кофе «Хауз»", "кофе хауз", "Бар Один", "Пиццерия"],
        "category": ["кофейня", "кофейня", "бар,паб", "пиццерия"],
        "address": ["Москва, Тверская, 1", "Москва, Тверская, 1 ", "Москва, Арбат, 5", "Москва, Ленинский, 10"],
        "district": ["Центральный административный округ"] * 3 + ["Южный административный округ"],
        "hours": ["ежедневно, круглосуточно", "ежедневно, круглосуточно", "пн-вс 18:00–02:00", None],
        "rating": [4.5, 4.5, 4.7, 4.1],
        "middle_avg_bill": [400, 400, 0, 900],
        "chain": [1, 1, 0, 1],
        "seats": [30, 30, 0, 50],
    })


def test_normalize_name():
    assert a.normalize_name("  Кофе «Хауз» ") == "кофе хауз"


def test_duplicates_removed_and_category_renamed():
    df = a.clean(_raw())
    assert len(df) == 3
    assert "бар/паб" in set(df["category"])


def test_district_short_and_24_7():
    df = a.clean(_raw())
    assert set(df["district_short"]) == {"ЦАО", "ЮАО"}
    assert df["is_24_7"].sum() == 1


def test_zero_bill_and_seats_become_missing():
    bar = a.clean(_raw()).query("category == 'бар/паб'").iloc[0]
    assert pd.isna(bar["bill"]) and pd.isna(bar["seats"])


def test_by_district_counts_bars():
    t = a.by_district(a.clean(_raw()))
    assert t.loc["ЦАО", "баров"] == 1
