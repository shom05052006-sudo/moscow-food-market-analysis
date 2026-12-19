"""Запуск анализа: python main.py [--input data/moscow_places.csv] [--out output]"""
import argparse
from pathlib import Path

import pandas as pd

import analysis as a


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ рынка общепита Москвы")
    parser.add_argument("--input", default="data/moscow_places.csv", help="CSV с заведениями")
    parser.add_argument("--geo", default="data/admin_level_geomap.geojson", help="Границы округов (GeoJSON)")
    parser.add_argument("--out", default="output", help="Папка для результатов")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw_rows = len(pd.read_csv(args.input))
    df = a.load_places(args.input)

    a.plot_categories(df, out / "01_categories.png")
    a.plot_districts(df, out / "02_districts.png")
    a.plot_bill_by_district(df, out / "03_bill_by_district.png")
    a.plot_rating_by_category(df, out / "04_rating_by_category.png")
    a.plot_chain_share(df, out / "05_chain_share.png")
    a.plot_bars_map(df, args.geo, out / "06_bars_map.png")

    df.drop(columns=["name_norm"]).to_csv(out / "places_clean.csv", index=False, encoding="utf-8-sig")
    a.by_category(df).to_csv(out / "by_category.csv", encoding="utf-8-sig")
    a.by_district(df).to_csv(out / "by_district.csv", encoding="utf-8-sig")
    a.write_report(df, raw_rows, out / "report.md")

    s = a.summary(df)
    print(f"Заведений: {s['places']} (строк в исходных данных: {raw_rows})")
    print(f"Сетевых: {s['chain_share']} % | в ЦАО: {s['center_share']} %")
    print(f"Медианный рейтинг: {s['median_rating']} | медианный чек: {s['median_bill']} ₽")
    print(f"Готово: результаты в папке {out}/")


if __name__ == "__main__":
    main()
