"""Загрузка, очистка и анализ данных о заведениях общепита Москвы."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLOR = "#2F5D8C"
ACCENT = "#C8553D"
LIGHT = "#C9D6E3"

DISTRICT_SHORT = {
    "Центральный административный округ": "ЦАО",
    "Северный административный округ": "САО",
    "Северо-Восточный административный округ": "СВАО",
    "Восточный административный округ": "ВАО",
    "Юго-Восточный административный округ": "ЮВАО",
    "Южный административный округ": "ЮАО",
    "Юго-Западный административный округ": "ЮЗАО",
    "Западный административный округ": "ЗАО",
    "Северо-Западный административный округ": "СЗАО",
}
PRICE_ORDER = ["низкие", "средние", "выше среднего", "высокие"]


# ---------- Загрузка и очистка ----------

def load_places(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"name", "category", "district", "rating"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В CSV нет обязательных колонок: {', '.join(sorted(missing))}")
    return clean(df)


def normalize_name(name: str) -> str:
    """Нижний регистр, без кавычек и лишних пробелов — для поиска дублей и сетей."""
    name = str(name).lower().replace("ё", "е")
    name = re.sub(r"[«»\"'`]", "", name)
    return re.sub(r"\s+", " ", name).strip()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["name_norm"] = df["name"].map(normalize_name)
    df["address_norm"] = df["address"].astype(str).str.lower().str.strip()
    df = df.drop_duplicates(["name_norm", "address_norm"]).copy()
    df["district_short"] = df["district"].map(DISTRICT_SHORT).fillna(df["district"])
    df["category"] = df["category"].replace({"бар,паб": "бар/паб"})
    df["is_24_7"] = df["hours"].fillna("").str.contains("круглосуточно") & df["hours"].fillna("").str.contains("ежедневно")
    # Средний чек: отбрасываем нули и явные выбросы (выше 99-го перцентиля)
    bill = df["middle_avg_bill"].where(df["middle_avg_bill"] > 0)
    df["bill"] = bill.where(bill <= bill.quantile(0.99))
    df["seats"] = df["seats"].where(df["seats"] > 0)
    return df.drop(columns=["address_norm"])


# ---------- Метрики ----------

def summary(df: pd.DataFrame) -> dict:
    return {
        "places": len(df),
        "categories": df["category"].nunique(),
        "chain_share": round(df["chain"].mean() * 100, 1),
        "median_rating": df["rating"].median(),
        "median_bill": int(df["bill"].median()),
        "bill_known": int(df["bill"].notna().sum()),
        "center_share": round((df["district_short"] == "ЦАО").mean() * 100, 1),
    }


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("category")
            .agg(заведений=("name", "size"),
                 доля_сетевых=("chain", lambda s: round(s.mean() * 100, 1)),
                 медиана_рейтинга=("rating", "median"),
                 медиана_чека=("bill", "median"),
                 медиана_мест=("seats", "median"))
            .sort_values("заведений", ascending=False))


def by_district(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("district_short")
            .agg(заведений=("name", "size"),
                 баров=("category", lambda s: int((s == "бар/паб").sum())),
                 медиана_рейтинга=("rating", "median"),
                 медиана_чека=("bill", "median"))
            .sort_values("заведений", ascending=False))


def top_chains(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    chains = df[df["chain"] == 1]
    t = (chains.groupby("name_norm")
         .agg(название=("name", lambda s: s.mode().iloc[0]), точек=("name", "size"),
              категория=("category", lambda s: s.mode().iloc[0]), рейтинг=("rating", "mean"))
         .sort_values("точек", ascending=False).head(n).reset_index(drop=True))
    t["рейтинг"] = t["рейтинг"].round(2)
    t.index = t.index + 1
    return t


# ---------- Графики ----------

def _style(ax, grid="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _label_bars(ax, bars, fmt="{:.0f}", pad=0.01):
    mx = max(b.get_width() for b in bars)
    for b in bars:
        ax.text(b.get_width() + mx * pad, b.get_y() + b.get_height() / 2,
                fmt.format(b.get_width()).replace(",", " "), va="center", fontsize=10)
    ax.set_xlim(0, mx * 1.15)


def plot_categories(df, path):
    t = df["category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [ACCENT if c == "бар/паб" else COLOR for c in t.index]
    bars = ax.barh(t.index, t.values, color=colors)
    _label_bars(ax, bars, "{:,.0f}")
    ax.set_title("Количество заведений по категориям", fontsize=14, fontweight="bold")
    ax.set_xlabel("Заведений")
    _style(ax)
    _save(fig, path)


def plot_districts(df, path):
    t = pd.crosstab(df["district_short"], df["category"])
    t = t.loc[t.sum(axis=1).sort_values().index]
    order = df["category"].value_counts().index
    t = t[order]
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.get_cmap("tab10")
    left = pd.Series(0, index=t.index)
    for i, cat in enumerate(order):
        ax.barh(t.index, t[cat], left=left, label=cat, color=cmap(i))
        left += t[cat]
    for y, total in enumerate(left):
        ax.text(total + 15, y, f"{total:,}".replace(",", " "), va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, left.max() * 1.1)
    ax.set_title("Заведения по административным округам и категориям", fontsize=14, fontweight="bold")
    ax.set_xlabel("Заведений")
    ax.legend(ncol=4, frameon=False, loc="lower right", fontsize=9)
    _style(ax)
    _save(fig, path)


def plot_bill_by_district(df, path):
    t = df.groupby("district_short")["bill"].median().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(t.index, t.values, color=[ACCENT if d == "ЦАО" else COLOR for d in t.index])
    _label_bars(ax, bars, "{:,.0f} ₽")
    ax.set_title("Медианный средний чек по округам", fontsize=14, fontweight="bold")
    ax.set_xlabel("Средний чек, ₽")
    _style(ax)
    _save(fig, path)


def plot_rating_by_category(df, path):
    order = df.groupby("category")["rating"].median().sort_values().index
    data = [df.loc[df["category"] == c, "rating"] for c in order]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bp = ax.boxplot(data, vert=False, tick_labels=list(order), showfliers=False, patch_artist=True,
                    medianprops={"color": "white", "linewidth": 2})
    for patch, c in zip(bp["boxes"], order):
        patch.set_facecolor(ACCENT if c == "бар/паб" else COLOR)
    for i, d in enumerate(data, 1):
        ax.text(5.03, i, f"{d.median():.1f}", va="center", fontsize=10)
    ax.set_xlim(3.0, 5.15)
    ax.set_title("Рейтинг заведений по категориям (Яндекс Карты)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Рейтинг (без выбросов); справа — медиана")
    _style(ax)
    _save(fig, path)


def plot_chain_share(df, path):
    t = (df.groupby("category")["chain"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(t.index, 100, color=LIGHT, label="Несетевые")
    bars = ax.barh(t.index, t.values, color=COLOR, label="Сетевые")
    for b in bars:
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{b.get_width():.0f}%", va="center", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_title("Доля сетевых заведений по категориям", fontsize=14, fontweight="bold")
    ax.set_xlabel("%")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    _style(ax)
    _save(fig, path)


def plot_bars_map(df, geojson_path, path):
    fig, ax = plt.subplots(figsize=(10, 10))
    if geojson_path and Path(geojson_path).exists():
        geo = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
        for f in geo["features"]:
            g = f["geometry"]
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            for poly in polys:
                xs, ys = zip(*poly[0])
                ax.fill(xs, ys, facecolor="#F2F4F7", edgecolor="#8A97A8", linewidth=0.8)
            ref = f["properties"].get("ref")
            sub = df[df["district"] == f["properties"].get("name")]
            if ref and len(sub):
                ax.text(sub["lng"].median(), sub["lat"].median(), ref, fontsize=11,
                        fontweight="bold", color="#44505F", ha="center", alpha=0.8)
    other = df[df["category"] != "бар/паб"]
    bars = df[df["category"] == "бар/паб"]
    ax.scatter(other["lng"], other["lat"], s=2, color="#9AA5B1", alpha=0.35, label="Другие заведения")
    ax.scatter(bars["lng"], bars["lat"], s=7, color=ACCENT, alpha=0.8, label=f"Бары и пабы ({len(bars)})")
    ax.set_xlim(37.33, 37.90)
    ax.set_ylim(55.55, 55.92)
    ax.set_aspect(1 / 0.565)  # поправка на широту Москвы
    ax.axis("off")
    ax.set_title("Бары и пабы на карте Москвы", fontsize=15, fontweight="bold")
    ax.legend(loc="lower left", frameon=False, markerscale=3)
    _save(fig, path)


# ---------- Отчёт ----------

def fmt(n) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def _md(df: pd.DataFrame, index_name: str) -> str:
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            if isinstance(v, float):
                cells.append("—" if pd.isna(v) else (f"{v:g}" if v < 100 else fmt(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(df: pd.DataFrame, raw_rows: int, path: Path) -> None:
    s = summary(df)
    cat = by_category(df)
    dist = by_district(df)
    bars = df[df["category"] == "бар/паб"]
    bar_dist = dist["баров"].sort_values(ascending=False)
    text = f"""# Отчёт: рынок заведений общественного питания Москвы

Источник: данные Яндекс Карт и Яндекс Бизнеса (лето 2022 года), датасет `moscow_places.csv`.

## Сводка

| Показатель | Значение |
| --- | --- |
| Строк в исходных данных | {fmt(raw_rows)} |
| Заведений после удаления дублей | {fmt(s['places'])} |
| Категорий | {s['categories']} |
| Доля сетевых заведений | {s['chain_share']} % |
| Доля заведений в ЦАО | {s['center_share']} % |
| Медианный рейтинг | {s['median_rating']} |
| Медианный средний чек (известен у {fmt(s['bill_known'])} заведений) | {fmt(s['median_bill'])} ₽ |

## Категории

{_md(cat, "Категория")}

![Категории](01_categories.png)

## Округа

{_md(dist, "Округ")}

![Округа](02_districts.png)

![Средний чек](03_bill_by_district.png)

## Рейтинги и сети

![Рейтинг](04_rating_by_category.png)

![Сети](05_chain_share.png)

### Крупнейшие сети

{_md(top_chains(df), "№")}

## Фокус: бары и пабы

- Всего баров и пабов: **{len(bars)}** ({len(bars) / len(df) * 100:.1f} % рынка).
- Больше всего — в {bar_dist.index[0]} ({bar_dist.iloc[0]}), {bar_dist.index[1]} ({bar_dist.iloc[1]}) и {bar_dist.index[2]} ({bar_dist.iloc[2]}).
- Медианный рейтинг — **{bars['rating'].median()}** — самый высокий среди всех категорий.
- Медианный средний чек — **{fmt(bars["bill"].median())} ₽** (на уровне ресторанов, это максимум); сетевых — только {bars['chain'].mean() * 100:.0f} %.

![Карта баров](06_bars_map.png)

## Ограничения

- Данные — срез лета 2022 года; рынок с тех пор изменился.
- Средний чек и число мест известны не у всех заведений (≈ 37 % и 57 %).
- Признак «сетевое» взят из исходных данных и может быть неточным.
- Рейтинг Яндекс Карт отражает оценки пользователей, а не объективное качество.
"""
    path.write_text(text, encoding="utf-8")
