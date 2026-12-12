"""Категории точек для каждого товара. Владелец: участник 2.

S2 оценивает категорию медианой настоящего потенциала её точек, поэтому делим точки
по прогнозу потенциала: внутри каждого SKU — N корзин по квантилям прогноза; сети — отдельно (KA).
Портрет категории (кто в ней) — в reports/category_portraits.csv; дальше его стоит заменить
правилом неглубокого дерева решений, понятным менеджеру.
"""
import numpy as np
import pandas as pd

from .features import all_pairs

LABELS = {
    3: ["сильная", "средняя", "слабая"],
    4: ["сильная", "выше средней", "ниже средней", "слабая"],
    5: ["сильная", "выше средней", "средняя", "ниже средней", "слабая"],
    6: ["сильная", "выше средней", "средняя", "ниже средней", "слабая", "не для этого товара"],
}
KA_LABEL = "KA: сеть"


def make_categories(ctx, model, n_bins=6, potential=None):
    """-> DataFrame[outlet_id, sku_id, category, potential] на все 3 000 × 40 пар."""
    if potential is None:
        potential = model.predict(all_pairs(ctx))
    c = potential.merge(ctx.outlets[["outlet_id", "is_key_account"]], on="outlet_id")
    c = c.rename(columns={"pred": "potential"})
    labels = LABELS[n_bins]
    single = c["is_key_account"] == 0
    pct = c[single].groupby("sku_id")["potential"].rank(method="average", pct=True, ascending=False)
    idx = np.clip(np.ceil(pct * n_bins).astype(int) - 1, 0, n_bins - 1)
    c["category"] = KA_LABEL
    c.loc[single, "category"] = [f"{i + 1}. {labels[i]}" for i in idx]
    return c[["outlet_id", "sku_id", "category", "potential"]]


def portraits(ctx, cats):
    """Кто попал в категорию: размер, медиана потенциала, самый частый тип и местность, оборот точки."""
    o = ctx.outlets[["outlet_id", "type", "locality", "district"]].merge(
        ctx.profile[["outlet_id", "kzt_month"]], on="outlet_id")
    c = cats.merge(o, on="outlet_id").merge(ctx.skus[["sku_id", "name"]], on="sku_id")
    top = lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})"
    return (c.groupby(["sku_id", "name", "category"])
            .agg(outlets=("outlet_id", "size"), potential_median=("potential", "median"),
                 top_type=("type", top), top_locality=("locality", top),
                 outlet_kzt_month_median=("kzt_month", "median"), example_outlet=("outlet_id", "first"))
            .round(1).reset_index())
