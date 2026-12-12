"""Общий контекст для всех частей решения: чистые отгрузки, статистика пар и профили точек.
Владелец: участник 1. Остальные только читают ctx, не меняя его.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .clean import clean_shipments, load
from .config import HIST_END

DAYS_IN_MONTH = 30.44


@dataclass
class Context:
    outlets: pd.DataFrame      # + колонки cat0 (тип или KA), is_new, supervisor_id
    skus: pd.DataFrame
    reps: pd.DataFrame
    ship_raw: pd.DataFrame     # как в выгрузке (нужно для сравнения со стартовым решением)
    ship: pd.DataFrame         # очищенные строки
    pairs: pd.DataFrame        # статистика по каждой паре точка × товар, где были отгрузки
    profile: pd.DataFrame      # профиль точки: оборот, число SKU, доли групп
    val: pd.DataFrame
    test: pd.DataFrame
    hist_end: pd.Timestamp = HIST_END
    shipped: set = field(default_factory=set)   # все пары с любой отгрузкой за год
    val_set: set = field(default_factory=set)


def pair_stats(s, hist_end=HIST_END):
    """Одна строка на пару с отгрузками: когда, сколько, в каком ритме."""
    key = ["outlet_id", "sku_id"]
    sh = s[s["doc_type"] == "отгрузка"]
    g = sh.groupby(key)
    st = g.agg(first=("date", "min"), last=("date", "max"),
               n_ship=("date", "nunique"), units_in=("units", "sum"))
    ret = s[s["doc_type"] == "возврат"].groupby(key)["units"].sum()
    st["units_ret"] = ret.reindex(st.index).fillna(0)
    st["units"] = (st["units_in"] + st["units_ret"]).clip(lower=0)

    dates = sh[key + ["date"]].drop_duplicates().sort_values(key + ["date"])
    dates["gap"] = dates.groupby(key)["date"].diff().dt.days
    st["med_gap_days"] = dates.groupby(key)["gap"].median()

    st["days_since_last"] = (hist_end - st["last"]).dt.days
    st["months_active"] = (((hist_end - st["first"]).dt.days + 1) / DAYS_IN_MONTH).clip(lower=1)
    st["rate"] = st["units"] / st["months_active"]          # штук в месяц с первой отгрузки
    st["stocked"] = st["n_ship"] >= 2                         # одна отгрузка — товар мог не пойти
    return st.reset_index()


def outlet_profile(s, skus, outlets, hist_end=HIST_END):
    """Масштаб точки и что она берёт: оборот в месяц, число SKU, доля каждой группы в тенге."""
    sh = s[s["doc_type"] == "отгрузка"].merge(skus[["sku_id", "group"]], on="sku_id")
    first = sh.groupby("outlet_id")["date"].min()
    months = (((hist_end - first).dt.days + 1) / DAYS_IN_MONTH).clip(lower=1)
    prof = pd.DataFrame({
        "months_hist": months,
        "kzt_month": sh.groupby("outlet_id")["amount_kzt"].sum() / months,
        "units_month": sh.groupby("outlet_id")["units"].sum() / months,
        "n_skus": sh.groupby("outlet_id")["sku_id"].nunique(),
    })
    share = sh.pivot_table(index="outlet_id", columns="group", values="amount_kzt", aggfunc="sum", fill_value=0)
    share = share.div(share.sum(axis=1), axis=0).add_prefix("share_")
    prof = prof.join(share).reindex(outlets["outlet_id"])
    prof.index.name = "outlet_id"
    return prof.reset_index()


def build_context(data_dir, log=print):
    d = load(data_dir)
    ship = clean_shipments(d["shipments"], d["skus"], log=log)
    outlets = d["outlets"].merge(d["reps"][["rep_id", "supervisor_id"]], on="rep_id", how="left")
    outlets["cat0"] = np.where(outlets["is_key_account"] == 1, "KA", outlets["type"])
    outlets["is_new"] = outlets["opened_at"].notna()
    pairs = pair_stats(ship)
    ctx = Context(
        outlets=outlets, skus=d["skus"], reps=d["reps"], ship_raw=d["shipments"], ship=ship,
        pairs=pairs, profile=outlet_profile(ship, d["skus"], outlets),
        val=d["val_pairs"], test=d["test_pairs"],
        shipped=set(zip(ship["outlet_id"], ship["sku_id"])),
        val_set=set(zip(d["val_pairs"]["outlet_id"], d["val_pairs"]["sku_id"])),
    )
    log(f"контекст: точек {len(outlets):,}, пар с отгрузками {len(pairs):,} "
        f"(стоящих {int(pairs['stocked'].sum()):,}), val {len(ctx.val):,}, test {len(ctx.test):,}")
    return ctx


def all_pairs(ctx):
    return pd.MultiIndex.from_product(
        [ctx.outlets["outlet_id"], ctx.skus["sku_id"]], names=["outlet_id", "sku_id"]).to_frame(index=False)
