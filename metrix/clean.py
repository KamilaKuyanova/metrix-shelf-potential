"""Загрузка и очистка данных. Владелец: участник 1.

Что чистим (цифры по выгрузке 12 месяцев):
- дубли документов: одна и та же строка (doc_id, sku_id, doc_type) записана дважды (~2 900 строк);
- ошибки количества: сумма в тенге верная, а штуки ×10 или ÷10 (~4 900 строк).
  Признак — amount_kzt / (units × price) далеко от обычных 0,93–1,0. Штуки восстанавливаем по сумме.
- возвраты (doc_type = возврат, отрицательные штуки) оставляем: их вычитают в features.pair_stats.
"""
import numpy as np
import pandas as pd

from .config import DISCOUNT

FILES = ["outlets", "skus", "reps", "shipments", "val_pairs", "test_pairs"]


def load(data_dir):
    d = {name: pd.read_csv(data_dir / f"{name}.csv") for name in FILES}
    d["outlets"]["opened_at"] = pd.to_datetime(d["outlets"]["opened_at"])
    d["shipments"]["date"] = pd.to_datetime(d["shipments"]["date"])
    return d


def clean_shipments(ship, skus, log=print):
    n0 = len(ship)
    s = ship.drop_duplicates(["doc_id", "sku_id", "doc_type"], keep="first").copy()
    n_dup = n0 - len(s)

    sk = skus.set_index("sku_id")
    price = s["sku_id"].map(sk["price_kzt"])
    pack = s["sku_id"].map(sk["min_pack"])
    units_abs = s["units"].abs()
    ratio = s["amount_kzt"].abs() / (units_abs * price).replace(0, np.nan)
    bad = (ratio < 0.5) | (ratio > 2) | (units_abs == 0)

    restored = s["amount_kzt"].abs() / (price * DISCOUNT)
    # отгрузки идут целыми партиями: прижимаем восстановленное число к кратному min_pack
    snapped = np.maximum(1, np.round(restored / pack)) * pack
    restored = np.where(s["doc_type"] == "отгрузка", snapped, np.round(restored))
    restored = np.sign(s["units"].where(s["units"] != 0, 1)) * restored

    s["units_raw"] = s["units"]
    s["qty_fixed"] = bad
    s.loc[bad, "units"] = restored[bad.to_numpy()].astype(int)
    s["units"] = s["units"].astype(int)
    s["month"] = s["date"].dt.to_period("M").astype(str)

    log(f"очистка: строк {n0:,} -> {len(s):,} (дублей {n_dup:,}); "
        f"исправлено количество в {int(bad.sum()):,} строках; возвратов {int((s['doc_type'] == 'возврат').sum()):,}")
    return s
