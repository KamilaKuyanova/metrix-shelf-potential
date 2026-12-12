"""Самопроверка на val_pairs. Владелец: участник 3.

Честная схема: модель учится на части val_pairs и предсказывает остальные, деление — по точкам
(в test_pairs точки другие, чем в val_pairs). Рядом всегда стартовое решение из starter.ipynb.

Шкалы как у организаторов: 0 — стартовое решение, 100 — идеальный ответ.
S2 и S3 здесь — приближения: настоящий потенциал знает только генератор, у нас есть лишь val_pairs.
"""
import datetime as dt

import numpy as np
import pandas as pd

from .categories import KA_LABEL, make_categories
from .config import CV_FOLDS, DISCOUNT, HIST_END, MAX_NEW_PER_REP, REPORTS, SEED
from .plan import add_economics, pick_new


# ---------- метрики ----------
def male(pred, y):
    """Средний модуль ошибки по ln(1 + штуки) — на нём считается S1."""
    return float(np.mean(np.abs(np.log1p(np.clip(pred, 0, None)) - np.log1p(y))))


def self_check(pred, y):
    y = np.asarray(y, float)
    pred = np.clip(np.asarray(pred, float), 0, None)
    m = y > 0
    return {"n": int(len(y)),
            "ошибка в разах": round(float(np.exp(male(pred, y))), 3),
            "WAPE": round(float(np.abs(pred - y).sum() / y.sum()), 3),
            "в пределах ±30%": round(float((np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()), 3),
            "прогноз / факт": round(float(pred.sum() / y.sum()), 2)}


# ---------- стартовое решение, ровно как в starter.ipynb ----------
class StarterBaseline:
    name = "starter"

    def __init__(self, ctx):
        self.ctx = ctx
        ship = ctx.ship_raw.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"])
        sales = ship[(ship["doc_type"] == "отгрузка") & (ship["units"] > 0)]
        g = sales.groupby(["outlet_id", "sku_id"])
        st = pd.DataFrame({"first": g["date"].min(), "n_ship": g.size()})
        st["units"] = ship.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st.index).clip(lower=0)
        first = pd.to_datetime(st["first"])
        months = (HIST_END.year - first.dt.year) * 12 + (HIST_END.month - first.dt.month) + 1
        st["q"] = st["units"] / months.clip(lower=1)
        st = st.reset_index()
        stocked = st[st["n_ship"] >= 2].merge(ctx.outlets[["outlet_id", "cat0"]], on="outlet_id")
        self.rate = stocked.groupby(["sku_id", "cat0"])["q"].median().rename("rate").reset_index()
        self.sku_median = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()

    def fit(self, train):
        return self

    def predict(self, pairs):
        f = (pairs[["outlet_id", "sku_id"]].merge(self.ctx.outlets[["outlet_id", "cat0"]], on="outlet_id", how="left")
             .merge(self.rate, on=["sku_id", "cat0"], how="left").merge(self.sku_median, on="sku_id", how="left"))
        out = pairs[["outlet_id", "sku_id"]].copy()
        out["pred"] = f["rate"].fillna(f["sku_median"]).fillna(0).to_numpy()
        out["pred_low"] = out["pred"]
        return out


# ---------- кросс-валидация по точкам ----------
def outlet_folds(val, k=CV_FOLDS, seed=SEED):
    outlets = np.sort(val["outlet_id"].unique())
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(outlets), np.arange(len(outlets)) % k))
    return val["outlet_id"].map(fold_of).to_numpy()


def cv_predict(model_cls, ctx, val=None, seed=SEED, base=None):
    val = ctx.val if val is None else val
    folds = outlet_folds(val, seed=seed)
    out = []
    base = model_cls(ctx) if base is None else base   # тяжёлую часть (по истории) строим один раз
    for f in range(CV_FOLDS):
        tr, te = val[folds != f], val[folds == f]
        m = base.fit(tr.reset_index(drop=True))
        p = m.predict(te.reset_index(drop=True))
        p.index = te.index
        out.append(p)
    return pd.concat(out).loc[val.index]


# ---------- разрезы ----------
def segments(ctx, val, pred_cols):
    v = (val.merge(ctx.skus[["sku_id", "group"]], on="sku_id")
            .merge(ctx.outlets[["outlet_id", "cat0", "is_new", "is_key_account"]], on="outlet_id"))
    v["новая точка"] = np.where(v["is_new"], "новая", "давно работает")
    v["сеть"] = np.where(v["is_key_account"] == 1, "сеть", "одиночная")
    rows = []
    for dim in [None, "group", "cat0", "новая точка", "сеть"]:
        groups = [("всё", v)] if dim is None else list(v.groupby(dim))
        for key, d in groups:
            row = {"разрез": dim or "всё", "значение": key}
            for name, col in pred_cols.items():
                r = self_check(d[col], d["units_per_month"])
                row["n"] = r["n"]
                row[f"{name}: ошибка в разах"] = r["ошибка в разах"]
                row[f"{name}: прогноз/факт"] = r["прогноз / факт"]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- приближения S2 и S3 ----------
def s2_proxy(ctx, val, cat_col):
    """Прогноз пары = медиана настоящих значений других val-пар того же товара и той же категории."""
    v = val.copy()
    v["cat"] = cat_col
    v = v.merge(ctx.skus[["sku_id", "group"]], on="sku_id")
    preds = []
    for i, r in v.iterrows():
        same = v[(v["sku_id"] == r["sku_id"]) & (v["cat"] == r["cat"]) & (v.index != i)]
        if len(same) < 3:
            same = v[(v["group"] == r["group"]) & (v["cat"] == r["cat"]) & (v.index != i)]
        preds.append(same["units_per_month"].median() if len(same) else v["units_per_month"].median())
    return male(np.array(preds), v["units_per_month"].to_numpy())


def s3_proxy(ctx, val, pred):
    """Выручка за 2 месяца от постановок, выбранных нашим правилом только среди val-пар; провал = −стоимость партии."""
    c = add_economics(ctx, val[["outlet_id", "sku_id"]].assign(pred=pred["pred"].to_numpy(),
                                                               pred_low=pred["pred_low"].to_numpy()))
    c = c.merge(val, on=["outlet_id", "sku_id"])

    def realized(chosen):
        ok = 2 * chosen["units_per_month"] >= chosen["min_pack"]
        gain = 2 * chosen["units_per_month"] * chosen["price_kzt"] * DISCOUNT
        return float(np.where(ok, gain, -chosen["pack_kzt"]).sum())

    ideal = c.assign(pred=c["units_per_month"], pred_low=c["units_per_month"])
    ideal = add_economics(ctx, ideal[["outlet_id", "sku_id", "pred", "pred_low"]]).merge(val, on=["outlet_id", "sku_id"])
    return realized(pick_new(c)), realized(pick_new(ideal))


def starter_pick_value(ctx, val, pred):
    """Правило отбора из starter.ipynb: 2×прогноз ≥ партии, по выручке, 15 на ТП."""
    c = add_economics(ctx, val[["outlet_id", "sku_id"]].assign(pred=pred["pred"].to_numpy(),
                                                               pred_low=pred["pred"].to_numpy()))
    c = c.merge(val, on=["outlet_id", "sku_id"])
    c = c[2 * c["pred"] >= c["min_pack"]].sort_values("kzt_2m", ascending=False).groupby("rep_id").head(MAX_NEW_PER_REP)
    ok = 2 * c["units_per_month"] >= c["min_pack"]
    return float(np.where(ok, 2 * c["units_per_month"] * c["price_kzt"] * DISCOUNT, -c["pack_kzt"]).sum())


# ---------- общий отчёт ----------
def md_table(df):
    cells = [[str(c) for c in df.columns]] + [[str(x) for x in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(r) + " |" for r in cells]
    lines.insert(1, "|" + "---|" * len(df.columns))
    return "\n".join(lines)


def scale(ours, base, best):
    return round(100 * (ours - base) / (best - base), 1) if best != base else float("nan")


SPLIT_SEEDS = (SEED, 7, 123, 2026)


def stability(ctx, model_cls, y, first, n_splits, base=None):
    """S1 на нескольких разбиениях точек по фолдам: среднее, разброс и ключевые разрезы."""
    v = ctx.val.merge(ctx.skus[["sku_id", "group"]], on="sku_id").merge(
        ctx.outlets[["outlet_id", "is_key_account", "is_new"]], on="outlet_id")
    masks = {"сети": (v["is_key_account"] == 1).to_numpy(), "корма": (v["group"] == "Корма для животных").to_numpy(),
             "новые точки": v["is_new"].to_numpy(bool)}
    errs = []
    for k, sd in enumerate(SPLIT_SEEDS[:n_splits]):
        p = first if k == 0 else cv_predict(model_cls, ctx, seed=sd, base=base)
        e = np.abs(np.log1p(p["pred"].to_numpy()) - np.log1p(y))
        errs.append([e.mean()] + [e[m].mean() for m in masks.values()])
    errs = np.array(errs)
    res = {f"S1 по {n_splits} разбиениям": round(np.exp(errs[:, 0].mean()), 3),
           "S1 разброс (±)": round(np.exp(errs[:, 0].std()) - 1, 4)}
    for j, name in enumerate(masks, start=1):
        res[f"S1 {name}"] = round(np.exp(errs[:, j].mean()), 3)
    return res


def run_eval(ctx, model_cls, n_bins=6, tag="", log=print, n_splits=len(SPLIT_SEEDS)):
    val = ctx.val
    y = val["units_per_month"].to_numpy()
    shared = model_cls(ctx)
    p_ours = cv_predict(model_cls, ctx, base=shared)
    stab = stability(ctx, model_cls, y, p_ours, n_splits, base=shared)
    p_base = StarterBaseline(ctx).predict(val)

    s1_ours, s1_base = male(p_ours["pred"], y), male(p_base["pred"], y)

    # категории на val: бины по прогнозу, посчитанному так же, как на всех точках
    full = model_cls(ctx).fit(val)
    cats = make_categories(ctx, full, n_bins=n_bins)
    cat_ours = val.merge(cats, on=["outlet_id", "sku_id"], how="left")["category"].to_numpy()
    cat_base = val["outlet_id"].map(ctx.outlets.set_index("outlet_id")["cat0"]).to_numpy()
    s2_ours, s2_base = s2_proxy(ctx, val, cat_ours), s2_proxy(ctx, val, cat_base)

    s3_ours, s3_best = s3_proxy(ctx, val, p_ours)
    s3_base = starter_pick_value(ctx, val, p_base)

    summary = {
        "модель": getattr(model_cls, "name", model_cls.__name__), "tag": tag, "категорий": n_bins,
        "S1 ошибка в разах": round(np.exp(s1_ours), 3), "S1 старт": round(np.exp(s1_base), 3),
        "S1 шкала (0 старт, 100 идеал)": scale(-s1_ours, -s1_base, 0.0), **stab,
        "S2≈ ошибка в разах": round(np.exp(s2_ours), 3), "S2≈ старт": round(np.exp(s2_base), 3),
        "S2≈ шкала": scale(-s2_ours, -s2_base, 0.0),
        "S3≈ тенге": round(s3_ours), "S3≈ старт": round(s3_base), "S3≈ идеал": round(s3_best),
        "S3≈ шкала": scale(s3_ours, s3_base, s3_best),
    }
    seg = segments(ctx, val.assign(ours=p_ours["pred"].to_numpy(), start=p_base["pred"].to_numpy()),
                   {"наше": "ours", "старт": "start"})

    REPORTS.mkdir(exist_ok=True)
    seg.to_csv(REPORTS / "val_segments.csv", index=False)
    misses = (val.assign(pred=p_ours["pred"].round(1).to_numpy(),
                         err=np.abs(np.log1p(p_ours["pred"].to_numpy()) - np.log1p(y)))
                 .merge(ctx.outlets[["outlet_id", "type", "district", "is_key_account", "is_new"]], on="outlet_id")
                 .merge(ctx.skus[["sku_id", "name"]], on="sku_id")
                 .sort_values("err", ascending=False).head(20))
    misses.to_csv(REPORTS / "val_top_misses.csv", index=False)

    log_path = REPORTS / "experiments.csv"
    row = pd.DataFrame([{"время": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), **summary}])
    row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    with open(REPORTS / "val_report.md", "w", encoding="utf-8") as fh:
        fh.write("# Самопроверка на val_pairs\n\n")
        fh.write(md_table(pd.DataFrame({"показатель": list(summary), "значение": list(summary.values())})) + "\n\n")
        fh.write("## Разрезы\n\n" + md_table(seg) + "\n")

    log("самопроверка (CV по точкам, " + str(CV_FOLDS) + " фолдов):")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    log(seg.to_string(index=False))
    return summary
