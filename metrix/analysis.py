"""Анализ для жюри: где идея «похожие точки продают похоже» работает, где ломается и почему.
Запуск: python -m metrix.analysis   ->  reports/analysis.md (+ csv рядом). Владелец: участник 3.
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from .categories import make_categories, portraits
from .config import DATA, REPORTS
from .evaluate import StarterBaseline, cv_predict, md_table, outlet_folds
from .features import all_pairs, build_context, outlet_profile, pair_stats
from .model import PairGBM, TypeMedianShrink
from .pairfeat import PairFeatures
from .plan import stale_mask


def err(pred, y):
    return float(np.exp(np.mean(np.abs(np.log1p(np.clip(pred, 0, None)) - np.log1p(y)))))


def shifted_rule(x, ly, folds):
    """Правило «значение признака + сдвиг», сдвиг учится на других фолдах (честно)."""
    out = np.zeros(len(x))
    for f in np.unique(folds):
        tr = folds != f
        out[~tr] = x[~tr] + np.median(ly[tr] - x[tr])
    return np.expm1(out)


def similarity_table(ctx, X, y, p_gbm, p_start):
    """По группам и товарам: насколько знание о похожих точках помогает против «средней по товару»."""
    ly = np.log1p(y)
    folds = outlet_folds(ctx.val)
    rules = {
        "средняя по товару": X["sku_med"].to_numpy(),
        "тот же тип точки": X["cat_med"].to_numpy(),
        "тип + сила точки": X["base"].to_numpy(),
    }
    preds = {k: shifted_rule(np.nan_to_num(v), ly, folds) for k, v in rules.items()}
    preds["модель"] = p_gbm
    preds["старт"] = p_start
    v = ctx.val.merge(ctx.skus[["sku_id", "name", "group"]], on="sku_id")
    rows = []
    for level, key in [("группа", "group"), ("товар", "name")]:
        for k, idx in v.groupby(key).groups.items():
            i = np.asarray(list(idx))
            r = {"уровень": level, "что": k, "пар": len(i)}
            for name, p in preds.items():
                r[name] = round(err(p[i], y[i]), 2)
            base_e, sim_e = r["средняя по товару"], r["тип + сила точки"]
            r["выигрыш от похожести, %"] = round(100 * (np.log(base_e) - np.log(sim_e)) / np.log(base_e), 0)
            rows.append(r)
    return pd.DataFrame(rows)


def selection_bias(ctx, X, y):
    """Перекос выбора: продажи там, где товар уже стоит, против продаж после новой постановки."""
    v = ctx.val.merge(ctx.skus[["sku_id", "group"]], on="sku_id").assign(
        cat_med=np.expm1(X["cat_med"].to_numpy()), pen=X["cat_pen"].to_numpy(), y=y)
    by_group = v.groupby("group").agg(
        пар=("y", "size"),
        **{"медиана там, где стоит (тот же тип), шт.": ("cat_med", "median")},
        **{"медиана после постановки, шт.": ("y", "median")}).round(1)
    by_group["во сколько раз завышено"] = (by_group.iloc[:, 1] / by_group.iloc[:, 2]).round(2)
    v["доля похожих точек, где товар уже стоит"] = pd.cut(v["pen"], [0, 0.2, 0.4, 0.6, 1.0], include_lowest=True)
    by_pen = v.groupby("доля похожих точек, где товар уже стоит", observed=True).apply(
        lambda d: pd.Series({"пар": len(d), "факт / медиана стоящих": round(float(np.median((d.y + 1) / (d.cat_med + 1))), 2)}),
        include_groups=False)
    return by_group.reset_index(), by_pen.reset_index()


def dns_backtest(ctx, cut="2026-08-31"):
    """Правило «товар не двигается» на истории до cut: сколько отмеченных пар потом всё же заказали."""
    cut = pd.Timestamp(cut)
    before = ctx.ship[ctx.ship["date"] <= cut]
    after = ctx.ship[(ctx.ship["date"] > cut) & (ctx.ship["doc_type"] == "отгрузка")]
    reordered = set(zip(after["outlet_id"], after["sku_id"]))
    ps = pair_stats(before, hist_end=cut)
    ps["потом заказали"] = [(a, b) in reordered for a, b in zip(ps["outlet_id"], ps["sku_id"])]
    rows = []
    for name, m in [("наше: 2,5 обычных интервала (>10 нед.) или одна отгрузка без повтора", stale_mask(ps)),
                    ("стартовое: больше 10 недель без отгрузки", ps["days_since_last"] > 70)]:
        flagged = ps[m]
        dead = ps[~ps["потом заказали"]]
        rows.append({"правило": name, "отмечено пар": len(flagged),
                     "ошибка: потом заказали, %": round(100 * flagged["потом заказали"].mean(), 1),
                     "нашли из реально «мёртвых», %": round(100 * m[~ps["потом заказали"]].mean(), 1),
                     "всего «мёртвых»": len(dead)})
    return pd.DataFrame(rows)


def category_stability(ctx, cats_now, cut="2026-10-31"):
    """Категории без последнего месяца: сколько точек сменили категорию."""
    cut = pd.Timestamp(cut)
    ship = ctx.ship[ctx.ship["date"] <= cut]
    ctx2 = replace(ctx, ship=ship, hist_end=cut, pairs=pair_stats(ship, hist_end=cut),
                   profile=outlet_profile(ship, ctx.skus, ctx.outlets, hist_end=cut),
                   shipped=set(zip(ship["outlet_id"], ship["sku_id"])))
    m2 = PairGBM(ctx2).fit(ctx.val)
    cats_prev = make_categories(ctx2, m2)
    j = cats_now.merge(cats_prev, on=["outlet_id", "sku_id"], suffixes=("_now", "_prev"))
    changed = j["category_now"] != j["category_prev"]
    rank = lambda s: s.str.extract(r"^(\d)")[0].astype(float)
    jump = (rank(j["category_now"]) - rank(j["category_prev"])).abs()
    return {"пар": len(j), "сменили категорию, %": round(100 * changed.mean(), 1),
            "сдвиг больше чем на одну ступень, %": round(100 * (jump > 1).mean(), 1)}


def top_misses(ctx, y, pred, n=3):
    v = ctx.val.assign(прогноз=np.round(pred, 1), ошибка_в_разах=np.exp(np.abs(np.log1p(pred) - np.log1p(y))).round(1))
    v = (v.merge(ctx.outlets[["outlet_id", "type", "district", "locality", "is_key_account", "is_new"]], on="outlet_id")
          .merge(ctx.skus[["sku_id", "name"]], on="sku_id").merge(ctx.profile[["outlet_id", "kzt_month", "n_skus"]], on="outlet_id"))
    v["kzt_month"] = v["kzt_month"].round(-3)
    return v.sort_values("ошибка_в_разах", ascending=False).head(n)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = build_context(DATA)
    y = ctx.val["units_per_month"].to_numpy()
    X = PairFeatures(ctx).build(ctx.val)
    p_gbm = cv_predict(PairGBM, ctx)["pred"].to_numpy()
    p_start = StarterBaseline(ctx).predict(ctx.val)["pred"].to_numpy()
    p_simple = cv_predict(TypeMedianShrink, ctx)["pred"].to_numpy()

    sim = similarity_table(ctx, X, y, p_gbm, p_start)
    bias_g, bias_pen = selection_bias(ctx, X, y)
    dns = dns_backtest(ctx)
    model = PairGBM(ctx).fit(ctx.val)
    cats = make_categories(ctx, model)
    stab = category_stability(ctx, cats)
    port = portraits(ctx, cats)
    miss = top_misses(ctx, y, p_gbm)

    ladder = pd.DataFrame([
        {"шаг": "стартовое решение (медиана по типу точки)", "ошибка в разах": round(err(p_start, y), 3)},
        {"шаг": "то же × поправка на перекос по группе товаров", "ошибка в разах": round(err(p_simple, y), 3)},
        {"шаг": "тип + сила точки + сдвиг (одна формула)", "ошибка в разах":
            round(err(shifted_rule(np.nan_to_num(X['base'].to_numpy()), np.log1p(y), outlet_folds(ctx.val)), y), 3)},
        {"шаг": "LightGBM на 28 признаках пары", "ошибка в разах": round(err(p_gbm, y), 3)},
    ])

    REPORTS.mkdir(exist_ok=True)
    sim.to_csv(REPORTS / "similarity_by_sku.csv", index=False)
    port.to_csv(REPORTS / "category_portraits.csv", index=False)
    with open(REPORTS / "analysis.md", "w", encoding="utf-8") as fh:
        w = lambda s="": fh.write(s + "\n")
        w("# Анализ для жюри\n")
        w("## Простое против сложного\n"); w(md_table(ladder)); w()
        w("## Где похожесть точек работает (ошибка в разах, CV по точкам)\n")
        w(md_table(sim[sim["уровень"] == "группа"].drop(columns="уровень"))); w()
        s2 = sim[sim["уровень"] == "товар"].sort_values("выигрыш от похожести, %")
        w("Товары, где похожесть помогает меньше всего:\n"); w(md_table(s2.head(6).drop(columns="уровень"))); w()
        w("Товары, где похожесть помогает больше всего:\n"); w(md_table(s2.tail(6).drop(columns="уровень"))); w()
        w("## Перекос выбора\n"); w(md_table(bias_g)); w()
        w("Чем меньше похожих точек уже взяли товар, тем сильнее «стоящие» завышают прогноз:\n"); w(md_table(bias_pen)); w()
        w("## Проверка правила «сюда не продавать» на истории (срез 31.08, смотрим сентябрь–ноябрь)\n"); w(md_table(dns)); w()
        w("## Устойчивость категорий без последнего месяца\n"); w(md_table(pd.DataFrame([stab]))); w()
        w("## Три самых больших промаха\n")
        w(md_table(miss[["outlet_id", "type", "district", "is_key_account", "is_new", "kzt_month", "n_skus", "name", "прогноз",
                         "units_per_month", "ошибка_в_разах"]])); w()
        w("## Портрет категорий: энергетик 0,45 л (S19)\n")
        w(md_table(port[port["sku_id"] == "S19"].drop(columns=["sku_id", "name"])))
    print((REPORTS / "analysis.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
