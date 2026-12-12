"""План на месяц для каждого ТП. Владелец: участник 2.

current      — товар стоит и продаётся: штуки = средняя ставка с первой отгрузки.
new          — до 15 на ТП: своя точка, отгрузок за год не было, пара не из val_pairs.
               Ставим, только если прогноз за 2 месяца продаёт хотя бы одну min_pack
               (иначе по правилам S3 постановка уходит в минус на стоимость партии).
do_not_sell  — (а) стоит, но не двигается: последний заказ дольше 2,5 обычных интервалов (и > 10 недель)
               или одна отгрузка без повтора; (б) не ставить: партия пролежит больше 3 месяцев.
"""
import numpy as np
import pandas as pd

from .config import DISCOUNT, MAX_NEW_PER_OUTLET, MAX_NEW_PER_REP
from .features import all_pairs

COLS = ["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]
DNS_NEW_PER_REP = 10       # сколько строк «не ставить» показываем ТП


def stale_mask(ps):
    gap = ps["med_gap_days"].fillna(30)
    stale = ps["days_since_last"] > np.maximum(70, 2.5 * gap)
    one_shot = (ps["n_ship"] == 1) & (ps["days_since_last"] > 60)
    return stale | one_shot


def candidates(ctx, model):
    """Все пары, куда по правилам можно поставить товар, с прогнозом и экономикой постановки."""
    ap = all_pairs(ctx)
    keep = [(a, b) not in ctx.shipped and (a, b) not in ctx.val_set for a, b in zip(ap["outlet_id"], ap["sku_id"])]
    c = model.predict(ap[keep].reset_index(drop=True))
    return add_economics(ctx, c)


def add_economics(ctx, c):
    c = (c.merge(ctx.outlets[["outlet_id", "rep_id", "type", "district", "locality"]], on="outlet_id")
          .merge(ctx.skus[["sku_id", "name", "price_kzt", "weight_kg", "min_pack"]], on="sku_id"))
    c["kzt_2m"] = 2 * c["pred"] * c["price_kzt"] * DISCOUNT
    c["pack_kzt"] = c["min_pack"] * c["price_kzt"]
    # порог по медианному прогнозу: на val даёт 13,4 млн ₸ против 10,7 млн по pred_low (25-я перцентиль)
    # и 11,9 млн у правила стартового ноутбука. pred_low пригодится для более тонкого правила риска.
    c["safe"] = 2 * c["pred"] >= c["min_pack"]
    c["months_per_pack"] = c["min_pack"] / c["pred"].clip(lower=0.01)
    return c


def pick_new(c):
    """Правило отбора: только «безопасные» пары, по убыванию выручки, ≤3 на точку, ≤15 на ТП."""
    s = c[c["safe"]].sort_values(["kzt_2m", "outlet_id", "sku_id"], ascending=[False, True, True])
    s = s.groupby("outlet_id").head(MAX_NEW_PER_OUTLET)
    return s.groupby("rep_id").head(MAX_NEW_PER_REP)


def new_reasons(model, new):
    """Одна фраза для ТП: на чём основан прогноз новинки."""
    weeks = [max(1, round(m * 4.35)) for m in new["months_per_pack"]]
    if not hasattr(model, "pf"):
        return [f"похожие точки ({t.lower()}) берут ~{p:.0f} шт./мес.; партия {mp} шт. уйдёт за ~{w} нед."
                for t, p, mp, w in zip(new["type"], new["pred"], new["min_pack"], weeks)]
    f = model.pf.build(new[["outlet_id", "sku_id"]].reset_index(drop=True))
    peers = np.expm1(f["cat_med"].to_numpy())
    nbrs = np.expm1(f["nb_med"].to_numpy())
    strength = np.expm1(f["outlet_index"].fillna(0).to_numpy()) * 100
    out = []
    for t, peer, nb, s, p, mp, w in zip(new["type"], peers, nbrs, strength, new["pred"], new["min_pack"], weeks):
        who = "сети" if t == "сеть" else f"точки типа «{t.lower()}»"
        facts = [f"{who} с этим товаром берут ~{peer:.0f}"]
        if not np.isnan(nb):
            facts.append(f"точки с похожим ассортиментом — ~{nb:.0f}")
        if abs(s) >= 10:
            facts.append(f"эта точка по другим товарам берёт на {abs(s):.0f}% {'больше' if s > 0 else 'меньше'} своего типа")
        out.append(f"прогноз ~{p:.0f} шт./мес.: {'; '.join(facts)}. Партия {mp} шт. уйдёт примерно за {w} нед.")
    return out


def build_plan(ctx, model):
    sk = ctx.skus.set_index("sku_id")
    o = ctx.outlets.set_index("outlet_id")
    ps = ctx.pairs.copy()
    ps["rep_id"] = ps["outlet_id"].map(o["rep_id"])
    dead = stale_mask(ps)

    cur = ps[~dead & (ps["rate"] > 0)].copy()
    cur["action"] = "current"
    cur["units"] = cur["rate"]
    cur["reason"] = [f"берёт ~{r:.0f} шт./мес., заказ примерно раз в {max(1, round(g / 7))} нед."
                     for r, g in zip(cur["rate"], cur["med_gap_days"].fillna(30))]

    dns_old = ps[dead].copy()
    dns_old["action"] = "do_not_sell"
    dns_old["units"] = 0.0
    dns_old["reason"] = [
        f"одна отгрузка {d:%d.%m.%Y}, повторного заказа нет — товар лежит" if n == 1 else
        f"последний заказ {round(s / 7)} нед. назад при обычном ритме {max(1, round(g / 7))} нед. — товар не двигается"
        for d, n, s, g in zip(dns_old["last"], dns_old["n_ship"], dns_old["days_since_last"], dns_old["med_gap_days"].fillna(30))]

    c = candidates(ctx, model)
    new = pick_new(c).copy()
    new["action"] = "new"
    new["units"] = new["pred"]
    new["reason"] = new_reasons(model, new)

    bad = c[c["months_per_pack"] > 3].sort_values(["pack_kzt", "months_per_pack"], ascending=False)
    dns_new = bad.groupby("rep_id").head(DNS_NEW_PER_REP).copy()
    dns_new["action"] = "do_not_sell"
    dns_new["units"] = 0.0
    dns_new["reason"] = [f"не ставить: похожие точки берут ~{p:.1f} шт./мес., партия {mp} шт. пролежит ~{m:.0f} мес."
                         for p, mp, m in zip(dns_new["pred"], dns_new["min_pack"], dns_new["months_per_pack"])]

    plan = pd.concat([x[["rep_id", "outlet_id", "sku_id", "action", "units", "reason"]]
                      for x in (cur, new, dns_old, dns_new)], ignore_index=True)
    plan["units"] = plan["units"].round(1)
    plan["amount_kzt"] = (plan["units"] * plan["sku_id"].map(sk["price_kzt"]) * DISCOUNT).round()
    plan["kg"] = (plan["units"] * plan["sku_id"].map(sk["weight_kg"])).round(2)
    plan = plan[COLS].sort_values(["rep_id", "action", "amount_kzt"], ascending=[True, True, False])
    return plan.reset_index(drop=True)


def supervisor_summary(ctx, plan):
    p = plan.merge(ctx.reps[["rep_id", "supervisor_id"]], on="rep_id")
    piv = p.pivot_table(index="supervisor_id", columns="action", values="amount_kzt", aggfunc="sum", fill_value=0)
    cnt = p.pivot_table(index="supervisor_id", columns="action", values="sku_id", aggfunc="size", fill_value=0)
    out = piv.add_suffix("_kzt").join(cnt.add_suffix("_rows"))
    out["reps"] = p.groupby("supervisor_id")["rep_id"].nunique()
    return out.reset_index()
