"""Весь ответ одной командой:  python run.py
Флаги:  --data <папка с csv>   --model <имя из metrix.model.MODELS>   --bins 3..6   --no-eval   --tag <метка опыта>
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

from metrix import config
from metrix.categories import make_categories, portraits
from metrix.evaluate import run_eval
from metrix.features import all_pairs, build_context
from metrix.model import DEFAULT_MODEL, MODELS
from metrix.plan import build_plan, supervisor_summary


def check_submission(ctx, cats, fc, plan):
    assert len(fc) == len(ctx.test) and fc["units_per_month"].notna().all() and (fc["units_per_month"] >= 0).all()
    assert (fc[["outlet_id", "sku_id"]].to_numpy() == ctx.test[["outlet_id", "sku_id"]].to_numpy()).all()
    assert len(cats) == len(ctx.outlets) * len(ctx.skus)
    per_sku = cats[cats["category"] != "KA: сеть"].groupby("sku_id")["category"].nunique()
    assert per_sku.between(1, 6).all(), "не больше 6 категорий на товар (+ KA)"
    assert plan["action"].isin(["current", "new", "do_not_sell"]).all()
    new = plan[plan["action"] == "new"]
    assert new.groupby("rep_id").size().max() <= config.MAX_NEW_PER_REP
    rep_of = ctx.outlets.set_index("outlet_id")["rep_id"]
    assert (new["outlet_id"].map(rep_of) == new["rep_id"]).all(), "new только в точки своего ТП"
    pairs = list(zip(new["outlet_id"], new["sku_id"]))
    assert not any(p in ctx.shipped for p in pairs), "new только туда, где товар не отгружался"
    assert not any(p in ctx.val_set for p in pairs), "new не из val_pairs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.DATA)
    ap.add_argument("--out", type=Path, default=config.OUT)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    ap.add_argument("--bins", type=int, default=6, choices=[3, 4, 5, 6])
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--splits", type=int, default=4, choices=[1, 2, 3, 4],
                    help="на скольких разбиениях по фолдам проверять устойчивость S1")
    args = ap.parse_args()
    np.random.seed(config.SEED)
    t0 = time.time()

    ctx = build_context(args.data)
    model_cls = MODELS[args.model]
    model = model_cls(ctx).fit(ctx.val)            # финальная модель учится на всех val_pairs

    fc = ctx.test[["outlet_id", "sku_id"]].copy()
    fc["units_per_month"] = model.predict(ctx.test)["pred"].round(2).to_numpy()

    potential = model.predict(all_pairs(ctx))
    cats = make_categories(ctx, model, n_bins=args.bins, potential=potential)
    plan = build_plan(ctx, model)
    check_submission(ctx, cats, fc, plan)

    args.out.mkdir(parents=True, exist_ok=True)
    cats[["outlet_id", "sku_id", "category"]].to_csv(args.out / "categories.csv", index=False)
    fc.to_csv(args.out / "forecast.csv", index=False)
    plan.to_csv(args.out / "plan.csv", index=False)
    shutil.copy(config.ROOT / "method.md", args.out / "method.md")

    config.REPORTS.mkdir(exist_ok=True)
    portraits(ctx, cats).to_csv(config.REPORTS / "category_portraits.csv", index=False)
    supervisor_summary(ctx, plan).to_csv(config.REPORTS / "supervisor_summary.csv", index=False)

    summary = plan.groupby("action").agg(строк=("units", "size"), штук=("units", "sum"), тенге=("amount_kzt", "sum"))
    print(f"ответ записан в {args.out}:\n{summary.round(0).to_string()}")

    if not args.no_eval:
        run_eval(ctx, model_cls, n_bins=args.bins, tag=args.tag, n_splits=args.splits)
    print(f"готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
