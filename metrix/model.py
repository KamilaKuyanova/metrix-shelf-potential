"""Прогноз потенциала пары точка × товар. Владелец: участник 1.

КОНТРАКТ (на него опираются categories.py, plan.py, evaluate.py — не меняйте его):
    model = SomeModel(ctx)
    model.fit(train)        # train: DataFrame[outlet_id, sku_id, units_per_month]
    model.predict(pairs)    # -> DataFrame[outlet_id, sku_id, pred, pred_low] в том же порядке, что pairs
        pred     — ожидаемые штуки в месяц на 2–3-й месяц после постановки (медиана)
        pred_low — осторожная оценка (≈ 25-я перцентиль), по ней plan.py решает, ставить ли

Сейчас здесь простое правило (заглушка, чтобы всё работало сквозь):
    медиана ставки товара у стоящих точек той же категории (тип точки или сеть)
    × поправка на перекос выбора отдельно для каждой группы товаров (учится на train).
Новую модель добавляйте новым классом и переключайте в MODELS / run.py --model.
"""
import numpy as np
import pandas as pd


class TypeMedianShrink:
    name = "type_median_x_group_shrink"

    def __init__(self, ctx):
        self.ctx = ctx
        o = ctx.outlets[["outlet_id", "cat0"]]
        st = ctx.pairs[ctx.pairs["stocked"]].merge(o, on="outlet_id")
        self.rate = st.groupby(["sku_id", "cat0"])["rate"].median().rename("rate_cat").reset_index()
        self.sku_rate = st.groupby("sku_id")["rate"].median().rename("rate_sku").reset_index()
        self.shift = {}          # группа товара -> сдвиг в log1p
        self.low_shift = np.log(0.6)

    def _raw(self, pairs):
        f = (pairs[["outlet_id", "sku_id"]]
             .merge(self.ctx.outlets[["outlet_id", "cat0"]], on="outlet_id", how="left")
             .merge(self.rate, on=["sku_id", "cat0"], how="left")
             .merge(self.sku_rate, on="sku_id", how="left")
             .merge(self.ctx.skus[["sku_id", "group"]], on="sku_id", how="left"))
        f["raw"] = f["rate_cat"].fillna(f["rate_sku"]).fillna(0)
        return f

    def fit(self, train):
        f = self._raw(train)
        resid = np.log1p(train["units_per_month"].to_numpy()) - np.log1p(f["raw"].to_numpy())
        f["resid"] = resid
        self.shift = f.groupby("group")["resid"].median().to_dict()
        after = resid - f["group"].map(self.shift).to_numpy()
        self.low_shift = float(np.quantile(after, 0.25))
        return self

    def predict(self, pairs):
        f = self._raw(pairs)
        lp = np.log1p(f["raw"]) + f["group"].map(self.shift).fillna(0)
        out = pairs[["outlet_id", "sku_id"]].copy()
        out["pred"] = np.expm1(lp).clip(lower=0).to_numpy()
        out["pred_low"] = np.expm1(lp + self.low_shift).clip(lower=0).to_numpy()
        return out


class PairGBM:
    """Градиентный бустинг (LightGBM) на признаках пары, цель — log1p(штук в месяц), потеря L1.
    L1 на логарифме = прогноз медианы, ровно то, что минимизирует метрику S1.

    Сети (KA) прогнозируем правилом «сети с этим товаром × сила точки» (признак base):
    в val всего 18 пар сетей, деревья не видят их масштаб и сжимают прогноз к ~100 шт.
    Правило считается только по истории; на 4 разбиениях сети ×2,17 -> ×1,65, лучше для 9 сетей из 12.

    Районный спрос на товар (dist_resid, dist_pen) добавлен 12.12: S1 на 4 разбиениях ×1,668 -> ×1,648."""
    name = "pair_gbm"
    chain_rule = True
    extra_features = ()
    params = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=25,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=500, verbose=-1, deterministic=True, force_col_wise=True, num_threads=4)

    def __init__(self, ctx):
        from .pairfeat import FEATURES, PairFeatures
        self.ctx = ctx
        self.pf = PairFeatures(ctx)
        self.features = FEATURES + list(self.extra_features)
        self.models = []

    def fit(self, train):
        import lightgbm as lgb
        from .config import SEED
        X = self.pf.build(train)[self.features]
        y = np.log1p(train["units_per_month"].to_numpy())
        self.models = [lgb.LGBMRegressor(**self.params, random_state=SEED + k).fit(X, y) for k in range(3)]
        lo = lgb.LGBMRegressor(**{**self.params, "objective": "quantile", "alpha": 0.25}, random_state=SEED)
        self.low_model = lo.fit(X, y)
        return self

    def predict(self, pairs):
        F = self.pf.build(pairs)
        X = F[self.features]
        lp = np.mean([m.predict(X) for m in self.models], axis=0)
        lo = self.low_model.predict(X)
        if self.chain_rule:
            rule = F["base"].to_numpy(dtype=float)
            ka = (F["is_key_account"] == 1).to_numpy() & ~np.isnan(rule)
            lo = np.where(ka, rule + (lo - lp), lo)      # осторожная оценка — тот же отступ, что у модели
            lp = np.where(ka, rule, lp)
        out = pairs[["outlet_id", "sku_id"]].copy()
        out["pred"] = np.expm1(lp).clip(min=0)
        out["pred_low"] = np.minimum(np.expm1(lo).clip(min=0), out["pred"])
        return out


class PairGBMPlain(PairGBM):
    """Без правила для сетей — как было до 12.12 (для сравнения)."""
    name = "pair_gbm_plain"
    chain_rule = False


class PairGBMPet(PairGBM):
    """+ «кошачий» и «собачий» профиль точки. Опыт 12.12: корма ×1,960 -> ×1,956, в пределах шума."""
    name = "pair_gbm_pet"
    from .pairfeat import PET_FEATURES as extra_features


class PairGBMFresh(PairGBM):
    """+ дни с открытия, оборот последних 60 дней, оборот первого месяца. Опыт 12.12: новые точки не улучшились."""
    name = "pair_gbm_fresh"
    from .pairfeat import FRESH_FEATURES as extra_features


MODELS = {m.name: m for m in (TypeMedianShrink, PairGBM, PairGBMPlain, PairGBMPet, PairGBMFresh)}
DEFAULT_MODEL = PairGBM.name
