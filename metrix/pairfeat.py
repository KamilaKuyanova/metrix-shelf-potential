"""Признаки пары точка × товар для модели. Владелец: участник 1.

Идея: прогноз = «сколько товар продаёт у похожих точек, где он стоит» × «насколько эта точка сильнее
своих похожих» с поправкой на перекос выбора — насколько часто похожие точки уже взяли товар.

Все признаки считаются только по истории отгрузок до 29.11.2026. Для пары, где товар уже стоит,
её собственная ставка в признаки не попадает (exclude_self), чтобы не подсматривать ответ.
"""
import warnings

import numpy as np
import pandas as pd

from .config import SEED

# пустые срезы в nanmedian (у точки нет стоящих товаров группы) — ожидаемо, это NaN-признак
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")

CAT_SKUS = ["S34", "S35", "S38", "S39", "S40"]   # корм, лакомство, наполнитель для кошек
DOG_SKUS = ["S36", "S37"]

K_NEIGHBORS = 30
ALS_RANK = 6
ALS_REG = 3.0
ALS_ITERS = 15


class PairFeatures:
    def __init__(self, ctx):
        self.ctx = ctx
        o = ctx.outlets.reset_index(drop=True)
        self.oid = {v: i for i, v in enumerate(o["outlet_id"])}
        self.sid = {v: j for j, v in enumerate(ctx.skus["sku_id"])}
        n_o, n_s = len(o), len(ctx.skus)
        self.cat0 = o["cat0"].to_numpy()
        self.sku_group = ctx.skus["group"].to_numpy()

        st = ctx.pairs
        R = np.full((n_o, n_s), np.nan)           # log1p(ставка) у стоящих пар
        A = np.zeros((n_o, n_s))                  # была ли хоть одна отгрузка
        oi = st["outlet_id"].map(self.oid).to_numpy()
        si = st["sku_id"].map(self.sid).to_numpy()
        A[oi, si] = 1
        m = st["stocked"].to_numpy()
        R[oi[m], si[m]] = np.log1p(st["rate"].to_numpy()[m])
        self.R, self.A = R, A

        # медиана ставки товара у точек той же категории (тип или сеть)
        self.cat_levels = np.unique(self.cat0)
        self.cat_med = np.full((len(self.cat_levels), n_s), np.nan)
        self.cat_pen = np.zeros((len(self.cat_levels), n_s))
        for k, c in enumerate(self.cat_levels):
            rows = self.cat0 == c
            with np.errstate(all="ignore"):
                self.cat_med[k] = np.nanmedian(R[rows], axis=0)
            self.cat_pen[k] = A[rows].mean(axis=0)
        self.cat_idx = np.searchsorted(self.cat_levels, self.cat0)
        with np.errstate(all="ignore"):
            self.sku_med = np.nanmedian(R, axis=0)
        self.sku_med = np.where(np.isnan(self.sku_med), 0, self.sku_med)
        self.cat_med = np.where(np.isnan(self.cat_med), self.sku_med[None, :], self.cat_med)

        # остаток: насколько пара продаёт больше/меньше медианы своей категории
        self.resid = R - self.cat_med[self.cat_idx]

        # профиль точки по SKU (доли в тенге) -> соседи
        prof = ctx.ship[ctx.ship["doc_type"] == "отгрузка"].pivot_table(
            index="outlet_id", columns="sku_id", values="amount_kzt", aggfunc="sum", fill_value=0)
        prof = prof.reindex(index=o["outlet_id"], columns=ctx.skus["sku_id"]).fillna(0).to_numpy()
        share = prof / np.maximum(prof.sum(axis=1, keepdims=True), 1)
        nrm = share / np.maximum(np.linalg.norm(share, axis=1, keepdims=True), 1e-9)
        sim = nrm @ nrm.T
        np.fill_diagonal(sim, -1)
        same_ka = (o["is_key_account"].to_numpy()[:, None] == o["is_key_account"].to_numpy()[None, :])
        sim = np.where(same_ka, sim, -1)          # сети сравниваем только с сетями
        self.nbrs = np.argsort(-sim, axis=1)[:, :K_NEIGHBORS]

        self.als_pred = self._als(self.resid)
        self.district = o["district"].to_numpy()

        prof_df = ctx.profile.set_index("outlet_id").reindex(o["outlet_id"])
        self.outlet_tab = pd.DataFrame({
            "outlet_id": o["outlet_id"],
            "cat0": o["cat0"], "locality": o["locality"], "district": o["district"],
            "area_m2": o["area_m2"], "checkouts": o["checkouts"],
            "is_key_account": o["is_key_account"], "is_new": o["is_new"].astype(int),
            "months_hist": prof_df["months_hist"].to_numpy(),
            "log_kzt_month": np.log1p(prof_df["kzt_month"].fillna(0).to_numpy()),
            "n_skus": prof_df["n_skus"].fillna(0).to_numpy(),
            **{c: prof_df[c].fillna(0).to_numpy() for c in prof_df.columns if c.startswith("share_")},
        })
        sp = {s: "cat" for s in CAT_SKUS} | {s: "dog" for s in DOG_SKUS}
        self.species = np.array([sp.get(s, "") for s in ctx.skus["sku_id"]])

        hist_end = ctx.hist_end
        opened = o["opened_at"]
        self.days_open = np.where(opened.notna(), (hist_end - opened).dt.days, 999).astype(float)
        sh = ctx.ship[ctx.ship["doc_type"] == "отгрузка"]
        recent = sh[sh["date"] > hist_end - pd.Timedelta(days=60)].groupby("outlet_id")["amount_kzt"].sum() / 2
        avg = prof_df["kzt_month"]
        self.recent_vs_avg = np.log1p(recent.reindex(o["outlet_id"]).fillna(0).to_numpy()) - np.log1p(avg.fillna(0).to_numpy())
        first = sh.groupby("outlet_id")["date"].transform("min")
        fm = sh[sh["date"] < first + pd.Timedelta(days=30)].groupby("outlet_id")["amount_kzt"].sum()
        self.first_month_kzt = np.log1p(fm.reindex(o["outlet_id"]).fillna(0).to_numpy())

        sk = ctx.skus
        self.sku_tab = pd.DataFrame({"sku_id": sk["sku_id"], "group": sk["group"],
                                     "log_price": np.log(sk["price_kzt"]), "min_pack": sk["min_pack"]})

    @staticmethod
    def _als(M):
        """Низкоранговое разложение остатков: точки и товары как пользователи и фильмы."""
        rng = np.random.default_rng(SEED)
        obs = ~np.isnan(M)
        X = np.where(obs, M, 0)
        n_o, n_s = M.shape
        U = rng.normal(0, 0.1, (n_o, ALS_RANK))
        V = rng.normal(0, 0.1, (n_s, ALS_RANK))
        I = ALS_REG * np.eye(ALS_RANK)
        for _ in range(ALS_ITERS):
            for i in range(n_o):
                w = obs[i]
                Vw = V[w]
                U[i] = np.linalg.solve(Vw.T @ Vw + I, Vw.T @ X[i, w])
            for j in range(n_s):
                w = obs[:, j]
                Uw = U[w]
                V[j] = np.linalg.solve(Uw.T @ Uw + I, Uw.T @ X[w, j])
        return U @ V.T

    def _district(self, oi, si):
        d_res = np.full(len(oi), np.nan)
        d_pen = np.full(len(oi), np.nan)
        for d in np.unique(self.district):
            rows = np.flatnonzero(self.district == d)
            pos = {r: k for k, r in enumerate(rows)}
            m = np.flatnonzero(self.district[oi] == d)
            if not len(m):
                continue
            own = np.array([pos[x] for x in oi[m]])
            cols = self.resid[rows][:, si[m]].T                    # (пары района, точки района)
            acc = self.A[rows][:, si[m]].T.copy()
            cols[np.arange(len(m)), own] = np.nan
            acc[np.arange(len(m)), own] = np.nan
            with np.errstate(all="ignore"):
                d_res[m] = np.nanmedian(cols, axis=1)
                d_pen[m] = np.nanmean(acc, axis=1)
        return d_res, d_pen

    def build(self, pairs):
        oi = pairs["outlet_id"].map(self.oid).to_numpy()
        si = pairs["sku_id"].map(self.sid).to_numpy()
        ci = self.cat_idx[oi]
        g = self.sku_group[si]

        A = self.A
        same_group = (self.sku_group[None, :] == g[:, None])          # (n_pairs, n_s)
        r_rows = self.resid[oi]                                      # копия строк точек
        r_rows[np.arange(len(oi)), si] = np.nan                      # собственная пара не участвует
        with np.errstate(all="ignore"):
            outlet_index = np.nanmedian(r_rows, axis=1)
            grp_vals = np.where(same_group, r_rows, np.nan)
            group_index = np.nanmedian(grp_vals, axis=1)
            n_stocked_grp = np.sum(~np.isnan(grp_vals), axis=1)

        nb = self.nbrs[oi]                                           # (n_pairs, K)
        nb_R = self.R[nb, si[:, None]]
        nb_A = A[nb, si[:, None]]
        with np.errstate(all="ignore"):
            nb_med = np.nanmedian(nb_R, axis=1)
            nb_resid = np.nanmedian(self.resid[nb, si[:, None]], axis=1)

        f = pd.DataFrame({
            "outlet_id": pairs["outlet_id"].to_numpy(), "sku_id": pairs["sku_id"].to_numpy(),
            "sku_med": self.sku_med[si],
            "cat_med": self.cat_med[ci, si],
            "cat_pen": self.cat_pen[ci, si],
            "outlet_index": outlet_index,
            "group_index": group_index,
            "n_stocked_grp": n_stocked_grp,
            "nb_med": nb_med, "nb_resid": nb_resid, "nb_pen": nb_A.mean(axis=1),
            "als": self.als_pred[oi, si],
        })
        f["base"] = f["cat_med"] + f["outlet_index"].fillna(0)        # простая «похожие × сила точки»

        # корма: «кошачий» и «собачий» профиль точки (своя пара исключена)
        sp = self.species[si]                                        # 'cat' / 'dog' / ''
        R_rows = self.R[oi].copy()
        R_rows[np.arange(len(oi)), si] = np.nan
        A_rows = self.A[oi].copy()
        A_rows[np.arange(len(oi)), si] = 0
        same_sp = (self.species[None, :] == sp[:, None]) & (sp[:, None] != "")
        other_sp = (self.species[None, :] != sp[:, None]) & (self.species[None, :] != "") & (sp[:, None] != "")
        with np.errstate(all="ignore"):
            f["species_n"] = np.where(sp != "", (A_rows * same_sp).sum(axis=1), np.nan)
            f["species_max"] = np.nanmax(np.where(same_sp, R_rows, np.nan), axis=1)
            f["other_species_n"] = np.where(sp != "", (A_rows * other_sp).sum(axis=1), np.nan)
            f["other_species_max"] = np.nanmax(np.where(other_sp, R_rows, np.nan), axis=1)
        f["is_cat_sku"] = (sp == "cat").astype(int)

        # район: насколько этот же товар продаётся сильнее/слабее нормы у соседей по району (сама точка исключена)
        f["dist_resid"], f["dist_pen"] = self._district(oi, si)

        # свежесть точки: дни с открытия и оборот последних 60 дней против среднего
        f["days_open"] = self.days_open[oi]
        f["recent_vs_avg"] = self.recent_vs_avg[oi]
        f["first_month_kzt"] = self.first_month_kzt[oi]
        f = f.merge(self.outlet_tab, on="outlet_id", how="left").merge(self.sku_tab, on="sku_id", how="left")
        for c in ["cat0", "locality", "district", "group", "sku_id"]:
            f[c] = f[c].astype("category")
        return f


FEATURES = ["sku_med", "cat_med", "cat_pen", "outlet_index", "group_index", "n_stocked_grp",
            "dist_resid", "dist_pen",
            "nb_med", "nb_resid", "nb_pen", "als", "base",
            "cat0", "locality", "area_m2", "checkouts", "is_key_account", "is_new", "months_hist",
            "log_kzt_month", "n_skus", "group", "log_price", "min_pack",
            "share_Импульс", "share_Корма для животных", "share_Напитки и энергетики", "share_Снеки",
            "share_Шоколад плиточный"]

PET_FEATURES = ["species_n", "species_max", "other_species_n", "other_species_max", "is_cat_sku"]
FRESH_FEATURES = ["days_open", "recent_vs_avg", "first_month_kzt"]
