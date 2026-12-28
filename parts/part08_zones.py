"""Part 8a: group pickup zones by when they are busy, and check the groups are real.

python parts/part08_zones.py      # about 75 seconds; writes results/part08.json ("zones")
"""

import warnings

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from scipy.stats import kruskal, spearmanr
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import NMF, PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    homogeneity_completeness_v_measure,
    mean_absolute_error,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from taxi.data import RAW, SEED, TRAIN, VALID, save_result, splits
from taxi.features import ZonePairHistory

warnings.filterwarnings("ignore", category=FutureWarning)
MIN_TRIPS = 1000
HOURS = [f"h{h:02d}" for h in range(24)]
NAMES = ["nightlife", "evening city", "daytime city", "mixed outer", "morning commute"]


def zone_table(months: list[str]) -> pd.DataFrame:
    """One row per pickup zone: 24 hourly shares plus a few descriptors, from every raw trip."""
    con = duckdb.connect()
    con.sql("SET threads = 2")
    parts = " UNION ALL ".join(
        f"""SELECT PULocationID AS zone, tpep_pickup_datetime AS t, trip_distance AS miles,
                   date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS minutes
            FROM read_parquet('{RAW}/yellow_tripdata_{m}.parquet')
            WHERE strftime(tpep_pickup_datetime, '%Y-%m') = '{m}'
              AND trip_distance > 0 AND trip_distance < 100 AND fare_amount > 0 AND total_amount > 0"""
        for m in months
    )
    shares = ", ".join(f"avg((hour(t) = {h})::int) AS h{h:02d}" for h in range(24))
    return (
        con.sql(f"""SELECT zone, count(*) AS trips, {shares},
                           avg((isodow(t) >= 6)::int) AS weekend_share,
                           median(minutes) AS median_min, median(miles) AS median_miles
                    FROM ({parts}) WHERE minutes BETWEEN 1 AND 180 AND zone NOT IN (264, 265)
                    GROUP BY zone ORDER BY zone""")
        .df()
        .set_index("zone")
    )


def gap_statistic(X, ks, refs=20):
    """Tibshirani et al.: compare log inertia with uniform data in the same (PCA-aligned) box."""
    Z = PCA().fit_transform(X)
    rng = np.random.default_rng(SEED)
    lo, hi = Z.min(0), Z.max(0)
    out = {}
    boxes = [rng.uniform(lo, hi, Z.shape) for _ in range(refs)]
    for k in ks:
        own = np.log(KMeans(k, n_init=10, random_state=SEED).fit(Z).inertia_)
        ref = np.array([np.log(KMeans(k, n_init=5, random_state=SEED).fit(b).inertia_) for b in boxes])
        out[k] = (ref.mean() - own, ref.std() * np.sqrt(1 + 1 / refs))
    return out


def stability(X, k, runs=100):
    """Refit on bootstrapped zones, label every zone, compare with the full fit."""
    rng = np.random.default_rng(SEED)
    full = KMeans(k, n_init=20, random_state=SEED).fit_predict(X)
    ari, jac = [], np.zeros((runs, k))
    for r in range(runs):
        idx = rng.integers(0, len(X), len(X))
        lab = KMeans(k, n_init=10, random_state=r).fit(X[idx]).predict(X)
        ari.append(adjusted_rand_score(full, lab))
        for c in range(k):
            a = full == c
            jac[r, c] = max((a & (lab == j)).sum() / (a | (lab == j)).sum() for j in range(k))
    return float(np.mean(ari)), jac.mean(0), full


def purity(truth, lab):
    return pd.crosstab(lab, truth).max(axis=1).sum() / len(lab)


def scores(X, lab):
    m = lab >= 0
    k = len(set(lab[m]))
    ok = k > 1
    return {
        "k": k,
        "noise": int((~m).sum()),
        "largest": int(pd.Series(lab[m]).value_counts().max()) if m.any() else 0,
        "silhouette": silhouette_score(X[m], lab[m]) if ok else None,
        "davies_bouldin": davies_bouldin_score(X[m], lab[m]) if ok else None,
        "calinski_harabasz": calinski_harabasz_score(X[m], lab[m]) if ok else None,
    }


def gower(d: pd.DataFrame) -> np.ndarray:
    """Mean per-column distance: |a - b| / range for numbers, 0 or 1 for categories."""
    total = np.zeros((len(d), len(d)))
    for c in d:
        v = d[c].to_numpy()
        if pd.api.types.is_numeric_dtype(d[c]):
            total += np.abs(v[:, None] - v[None, :]) / (v.max() - v.min())
        else:
            total += v[:, None] != v[None, :]
    return total / d.shape[1]


def main():
    r = {}
    look = pd.read_csv(RAW / "taxi_zone_lookup.csv").set_index("LocationID")
    every = zone_table(TRAIN)
    zones = every[every.trips >= MIN_TRIPS].copy()
    zones[["name", "borough", "service"]] = look.loc[
        zones.index, ["Zone", "Borough", "service_zone"]
    ].to_numpy()
    r["table"] = {
        "trips": int(every.trips.sum()),
        "zones_seen": len(every),
        "zones_kept": len(zones),
        "share_of_trips_kept": zones.trips.sum() / every.trips.sum(),
        "median_trips_all_zones": float(every.trips.median()),
        "max_trips": int(zones.trips.max()),
    }
    X = np.sqrt(zones[HOURS].to_numpy())

    # --- choosing k
    ks = range(2, 11)
    gap = gap_statistic(X, range(1, 11))
    r["choose_k"] = {}
    for k in range(1, 11):
        km = KMeans(k, n_init=20, random_state=SEED).fit(X)
        row = {"inertia": km.inertia_, "gap": gap[k][0], "gap_se": gap[k][1]}
        if k in ks:
            st, jac, _ = stability(X, k)
            row |= scores(X, km.labels_) | {"stability_ari": st, "jaccard": jac.round(3).tolist()}
        r["choose_k"][k] = row
    r["gap_choice"] = next((k for k in range(1, 10) if gap[k][0] >= gap[k + 1][0] - gap[k + 1][1]), None)
    one = [KMeans(5, n_init=1, init="random", random_state=s).fit(X).inertia_ for s in range(200)]
    pp = [KMeans(5, n_init=1, random_state=s).fit(X).inertia_ for s in range(200)]
    best = min(one + pp)
    r["restarts"] = {
        "random_within_1pct": float(np.mean(np.array(one) < best * 1.01)),
        "kpp_within_1pct": float(np.mean(np.array(pp) < best * 1.01)),
        "random_worst_over_best": max(one) / best,
        "kpp_worst_over_best": max(pp) / best,
    }

    # --- the chosen clustering, groups ordered from latest to earliest: share of trips 6 to 11 am
    km = KMeans(5, n_init=20, random_state=SEED).fit(X)
    morning = zones[HOURS[6:12]].sum(axis=1).groupby(km.labels_).mean().sort_values()
    order = {old: new for new, old in enumerate(morning.index)}
    zones["cluster"] = [order[c] for c in km.labels_]
    lab = zones.cluster.to_numpy()
    _, jac, full = stability(X, 5)
    r["jaccard_by_name"] = {NAMES[order[c]]: float(jac[c]) for c in range(5)}
    assert (full == km.labels_).all()
    zones["sil"] = silhouette_samples(X, lab)
    zones["night"] = zones[HOURS[22:] + HOURS[:5]].sum(axis=1)
    zones["morning"] = zones[HOURS[6:12]].sum(axis=1)
    r["profiles"] = {}
    for c, g in zones.groupby("cluster"):
        r["profiles"][NAMES[c]] = {
            "zones": len(g),
            "trip_share": g.trips.sum() / zones.trips.sum(),
            "night_share": g.night.mean(),
            "morning_share": g.morning.mean(),
            "weekend_share": g.weekend_share.median(),
            "median_min": g.median_min.median(),
            "median_miles": g.median_miles.median(),
            "median_trips": g.trips.median(),
            "peak_hour": int(g[HOURS].mean().to_numpy().argmax()),
            "silhouette": g.sil.mean(),
            "negative_sil": int((g.sil < 0).sum()),
            "hours": g[HOURS].mean().round(4).tolist(),
            "boroughs": g.borough.value_counts().to_dict(),
            "busiest": g.sort_values("trips", ascending=False).name.head(5).tolist(),
            "most_central": g.sort_values("sil", ascending=False).name.head(5).tolist(),
        }
    r["held_out_descriptors"] = {}
    for c in ["weekend_share", "median_min", "median_miles", "trips"]:
        h = kruskal(*[g[c] for _, g in zones.groupby("cluster")]).statistic
        r["held_out_descriptors"][c] = (h - 4) / (len(zones) - 5)  # epsilon-squared-style effect size
    r["borders"] = zones.sort_values("sil")[["name", "cluster", "sil"]].head(6).to_dict("records")
    hv = homogeneity_completeness_v_measure(zones.borough, lab)
    r["vs_borough"] = {
        "ari": adjusted_rand_score(zones.borough, lab),
        "nmi": normalized_mutual_info_score(zones.borough, lab),
        "homogeneity": hv[0],
        "completeness": hv[1],
        "v_measure": hv[2],
        "purity": purity(zones.borough.to_numpy(), lab),
        "purity_if_one_cluster": zones.borough.value_counts(normalize=True).iloc[0],
        "ari_random_labels": float(
            np.mean(
                [
                    adjusted_rand_score(zones.borough, np.random.default_rng(s).permutation(lab))
                    for s in range(200)
                ]
            )
        ),
    }

    # --- does the preparation matter?
    desc = zones[["weekend_share", "median_min", "median_miles", "trips"]].to_numpy()
    alt = {
        "raw shares": zones[HOURS].to_numpy(),
        "standardised shares": StandardScaler().fit_transform(zones[HOURS]),
        "sqrt shares, PCA to 3": PCA(3).fit_transform(X),
        "raw counts": zones[HOURS].to_numpy() * zones.trips.to_numpy()[:, None],
        "descriptors, unscaled": desc,
        "descriptors, scaled, log trips": StandardScaler().fit_transform(
            np.c_[desc[:, 0], np.log(desc[:, 1:])]
        ),
    }
    r["preparation"] = {}
    for n, A in alt.items():
        l2 = KMeans(5, n_init=20, random_state=SEED).fit_predict(A)
        r["preparation"][n] = {
            "ari_vs_chosen": adjusted_rand_score(lab, l2),
            "sizes": sorted(np.bincount(l2).tolist(), reverse=True),
        }
    l2 = KMeans(5, n_init=20, random_state=SEED).fit_predict(desc)
    r["preparation"]["descriptors, unscaled"]["ari_vs_trips_only"] = adjusted_rand_score(
        l2, KMeans(5, n_init=20, random_state=SEED).fit_predict(desc[:, 3:])
    )
    G = gower(zones[["weekend_share", "median_min", "median_miles", "borough"]])
    lg = AgglomerativeClustering(5, metric="precomputed", linkage="average").fit_predict(G)
    r["gower"] = {
        "ari_vs_chosen": adjusted_rand_score(lab, lg),
        "ari_vs_borough": adjusted_rand_score(zones.borough, lg),
        "sizes": sorted(np.bincount(lg).tolist(), reverse=True),
    }

    # --- PCA
    p = PCA().fit(X)
    P = p.transform(X)
    sign = np.sign([P[lab == 0, 0].mean(), 1])
    r["pca"] = {
        "explained": p.explained_variance_ratio_[:6].tolist(),
        "pc1_loadings": (p.components_[0] * sign[0]).round(3).tolist(),
        "pc2_loadings": p.components_[1].round(3).tolist(),
        "recon_mse": {
            k: float(np.mean((X - PCA(k).fit(X).inverse_transform(PCA(k).fit_transform(X))) ** 2))
            for k in (1, 2, 3, 5)
        },
    }
    r["map"] = [
        [round(float(a * sign[0]), 4), round(float(b), 4), int(c), n]
        for a, b, c, n in zip(P[:, 0], P[:, 1], lab, zones.name)
    ]

    # --- other algorithms, same rows, same columns
    P4 = P[:, :4]
    bic = {}
    for cov in ("full", "diag", "tied", "spherical"):
        for k in range(1, 9):
            bic[f"{cov}-{k}"] = (
                GaussianMixture(k, covariance_type=cov, n_init=10, random_state=SEED).fit(P4).bic(P4)
            )
    r["gmm_bic"] = bic
    r["gmm_best"] = min(bic, key=bic.get)
    cov, k = r["gmm_best"].split("-")
    gm = GaussianMixture(int(k), covariance_type=cov, n_init=10, random_state=SEED).fit(P4)
    r["gmm_unsure"] = int((gm.predict_proba(P4).max(1) < 0.9).sum())
    r["gmm_parameters_24d_full_5"] = int(5 * 24 + 5 * 24 * 25 / 2 + 4)
    kn = np.sort(np.linalg.norm(X[:, None] - X[None], axis=2), axis=1)[:, 5]
    eps = float(np.quantile(kn, 0.5))
    r["dbscan_eps"] = eps
    fits = {
        "k-means, 5": lab,
        f"GMM, {k} ({cov}), chosen by BIC": gm.predict(P4),
        "GMM, 5 (diag)": GaussianMixture(5, covariance_type="diag", n_init=10, random_state=SEED).fit_predict(
            P4
        ),
        "Ward, 5": AgglomerativeClustering(5).fit_predict(X),
        "average linkage, 5": AgglomerativeClustering(5, linkage="average").fit_predict(X),
        "single linkage, 5": AgglomerativeClustering(5, linkage="single").fit_predict(X),
        "spectral, 5": SpectralClustering(
            5, affinity="nearest_neighbors", n_neighbors=10, random_state=SEED
        ).fit_predict(X),
        "DBSCAN": DBSCAN(eps=eps, min_samples=5).fit_predict(X),
        "HDBSCAN, min size 5": HDBSCAN(min_cluster_size=5, copy=True).fit_predict(X),
        "HDBSCAN, min size 10": HDBSCAN(min_cluster_size=10, copy=True).fit_predict(X),
    }
    r["algorithms"] = {
        n: scores(X, l) | {"ari_vs_kmeans": adjusted_rand_score(lab, l)} for n, l in fits.items()
    }
    for n, l in fits.items():
        night = lab == 0
        r["algorithms"][n]["nightlife_jaccard"] = (
            max((night & (l == j)).sum() / (night | (l == j)).sum() for j in set(l) if j >= 0)
            if (l >= 0).any()
            else 0
        )
    r["dbscan_sweep"] = {
        round(q, 2): scores(X, DBSCAN(eps=float(np.quantile(kn, q)), min_samples=5).fit_predict(X))
        for q in (0.3, 0.5, 0.7, 0.8, 0.9)
    }
    r["density_vs_kmeans"] = {
        n: {NAMES[c]: dict(pd.Series(fits[n][lab == c]).value_counts().items()) for c in range(5)}
        for n in ("DBSCAN", "HDBSCAN, min size 5")
    }
    r["density_vs_kmeans"] = {
        n: {g: {int(a): int(b) for a, b in v.items()} for g, v in d.items()}
        for n, d in r["density_vs_kmeans"].items()
    }
    for m in ("ward", "average", "single"):
        r[f"cophenetic_{m}"] = float(cophenet(linkage(X, m), pdist(X))[0])

    # --- NMF on the shares
    S = zones[HOURS].to_numpy()
    nm = NMF(4, init="nndsvda", max_iter=3000, random_state=SEED).fit(S)
    comp = nm.components_ / nm.components_.sum(1, keepdims=True)
    r["nmf"] = {
        "components": comp.round(3).tolist(),
        "peak_hours": comp.argmax(1).tolist(),
        "rel_error": nm.reconstruction_err_ / np.linalg.norm(S),
    }

    # --- t-SNE and UMAP: what survives the squeeze
    import umap

    true_d = pdist(X)
    r["maps"] = {
        "pca": {
            "trust": trustworthiness(X, P[:, :2], n_neighbors=10),
            "dist_rank_corr": spearmanr(true_d, pdist(P[:, :2]))[0],
            "silhouette": silhouette_score(P[:, :2], lab),
        }
    }
    embeds = {
        f"tsne perplexity {p_}": TSNE(perplexity=p_, random_state=SEED, init="pca").fit_transform(X)
        for p_ in (5, 30)
    }
    embeds |= {
        f"umap neighbours {n}": umap.UMAP(n_neighbors=n, random_state=SEED, n_jobs=1).fit_transform(X)
        for n in (5, 30)
    }
    for n, E in embeds.items():
        r["maps"][n] = {
            "trust": trustworthiness(X, E, n_neighbors=10),
            "dist_rank_corr": spearmanr(true_d, pdist(E))[0],
            "silhouette": silhouette_score(E, lab),
        }
    r["maps"]["original"] = {"silhouette": silhouette_score(X, lab)}
    # one Gaussian blob, no groups in it at all
    blob = np.random.default_rng(SEED).normal(size=(len(X), 24))
    r["blob"] = {}
    for n, E in {
        "original": blob,
        "tsne perplexity 5": TSNE(perplexity=5, random_state=SEED, init="pca").fit_transform(blob),
        "umap neighbours 5": umap.UMAP(n_neighbors=5, random_state=SEED, n_jobs=1).fit_transform(blob),
    }.items():
        r["blob"][n] = max(
            silhouette_score(E, KMeans(q, n_init=10, random_state=SEED).fit_predict(E)) for q in range(2, 11)
        )

    # --- a later month: same zones, new trips, old centroids
    ap = zone_table(VALID).reindex(zones.index)
    big = ap.trips >= MIN_TRIPS / 3
    new = np.array([order[c] for c in km.predict(np.sqrt(ap.loc[big, HOURS].to_numpy()))])
    dist_old = km.transform(X).min(1)
    dist_new = km.transform(np.sqrt(ap.loc[big, HOURS].to_numpy())).min(1)
    moved = zones[big][new != lab[big]]
    r["april"] = {
        "zones": int(big.sum()),
        "same_group": float((new == lab[big]).mean()),
        "same_group_by_name": {NAMES[c]: float((new[lab[big] == c] == c).mean()) for c in range(5)},
        "refit_ari": adjusted_rand_score(
            lab[big],
            KMeans(5, n_init=20, random_state=SEED).fit_predict(np.sqrt(ap.loc[big, HOURS].to_numpy())),
        ),
        "mean_distance_q1": float(dist_old[big].mean()),
        "mean_distance_april": float(dist_new.mean()),
        "over_q1_p95": float((dist_new > np.quantile(dist_old, 0.95)).mean()),
        "moved": moved.name.tolist(),
        "moved_sil": float(moved.sil.mean()),
        "stayed_sil": float(zones[big][new == lab[big]].sil.mean()),
    }

    # --- the clusters as features for the duration model
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline as mp

    tr, va, _ = splits()
    hist = ZonePairHistory().fit(tr)
    tr, va = hist.transform(tr), hist.transform(va)
    base = [
        "hour",
        "dow",
        "is_weekend",
        "is_night",
        "pair_median_min",
        "pair_median_miles",
        "pu_median_min",
        "do_median_min",
    ]
    for d in (tr, va):
        for side in ("PU", "DO"):
            c = d[f"{side}LocationID"].map(zones.cluster).fillna(-1).astype(int)
            for j in range(5):
                d[f"{side}_c{j}"] = (c == j).astype(int)
    extra = [f"{s}_c{j}" for s in ("PU", "DO") for j in range(5)]
    r["as_features"] = {}
    for n, mk in {
        "ridge": lambda: mp(StandardScaler(), Ridge()),
        "lightgbm": lambda: lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=2, verbose=-1),
    }.items():
        for what, cols in {"without": base, "with": base + extra}.items():
            m = mk().fit(tr[cols], tr.duration_min)
            r["as_features"][f"{n} {what}"] = mean_absolute_error(va.duration_min, m.predict(va[cols]))

    from sklearn.base import clone

    from taxi.features import CAT, NUM
    from taxi.model import make_pipeline

    tr, va = splits()[:2]
    for d in (tr, va):
        d["pu_group"] = d.PULocationID.map(zones.cluster).fillna(-1)
        d["do_group"] = d.DOLocationID.map(zones.cluster).fillna(-1)
    full_model = make_pipeline()
    more = clone(full_model)
    (n1, t1, _), (n2, t2, _) = more.named_steps["columns"].transformers
    more.named_steps["columns"].transformers = [(n1, t1, NUM + ["pu_group", "do_group"]), (n2, t2, CAT)]
    for what, m in {"shared pipeline without": full_model, "shared pipeline with": more}.items():
        r["as_features"][what] = mean_absolute_error(va.duration_min, m.fit(tr, tr.duration_min).predict(va))

    # --- is a group really about demand, or about how the trip was recorded?
    files = [f"{RAW}/yellow_tripdata_{m}.parquet" for m in TRAIN]
    miss = (
        duckdb.sql(f"""SELECT PULocationID AS zone, count(*) AS n, sum((payment_type = 0)::int) AS flex
                          FROM read_parquet({files}) GROUP BY 1""")
        .df()
        .set_index("zone")
        .reindex(zones.index)
    )
    by = miss.groupby(zones.cluster)[["n", "flex"]].sum()
    r["payment_type_0_share"] = {NAMES[c]: float(by.flex[c] / by.n[c]) for c in by.index}

    # --- association: lift of one drop-off zone given a pickup group
    t = tr.assign(g=tr.PULocationID.map(zones.cluster).map(dict(enumerate(NAMES))))
    pair = t.groupby(["PULocationID", "DOLocationID"]).size().rename("n").reset_index()
    n = len(t)
    a, b = t.PULocationID.value_counts(), t.DOLocationID.value_counts()
    pair["support"] = pair.n / n
    pair["confidence"] = pair.n / pair.PULocationID.map(a)
    pair["lift"] = pair.confidence / (pair.DOLocationID.map(b) / n)
    nm_ = look.Zone
    top = (
        pair[(pair.support >= 0.001) & (pair.PULocationID != pair.DOLocationID)]
        .sort_values("lift", ascending=False)
        .head(5)
    )
    r["lift"] = [
        {
            "from": nm_[x.PULocationID],
            "to": nm_[x.DOLocationID],
            "support": x.support,
            "confidence": x.confidence,
            "lift": x.lift,
            "n": int(x.n),
        }
        for x in top.itertuples()
    ]
    save_result(8, {"zones": r})
    zones.reset_index()[["zone", "name", "borough", "cluster"]].to_csv(
        RAW.parents[1] / "artifacts/part08_zone_groups.csv", index=False
    )
    return r


if __name__ == "__main__":
    import json

    r = main()
    r.pop("map")
    print(json.dumps(r, indent=1, default=float))
