"""Part 8c: three made-up shapes, three clustering algorithms. python parts/part08_shapes.py"""

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from taxi.data import save_result


def shapes():
    rng = np.random.default_rng(3)
    a, ya = make_blobs([50, 50, 50], centers=[(0, 0), (6, 1), (2.5, 5.5)], cluster_std=0.9, random_state=3)
    turn = np.array([[0.85, 0.5], [-0.5, 0.85]])
    flat = rng.normal(size=(150, 2)) * [2.2, 0.36]
    b, yb = (flat + np.repeat([[0, 0], [0, 2.5]], 75, axis=0)) @ turn, np.repeat([0, 1], 75)
    c, yc = make_moons(150, noise=0.06, random_state=3)
    for name, X, y in (("round", a, ya), ("stretched", b, yb), ("curved", c, yc)):
        yield name, (X - X.mean(0)) / X.std(), y


if __name__ == "__main__":
    r = {}
    for name, X, y in shapes():
        k = len(set(y))
        labels = {
            "k-means": KMeans(k, n_init=20, random_state=0).fit_predict(X),
            "GMM": GaussianMixture(k, n_init=20, random_state=0).fit_predict(X),
            "HDBSCAN": HDBSCAN(min_cluster_size=10, copy=True).fit_predict(X),
        }
        r[name] = {
            "points": X.round(2).tolist(),
            "labels": {n: v.tolist() for n, v in labels.items()},
            "ari": {n: adjusted_rand_score(y, v) for n, v in labels.items()},
            "noise": int((labels["HDBSCAN"] < 0).sum()),
        }
        print(name, r[name]["ari"], r[name]["noise"], X.min(0).round(2), X.max(0).round(2))
    save_result(8, {"shapes": r})
