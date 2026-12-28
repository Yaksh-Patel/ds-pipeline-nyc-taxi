"""Part 7: what the popular fixes for class imbalance do to ranking and to probabilities.

Every version is LightGBM with the same settings, fitted on Jan-Mar 2024. The threshold and the
repair are fitted on 1-15 April and judged on 16-30 April.
"""

import warnings

import lightgbm as lgb
import numpy as np
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from part07_bakeoff import lgbm
from part07_common import ece, labelled, tree_columns
from scipy.special import expit
from sklearn import metrics as M
from sklearn.linear_model import LogisticRegression

from taxi.data import SEED, save_result

warnings.filterwarnings("ignore", message="X does not have valid feature names")
tr, va, _ = labelled()
early = (va["pickup_at"].dt.day <= 15).to_numpy()
cols = tree_columns().fit(tr)
X, y, V, yv = cols.transform(tr), tr["late"].to_numpy(), cols.transform(va), va["late"].to_numpy()


GAMMA = 2.0  # how hard to play down the easy rows


def focal(y_true, z):
    """Focal loss for LightGBM: gradient by hand, curvature by finite difference."""

    def grad(z):
        p = expit(z)
        s, pt = np.where(y_true == 1, 1.0, -1.0), np.where(y_true == 1, p, 1 - p)
        pt = np.clip(pt, 1e-9, 1 - 1e-9)
        return s * (GAMMA * pt * (1 - pt) ** GAMMA * np.log(pt) - (1 - pt) ** (GAMMA + 1))

    return grad(z), np.maximum((grad(z + 1e-3) - grad(z - 1e-3)) / 2e-3, 1e-6)


def fit_predict(name):
    if name == "nothing":
        return lgbm().fit(X, y).predict_proba(V)[:, 1]
    if name == "class weights":
        return lgbm(class_weight="balanced").fit(X, y).predict_proba(V)[:, 1]
    if name == "undersample to 50:50":
        return lgbm().fit(*RandomUnderSampler(random_state=SEED).fit_resample(X, y)).predict_proba(V)[:, 1]
    if name == "oversample to 50:50":
        return lgbm().fit(*RandomOverSampler(random_state=SEED).fit_resample(X, y)).predict_proba(V)[:, 1]
    if name == "SMOTE to 50:50":
        # SMOTENC: the version for mixed numbers and categories. It cannot take missing values.
        A, B = np.nan_to_num(X, nan=1.0), np.nan_to_num(V, nan=1.0)
        cats = [2, 3, 9, 10, 11, 12, 13, 14]  # weekend, night, route_known, then the category codes
        return lgbm().fit(*SMOTENC(cats, random_state=SEED).fit_resample(A, y)).predict_proba(B)[:, 1]
    m = lgb.LGBMClassifier(
        objective=focal,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=2,
        random_state=SEED,
        verbose=-1,
    ).fit(X, y)
    return expit(m.predict(V, raw_score=True))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


R = {}
a, b = yv[early], yv[~early]
grid = np.arange(0.02, 0.98, 0.01)
for name in (
    "nothing",
    "class weights",
    "undersample to 50:50",
    "oversample to 50:50",
    "SMOTE to 50:50",
    "focal loss",
):
    p = fit_predict(name)
    pa, pb = p[early], p[~early]
    cut = grid[int(np.argmax([M.f1_score(a, pa >= c) for c in grid]))]
    fixed = LogisticRegression(alpha=1e-6).fit(logit(pa), a).predict_proba(logit(pb))[:, 1]
    R[name] = {
        "roc_auc": M.roc_auc_score(b, pb), "pr_auc": M.average_precision_score(b, pb),
        "log_loss": M.log_loss(b, pb), "mean_p": pb.mean(), "ece": ece(b, pb),
        "recall_at_0.5": M.recall_score(b, pb >= 0.5), "precision_at_0.5": M.precision_score(b, pb >= 0.5),
        "f1_at_0.5": M.f1_score(b, pb >= 0.5), "tuned_cut": cut, "f1_at_tuned": M.f1_score(b, pb >= cut),
        "log_loss_recalibrated": M.log_loss(b, fixed), "ece_recalibrated": ece(b, fixed),
    }  # fmt: skip
    if name.startswith("under"):
        r = y.mean() / (1 - y.mean())  # share of negatives kept
        q = r * pb / (r * pb - pb + 1)
        R[name] |= {"mean_p_formula": q.mean(), "log_loss_formula": M.log_loss(b, q)}
    print(name, {k: round(float(v), 4) for k, v in R[name].items()}, flush=True)
R["rate"] = b.mean()
save_result(7, {"imbalance_late_april": R})
