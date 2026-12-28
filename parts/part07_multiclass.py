"""Part 7: a three-or-more-class example. Which duration band will this trip fall in?"""

import numpy as np
import pandas as pd
from part07_bakeoff import lgbm
from part07_common import labelled, tree_columns
from sklearn import metrics as M
from sklearn.pipeline import make_pipeline

from taxi.data import save_result

tr, va, _ = labelled()
NAMES = ["under 10", "10 to 20", "20 to 40", "40 or more"]


def band(minutes):
    return pd.cut(minutes, [0, 10, 20, 40, np.inf], right=False, labels=False).to_numpy()


y, yv = band(tr["duration_min"]), band(va["duration_min"])
m = make_pipeline(tree_columns(), lgbm()).fit(tr, y)
P = m.predict_proba(va)
pred = P.argmax(1)
R = {
    "share_april": np.bincount(yv, minlength=4) / len(yv),
    "confusion": M.confusion_matrix(yv, pred),
    "per_class": {},
    "baseline_route_band_accuracy": M.accuracy_score(yv, band(va["pair_median_min"])),
    "baseline_route_band_macro_f1": M.f1_score(yv, band(va["pair_median_min"]), average="macro"),
    "accuracy": M.accuracy_score(yv, pred),
    "balanced_accuracy": M.balanced_accuracy_score(yv, pred),
    "mcc": M.matthews_corrcoef(yv, pred),
    "kappa": M.cohen_kappa_score(yv, pred),
    "kappa_quadratic": M.cohen_kappa_score(yv, pred, weights="quadratic"),
    "log_loss": M.log_loss(yv, P),
    "top2_accuracy": M.top_k_accuracy_score(yv, P, k=2),
    "auc_ovr_macro": M.roc_auc_score(yv, P, multi_class="ovr", average="macro"),
    "auc_ovo_macro": M.roc_auc_score(yv, P, multi_class="ovo", average="macro"),
}
pr, rc, f1, n = M.precision_recall_fscore_support(yv, pred, average=None)
for i, name in enumerate(NAMES):
    R["per_class"][name] = {"precision": pr[i], "recall": rc[i], "f1": f1[i], "n": int(n[i])}
for avg in ("macro", "micro", "weighted"):
    a, b, c, _ = M.precision_recall_fscore_support(yv, pred, average=avg)
    R[avg] = {"precision": a, "recall": b, "f1": c}
R = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in R.items()}
save_result(7, {"multiclass_april": R})
for k, v in R.items():
    print(k, v)
