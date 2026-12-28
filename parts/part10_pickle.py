"""Part 10: what a pickled model is, and four ways it breaks. Each one happens for real here.

python -m parts.part10_pickle
"""

import collections
import os
import pickle
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np

from taxi.data import ROOT, TEST, load, save_result
from taxi.features import ZonePairHistory
from taxi.model import ARTIFACTS

MODEL = ARTIFACTS / "duration_model.joblib"
SITE = sysconfig.get_paths()["purelib"]


def last_line(code: str, path: str = SITE) -> str:
    """Run code in a fresh interpreter that has the installed packages but not our `taxi` project."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": path}
    r = subprocess.run(
        [sys.executable, "-S", "-c", code], capture_output=True, text=True, env=env, cwd="/", check=False
    )
    return (r.stdout + r.stderr).strip().splitlines()[-1]


# 1. What is in the file? Record every class and function the pickle asks Python to import.
class Spy(pickle.Unpickler):
    seen: ClassVar[list] = []

    def find_class(self, module, name):
        self.seen.append(f"{module}.{name}")
        return super().find_class(module, name)


def imports_needed(model) -> list[str]:
    Spy.seen = []
    with tempfile.TemporaryFile() as f:
        pickle.dump(model, f, protocol=5)
        f.seek(0)
        Spy(f).load()
    return sorted(set(Spy.seen))


# 2. The class lives in another file
def missing_module() -> dict:
    code = f"import joblib; joblib.load({str(MODEL)!r}); print('loaded')"
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "notebook_model.joblib"
        in_notebook = (
            "import joblib\nfrom sklearn.preprocessing import FunctionTransformer\n"
            "def add_rush_hour(X):\n    return X.assign(rush=X['hour'].between(16, 18))\n"
            f"joblib.dump(FunctionTransformer(add_rush_hour), {str(f)!r})\nprint('saved')"
        )
        saved = last_line(in_notebook)
        elsewhere = last_line(f"import joblib; joblib.load({str(f)!r})")
    return {
        "without_our_package": last_line(code),
        "with_our_package": last_line(code, f"{SITE}{os.pathsep}{ROOT / 'src'}"),
        "function_from_a_notebook": [saved, elsewhere],
    }


# 3. Same file, edited code: loads without a word, answers differently
ORIGINAL = ZonePairHistory.transform


def tidied(self, X):
    """Someone "simplifies" the fallback for rare routes: overall median, not the pickup zone's."""
    o = ORIGINAL(self, X)
    rare = X.join(self.pair_, on=["PULocationID", "DOLocationID"])["pair_median_min"].isna()
    o.loc[rare, "pair_median_min"] = self.min_
    o.loc[rare, "pair_median_miles"] = self.miles_
    return o


def edited_code(model, d) -> dict:
    before = model.predict(d)
    ZonePairHistory.transform = tidied
    try:
        same_file = joblib.load(MODEL)
        after = same_file.predict(d)
        rare = d.join(same_file[0].pair_, on=["PULocationID", "DOLocationID"])["pair_median_min"].isna()
    finally:
        ZonePairHistory.transform = ORIGINAL
    y, moved = d["duration_min"].to_numpy(), np.abs(before - after)
    r = rare.to_numpy()
    return {
        "rows": len(d),
        "rows_on_rare_routes": int(r.sum()),
        "rows_changed_over_1_min": int((moved > 1).sum()),
        "biggest_change_min": moved.max(),
        "mae_all_before_after": [np.abs(y - before).mean(), np.abs(y - after).mean()],
        "mae_rare_before_after": [np.abs(y - before)[r].mean(), np.abs(y - after)[r].mean()],
    }


# 4. Loading runs code. Harmless here: it prints a line.
class NotAModel:
    def __reduce__(self):
        return (print, ("this line was printed by loading a file",))


# The standard library's own defence: refuse every import that is not on a list
class AllowList(pickle.Unpickler):
    allowed: ClassVar[set] = {("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return super().find_class(module, name)


def runs_code() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "model.pkl"
        f.write_bytes(pickle.dumps(NotAModel()))
        out = last_line(f"import pickle; pickle.load(open({str(f)!r}, 'rb'))")
        try:
            with f.open("rb") as h:
                AllowList(h).load()
        except pickle.UnpicklingError as e:
            refused = str(e)
        return {"bytes": f.stat().st_size, "printed": out, "allow_list_says": refused}


def sizes(model) -> dict:
    out = {"joblib": MODEL.stat().st_size, "trees": model[-1].booster_.num_trees()}
    with tempfile.TemporaryDirectory() as tmp:
        for level in (3, 9):
            joblib.dump(model, f"{tmp}/m", compress=level)
            out[f"joblib_compress_{level}"] = os.path.getsize(f"{tmp}/m")
        model[-1].booster_.save_model(f"{tmp}/m.txt")
        out["booster_text"] = os.path.getsize(f"{tmp}/m.txt")
    return out


if __name__ == "__main__":
    m, may = joblib.load(MODEL), load(TEST)
    names = imports_needed(m)
    r = {
        "imports": names,
        "imports_by_package": dict(collections.Counter(n.split(".")[0] for n in names)),
        "routes_stored": len(m[0].pair_),
        "missing_module": missing_module(),
        "edited_code": edited_code(m, may),
        "runs_code": runs_code(),
        "sizes": sizes(m),
    }
    save_result(10, {"pickle": r})
    import json

    print(json.dumps(r, indent=2, default=float))
