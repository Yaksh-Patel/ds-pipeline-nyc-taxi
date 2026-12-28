"""Part 10: rehearse the container without Docker, and load the model under older scikit-learn.

Builds throwaway virtual environments in a temporary folder (needs the network, about a minute).
python -m parts.part10_clean_env
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
import zipfile
from pathlib import Path

from taxi.data import ROOT, save_result

PORT = 8766
TRIP = {"pickup_zone": 162, "dropoff_zone": 170, "pickup_at": "2024-05-21T17:37:32", "passenger_count": 2}
OLD = """
import sys, warnings, joblib, pandas as pd
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    m = joblib.load(sys.argv[1])
d = pd.read_parquet(sys.argv[2])
import json, numpy as np, sklearn
print(json.dumps({"running": sklearn.__version__,
  "warnings": [str(x.message).split(". ")[0] for x in w if "InconsistentVersion" in x.category.__name__],
  "max_gap_min": float(np.abs(m.predict(d) - d["expected"]).max())}))
"""


def new_env(folder: Path, *args: str) -> Path:
    venv.create(folder, with_pip=True)
    py = folder / "bin/python"
    subprocess.run([py, "-m", "pip", "install", "-q", "--disable-pip-version-check", *args], check=True)
    return py


def megabytes(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def wheel(tmp: Path) -> dict:
    """Build our own package from a copy, so no build files land in the project."""
    shutil.copytree(ROOT / "src", tmp / "pkg/src", ignore=shutil.ignore_patterns("*.egg-info", "__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", tmp / "pkg")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "-q",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            tmp,
            tmp / "pkg",
        ],
        check=True,
    )
    f = next(tmp.glob("taxi-*.whl"))
    return {"path": f, "name": f.name, "bytes": f.stat().st_size, "files": zipfile.ZipFile(f).namelist()}


def rehearse(tmp: Path, whl: Path) -> dict:
    """The Dockerfile's steps by hand: empty environment, pinned installs, our wheel, two folders, run."""
    py = new_env(tmp / "venv", "--require-hashes", "-r", str(ROOT / "service/requirements.txt"))
    subprocess.run(
        [py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", whl], check=True
    )
    app = tmp / "app"
    shutil.copytree(ROOT / "service", app / "service", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "artifacts/part10/bundle", app / "bundle")
    env = {"PATH": f"{py.parent}:/usr/bin:/bin", "MODEL_DIR": str(app / "bundle")}
    p = subprocess.Popen(
        [py, "-m", "uvicorn", "service.app:app", "--port", str(PORT), "--no-access-log"], cwd=app, env=env
    )
    url = f"http://127.0.0.1:{PORT}"
    try:
        for _ in range(200):
            try:
                ready = json.load(urllib.request.urlopen(f"{url}/ready"))
                break
            except OSError:
                time.sleep(0.1)
        body = json.dumps(TRIP).encode()
        q = urllib.request.Request(f"{url}/predict", body, {"Content-Type": "application/json"})
        for _ in range(200):
            answer = json.load(urllib.request.urlopen(q))
        rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(p.pid)])) / 1024
    finally:
        p.terminate()
        p.wait()
    n = (ROOT / "service/requirements.txt").read_text().count("==")
    return {
        "packages": n,
        "venv_mb": megabytes(tmp / "venv"),
        "full_project_venv_mb": megabytes(ROOT / ".venv"),
        "ready": ready,
        "answer": answer,
        "memory_mb": rss,
    }


def older(tmp: Path, version: str) -> dict:
    """Same pickle, same other packages, older scikit-learn."""
    pins = ["lightgbm==4.7.0", "pandas==3.1.2", "numpy==2.5.5", "joblib==1.6.0"]
    py = new_env(tmp / f"sk{version}", f"scikit-learn=={version}", *pins)
    script = tmp / "old.py"
    script.write_text(OLD)
    cmd = [py, script, ROOT / "artifacts/duration_model.joblib", tmp / "rows.parquet"]
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT / "src")}
    out = {}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    out["without_pyarrow"] = r.stderr.strip().splitlines()[-1]
    subprocess.run(
        [py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "pyarrow==26.0.1"], check=True
    )
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    return out | (json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr.strip().splitlines()[-1]})


if __name__ == "__main__":
    import joblib

    from taxi.data import TEST, load

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        d = load(TEST).head(20_000)
        d.assign(expected=joblib.load(ROOT / "artifacts/duration_model.joblib").predict(d)).to_parquet(
            tmp / "rows.parquet"
        )
        w = wheel(tmp)
        r = {"rehearsal": rehearse(tmp, w.pop("path")), "wheel": w}
        r["older_sklearn"] = {v: older(tmp, v) for v in ("1.9.0", "1.7.2")}
    save_result(10, {"clean_env": r})
    print(json.dumps(r, indent=2))
