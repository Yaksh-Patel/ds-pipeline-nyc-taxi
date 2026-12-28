"""Part 2: does this environment match a lockfile?

python parts/part02_lockcheck.py requirements.txt                 # the committed lock
python parts/part02_lockcheck.py /tmp/fresh.txt fresh_resolve     # any other lock, saved under that name
"""

import re
import sys
from importlib.metadata import distributions
from pathlib import Path

from packaging.markers import Marker

from taxi.data import save_result


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


if __name__ == "__main__":
    key = sys.argv[2] if len(sys.argv) > 2 else "lock"
    # name==version, then an optional "; marker" such as sys_platform == 'linux'
    pins = re.findall(
        r"^([\w.-]+)==([^\s;\\]+)[ ]*(?:;[ ]*([^\\\n]+))?", Path(sys.argv[1]).read_text(), flags=re.MULTILINE
    )
    locked = {norm(k): v for k, v, marker in pins if not marker.strip() or Marker(marker.strip()).evaluate()}
    here = {norm(d.metadata["Name"]): d.version for d in distributions()}
    differ = {k: {"locked": v, "installed": here[k]} for k, v in locked.items() if here.get(k, v) != v}
    direct = [x for x in Path("requirements.in").read_text().splitlines() if x.strip()]
    result = {
        "asked_for": len(direct),
        "locked_packages": len(pins),
        "for_this_platform": len(locked),
        "other_platforms_only": sorted(norm(k) for k, _, m in pins if norm(k) not in locked),
        "not_installed": sorted(k for k in locked if k not in here),
        "versions_that_differ": differ,
    }
    save_result(2, {key: result})
    print(key, result)
