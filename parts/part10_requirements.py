"""Part 10: cut the serving list out of the project's lockfile: same pins, same hashes, fewer packages.

Reads service/requirements.in (what serving imports) and requirements.txt (everything, locked).
python -m parts.part10_requirements
"""

import re
from importlib.metadata import requires

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from taxi.data import ROOT, save_result

LINUX = {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix", "extra": ""}


def locked() -> dict[str, str]:
    """name -> its whole block in requirements.txt, hashes included."""
    text = (ROOT / "requirements.txt").read_text()
    blocks = re.findall(r"^[A-Za-z0-9].*==.*(?:\n[ \t]+--hash.*)*", text, flags=re.MULTILINE)
    return {canonicalize_name(re.split(r"[=\[ ;]", b, maxsplit=1)[0]): b for b in blocks}


def needed(start: list[str]) -> set[str]:
    """Follow declared dependencies, as they apply on Linux."""
    todo, seen = list(start), set()
    while todo:
        name = canonicalize_name(todo.pop())
        if name in seen:
            continue
        seen.add(name)
        for line in requires(name) or []:
            r = Requirement(line)
            if r.marker is None or r.marker.evaluate(LINUX):
                todo.append(r.name)
    return seen


if __name__ == "__main__":
    wanted = [x.strip() for x in (ROOT / "service/requirements.in").read_text().splitlines()]
    lock = locked()
    names = sorted(needed([w for w in wanted if w and not w.startswith("#")]))
    head = "# Cut from ../requirements.txt by parts/part10_requirements.py. Do not edit by hand.\n"
    (ROOT / "service/requirements.txt").write_text(head + "\n".join(lock[n] for n in names) + "\n")
    save_result(10, {"requirements": {"project": len(lock), "service": len(names), "names": names}})
    print(len(lock), "locked;", len(names), "for serving:", names)
