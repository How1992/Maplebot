"""校验 vendor 源码基线：完整性 + 可导入性。

与原包 check_install.py 的差异（按 T1.1 裁定）：
- 只校验实际 vendored 的 src/ 与 wz_python_tool/wzpy/；
- 豁免 wz_python_tool/LICENSE（源包本身缺失该文件，不补造）；
- 不导入 web lab（player_localization_lab 不随主工程分发）。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "vendor" / "player_localization"
PREFIXES = ("src/", "wz_python_tool/wzpy/")
EXEMPT = {"wz_python_tool/LICENSE"}


def verify_integrity(manifest_path: Path) -> tuple[int, list[str]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    problems: list[str] = []
    checked = 0
    for item in manifest["files"]:
        rel = item["path"]
        if rel in EXEMPT or not rel.startswith(PREFIXES):
            continue
        checked += 1
        path = BASE / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            problems.append(f"modified: {rel}")
    for path in BASE.rglob("*.py"):
        rel = path.relative_to(BASE).as_posix()
        if not rel.startswith(PREFIXES):
            problems.append(f"unexpected: {rel}")
    return checked, problems


def verify_imports() -> tuple[int, list[str], list[str]]:
    sys.path.insert(0, str(BASE))
    sys.path.insert(0, str(BASE / "wz_python_tool"))
    names: list[str] = []
    for path in sorted((BASE / "src").rglob("*.py")):
        parts = list(path.relative_to(BASE).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    for path in sorted((BASE / "wz_python_tool" / "wzpy").glob("*.py")):
        names.append("wzpy" if path.stem == "__init__" else f"wzpy.{path.stem}")
    problems: list[str] = []
    missing_deps: list[str] = []
    for name in names:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing_deps.append(f"{name}: {exc}")
        except Exception as exc:
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
        else:
            if not Path(module.__file__).resolve().is_relative_to(BASE):
                problems.append(f"{name}: import escaped vendor")
    return len(names), problems, missing_deps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE / "MANIFEST.json")
    parser.add_argument("--skip-import", action="store_true")
    args = parser.parse_args()
    if not args.manifest.is_file():
        print(f"MANIFEST not found: {args.manifest}")
        return 1
    checked, problems = verify_integrity(args.manifest)
    print(f"integrity: {checked} files checked (LICENSE exempt), {len(problems)} problems")
    for problem in problems:
        print("  -", problem)
    if problems:
        return 1
    if args.skip_import:
        print("imports: skipped")
        return 0
    total, import_problems, missing_deps = verify_imports()
    print(f"imports: {total} modules, {len(import_problems)} failures, {len(missing_deps)} missing deps")
    for problem in import_problems:
        print("  !", problem)
    for problem in missing_deps[:20]:
        print("  ?", problem)
    if import_problems:
        return 1
    if missing_deps:
        return 2
    print("vendor verification: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
