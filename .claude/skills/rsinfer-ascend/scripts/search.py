"""Read approved Markdown summaries locally. Never write an index or follow links."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import re
import stat
import sys
from pathlib import Path

NAME = re.compile(r"ASC-[A-Z0-9][A-Z0-9_-]{0,59}\.md")
SCOPE = ("芯片", "模型", "量化", "阶段")
STATES = {"有效", "无效", "有条件", "待验证"}
MAX_BYTES = 64 * 1024


def ordinary(info: os.stat_result) -> bool:
    return not (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def fields(value: str) -> set[str]:
    return {x.strip().casefold() for x in re.split("[,，、]", value) if x.strip()}


def parse(path: Path) -> tuple[dict[str, str], str] | str:
    """Parse only the seven fixed fields and a bounded, designated summary."""
    info = path.lstat()
    if not ordinary(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        return "unsafe_file"
    if info.st_size > MAX_BYTES:
        return "too_large"
    with path.open("rb") as stream:
        current = os.fstat(stream.fileno())
        if not os.path.samestat(info, current):
            return "unsafe_file"
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        return "too_large"
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    header, marker, section = text.partition("\n## 经验摘要\n")
    if not marker:
        return "invalid"
    summary = re.split(r"(?m)^#{1,2}[ \t]+", section, maxsplit=1)[0].strip()
    meta: dict[str, str] = {}
    for line in header.splitlines():
        if not line.startswith("- "):
            continue
        key, sep, value = line[2:].partition("=")
        key = key.strip()
        if sep and key in (*SCOPE, "标签", "结论", "允许检索"):
            if key in meta:
                return "invalid"
            meta[key] = value.strip()
    if meta.get("允许检索") != "是":
        return "disabled" if meta.get("允许检索") == "否" else "invalid"
    if (meta.get("结论") not in STATES or not summary or len(summary) > 3000 or
            any(not fields(meta.get(k, "")) for k in (*SCOPE, "标签"))):
        return "invalid"
    return meta, summary


PROJECT_KB = Path("doc/rsi/ascend-kb")
SCOPES = ("private", "shared")


def locate_kb(explicit: str | None) -> Path | None:
    """Prefer this checkout to unrelated user defaults, stopping at a nested Git root."""
    if explicit is not None:
        return Path(explicit) if explicit else None
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        if (base / "engine/framework.toml").is_file() and (base / "deploy/rsinfer.py").is_file():
            return base / PROJECT_KB
        if (base / ".git").exists():
            break
    legacy = os.environ.get("RSINFER_ASCEND_KB")
    return Path(legacy) if legacy else None


def entries(root: Path, scope: str | None) -> list[tuple[str, Path]]:
    """Scan only the two project directories, or the one explicitly configured legacy directory."""
    if root.parts[-3:] != PROJECT_KB.parts:
        if scope:
            raise ValueError("Scope requires a project knowledge base")
        return [("external", file) for file in root.iterdir()]
    result = []
    for name in SCOPES:
        if scope and name != scope:
            continue
        folder = root / name
        try:
            info = folder.lstat()
        except FileNotFoundError:
            continue
        if not ordinary(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("Invalid scope directory")
        result.extend((name, file) for file in folder.iterdir())
    return result


def search(args: argparse.Namespace) -> dict:
    invalid = {"status": "invalid_root", "hits": []}
    missing = {"status": "not_configured", "hits": []}
    root = None
    try:
        root = locate_kb(args.kb)
        if root is None:
            return missing
        if not root.is_absolute() or ".." in root.parts or root == root.parent:
            return invalid
        if os.name == "nt" and root.drive.startswith("\\"):
            return invalid
        # macOS exposes its standard temp directory under the /var system alias.
        if sys.platform == "darwin" and root.parts[:2] in (("/", "var"), ("/", "tmp")) and len(root.parts) > 2:
            root = Path("/private").joinpath(*root.parts[1:])
        for part in reversed((root, *root.parents)):
            if not ordinary(part.lstat()):
                return invalid
        files = entries(root, args.scope)
    except FileNotFoundError:
        return missing if args.kb is None and root is not None and root.parts[-3:] == PROJECT_KB.parts else invalid
    except (OSError, ValueError):
        return invalid
    topics = {t.strip().casefold() for t in args.topic if t.strip()}
    target = (args.chip, args.model, args.quant, args.phase)
    matches = []
    skipped: Counter[str] = Counter()
    for scope, path in files:
        if not NAME.fullmatch(path.name) or (args.read and args.read != path.stem):
            continue
        try:
            card = parse(path)
        except OSError:
            card = "unreadable"
        except ValueError:
            card = "invalid"
        if isinstance(card, str):
            skipped[card] += 1
            continue
        meta, summary = card
        scopes = [fields(meta[k]) for k in SCOPE]
        rules = list(zip(scopes, target))
        if any(v.strip().casefold() not in s and s != {"*"} for s, v in rules):
            continue
        shared = fields(meta["标签"]) & topics
        if not shared:
            continue
        generic = [k for k, s in zip(SCOPE, scopes) if s == {"*"}]
        hit = {"id": path.stem, "scope": scope, "result": meta["结论"], "matched": sorted(shared), "generic": generic}
        if args.read:
            hit["summary"] = summary
        matches.append(hit)
    if args.read:
        if not matches:
            return {"status": "no_match", "hits": []}
        if len(matches) > 1:
            return {"status": "ambiguous", "hits": []}
        return {"status": "found", **matches[0]}
    matches.sort(key=lambda h: (len(h["generic"]), -len(h["matched"]), h["id"]))
    return {"status": "ok" if matches else "no_match", "hits": matches,
            "skipped": sum(skipped.values()), "skipped_by_reason": dict(sorted(skipped.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", help="Absolute knowledge directory (default: current RSInfer project)")
    parser.add_argument("--scope", choices=SCOPES, help="Limit project results to one directory")
    for key in ("chip", "model", "quant", "phase"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--topic", action="append", required=True, help="Exact tag, repeat for alternatives")
    parser.add_argument("--read", metavar="ID", help="Read only this matching card's approved summary")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(search(args), ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
