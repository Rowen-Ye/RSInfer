"""List all approved Ascend experience briefs or read one card's designated detail section."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import stat
import sys

NAME = re.compile(r"ASC-[A-Z0-9][A-Z0-9_-]{0,59}\.md")
SCOPE = ("芯片", "模型", "量化", "阶段")
STATES = {"有效", "无效", "有条件", "待验证"}
MAX_BYTES = 64 * 1024
PROJECT_KB = Path("doc/rsi/ascend-kb")
SCOPES = ("private", "shared")


def ordinary(info: os.stat_result) -> bool:
    return not (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def fields(value: str) -> set[str]:
    return {x.strip().casefold() for x in re.split("[,，、]", value) if x.strip()}


def parse_text(raw: bytes, *, draft: bool = False) -> tuple[dict[str, str], str] | str:
    """The single-line title is the brief. Only the designated section is readable as detail."""
    if len(raw) > MAX_BYTES:
        return "too_large"
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    header, marker, section = text.partition("\n## 经验摘要\n")
    if not marker:
        return "invalid"
    summary = re.split(r"(?m)^ {0,3}#{1,2}(?:[ \t]|$)", section, maxsplit=1)[0].strip()
    meta: dict[str, str] = {}
    for line in header.splitlines():
        if not line.startswith("- "):
            continue
        key, sep, value = line[2:].partition("=")
        key = key.strip()
        if sep and key in (*SCOPE, "场景", "标签", "结论", "允许检索"):
            if key in meta:
                return "invalid"
            meta[key] = value.strip()
    if meta.get("允许检索") != ("否" if draft else "是"):
        return "disabled" if meta.get("允许检索") == "否" else "invalid"
    if (meta.get("结论") not in STATES or not summary or len(summary) > 3000 or
            any(not fields(meta.get(k, "")) for k in (*SCOPE, "标签"))):
        return "invalid"
    title = next((line[2:].strip() for line in header.splitlines() if line.startswith("# ")), "")
    if draft and not title:
        return "invalid"
    # Some legacy notes have no heading. Keep the detail section out of the list.
    meta["简介"] = (title[:120] or "未填写标题") + ("…" if len(title) > 120 else "")
    return meta, summary


def parse(path: Path) -> tuple[dict[str, str], str] | str:
    info = path.lstat()
    if not ordinary(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        return "unsafe_file"
    if info.st_size > MAX_BYTES:
        return "too_large"
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            return "unsafe_file"
        return parse_text(stream.read(MAX_BYTES + 1))


def project_kb() -> Path | None:
    """Stay in the current checkout even if a different fallback was configured."""
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        if (base / "engine/framework.toml").is_file() and (base / "deploy/rsinfer.py").is_file():
            return base / PROJECT_KB
        if (base / ".git").exists():
            break
    return None


def locate_kb(explicit: str | None) -> Path | None:
    if explicit is not None:
        return Path(explicit) if explicit else None
    legacy = os.environ.get("RSINFER_ASCEND_KB")
    return project_kb() or (Path(legacy) if legacy else None)


def check_root(root: Path) -> Path:
    if not root.is_absolute() or ".." in root.parts or root == root.parent:
        raise ValueError("Invalid root")
    if os.name == "nt" and root.drive.startswith("\\"):
        raise ValueError("Network path")
    # macOS exposes its standard temp directory under the /var and /tmp aliases.
    if sys.platform == "darwin" and root.parts[:2] in (("/", "var"), ("/", "tmp")) and len(root.parts) > 2:
        root = Path("/private").joinpath(*root.parts[1:])
    for part in reversed((root, *root.parents)):
        info = part.lstat()
        if not ordinary(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("Invalid directory")
    return root


def entries(root: Path, scope: str | None) -> list[tuple[str, Path]]:
    """Scan only the two project directories, or the one configured legacy directory."""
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


def collect(files: list[tuple[str, Path]], *, read: str | None = None,
            query: tuple[str, ...] = (), topics: set[str] | None = None) -> dict:
    """An empty query is the RSI index. Only explicit legacy queries filter by workload."""
    matches = []
    candidates = 0
    skipped: Counter[str] = Counter()
    for scope, path in files:
        if not NAME.fullmatch(path.name) or (read is not None and read != path.stem):
            continue
        candidates += 1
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
        hit = {"id": path.stem, "scope": scope, "result": meta["结论"]}
        if query:
            scopes = [fields(meta[k]) for k in SCOPE]
            if any(v.strip().casefold() not in s and s != {"*"} for s, v in zip(scopes, query)):
                continue
            shared = fields(meta["标签"]) & (topics or set())
            if not shared:
                continue
            hit.update(matched=sorted(shared), generic=[k for k, s in zip(SCOPE, scopes) if s == {"*"}])
        else:
            hit.update(brief=meta["简介"], chip=meta["芯片"], model=meta["模型"], quant=meta["量化"],
                       phase=meta["阶段"], scenario=meta.get("场景") or "未注明", tags=meta["标签"])
        if read is not None:
            hit["summary"] = summary
        matches.append(hit)
    if read is not None:
        if not matches:
            return {"status": "no_match", "hits": []}
        # Never silently switch sources when a duplicate is revoked or filtered out.
        if candidates > 1:
            return {"status": "ambiguous", "hits": []}
        return {"status": "found", **matches[0]}
    if query:
        matches.sort(key=lambda h: (len(h["generic"]), -len(h["matched"]), h["id"]))
    else:
        matches.sort(key=lambda h: (h["id"], h["scope"]))
    return {"status": "ok" if matches else "no_match", "hits": matches,
            "skipped": sum(skipped.values()), "skipped_by_reason": dict(sorted(skipped.items()))}


def search(args: argparse.Namespace) -> dict:
    invalid = {"status": "invalid_root", "hits": []}
    missing = {"status": "not_configured", "hits": []}
    root = None
    try:
        root = locate_kb(args.kb)
        if root is None:
            return missing
        files = entries(check_root(root), args.scope)
    except FileNotFoundError:
        return missing if args.kb is None and root is not None and root.parts[-3:] == PROJECT_KB.parts else invalid
    except (OSError, ValueError):
        return invalid
    query = (args.chip, args.model, args.quant, args.phase) if args.topic else ()
    result = collect(files, read=args.read, query=query, topics={t.strip().casefold() for t in args.topic})
    if not query and args.read is None:
        hits = result["hits"]
        end = args.offset + args.limit if args.limit else len(hits)
        result.update(hits=hits[args.offset:end], total=len(hits), next_offset=end if end < len(hits) else None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", help="Absolute knowledge directory (default: current RSInfer project)")
    parser.add_argument("--scope", choices=SCOPES, help="Limit project results to one directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index", action="store_true", help="List every approved brief (default)")
    mode.add_argument("--read", metavar="ID", help="Read the designated section of one approved card")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Index page size, default all")
    for key in ("chip", "model", "quant", "phase"):
        parser.add_argument("--" + key)
    parser.add_argument("--topic", action="append", default=[], help="Legacy exact tag filter, repeatable")
    args = parser.parse_args()
    legacy = (args.chip, args.model, args.quant, args.phase, args.topic or None)
    if any(v is not None for v in legacy) and (args.index or not all(legacy)):
        parser.error("Use all five legacy filters together, without --index")
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Invalid index range")
    if (args.offset or args.limit) and (args.topic or args.read is not None):
        parser.error("Only the brief index supports pagination")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(search(args), ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
