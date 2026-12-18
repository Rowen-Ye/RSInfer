"""Save a disabled draft from UTF-8 stdin and refresh the private Markdown overview."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

from search import MAX_BYTES, NAME, check_root, collect, entries, ordinary, parse_text, project_kb

MARKER = "<!-- rsinfer-ascend: generated local index -->"


def check_private(path: Path) -> None:
    """Fail closed if this checkout might stage a draft or the combined index."""
    check_root(path.parent)
    if any((p / ".git").exists() for p in path.parents):
        # check-ignore without --no-index also rejects already tracked paths.
        subprocess.run(["git", "check-ignore", "-q", "--", path.name], cwd=path.parent,
                       check=True, stderr=subprocess.DEVNULL)
    else:
        # A standalone Windows export may have no Git installation.
        rules = path.parent / ".gitignore"
        info = rules.lstat()
        if not ordinary(info) or not stat.S_ISREG(info.st_mode):
            raise ValueError("Invalid ignore file")
        patterns = [line for line in rules.read_text("utf-8").splitlines() if line and not line.startswith("#")]
        if patterns != ["*", "!.gitignore"]:
            raise ValueError("Missing private ignore rules")


def check_index(path: Path) -> None:
    check_private(path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not ordinary(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Unsafe index")
    with path.open("rb") as stream:
        if stream.readline(128).rstrip(b"\r\n") != MARKER.encode():
            raise ValueError("Unmanaged index")


def cell(value: str) -> str:
    """Keep card text inert in a Markdown table, including links and raw HTML."""
    return re.sub(r"[\\`*_[\]<>|&~!]", lambda m: f"&#{ord(m[0])};", " ".join(value.split()))


def refresh(root: Path, index: Path) -> dict:
    data = collect(entries(root, None))
    reasons = data["skipped_by_reason"]
    disabled = reasons.get("disabled", 0)
    lines = [
        MARKER, "# 昇腾 RSI 经验总览", "",
        "仅供本地查看。此表由 archive.py 生成，修改经验后请刷新。RSI 每轮从源文件核验授权。", "",
        f"已启用 {len(data['hits'])} 条，未启用 {disabled} 条，其他跳过 {data['skipped'] - disabled} 条。", "",
        "| 来源 | 编号 | 一句话简介 | 芯片 | 模型 | 量化 | 阶段 | 场景 | 标签 | 结论 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for hit in data["hits"]:
        scope, key = hit["scope"], hit["id"]
        link = f"[{key}](../{scope}/{key}.md)"
        values = (cell(hit[k]) for k in ("brief", "chip", "model", "quant", "phase", "scenario", "tags", "result"))
        lines.append("| " + " | ".join((scope, link, *values)) + " |")
    # Write beside the target, so replacement is atomic on Windows as well as POSIX.
    check_index(index)
    stream = tempfile.NamedTemporaryFile(dir=index.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            check_private(tmp)
            stream.write(("\n".join(lines) + "\n").encode("utf-8"))
        check_index(index)
        os.replace(tmp, index)
    finally:
        tmp.unlink(missing_ok=True)
    return {"total": len(data["hits"]), "skipped_by_reason": reasons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--refresh", action="store_true", help="Rebuild only private/INDEX.md")
    mode.add_argument("id", nargs="?", help="New ASC-... ID without extension; read a disabled draft on stdin")
    args = parser.parse_args()
    saved = False
    error = "invalid_id"
    try:
        raw = b""
        if args.id is not None:
            if not NAME.fullmatch(args.id + ".md"):
                raise ValueError("Invalid ID")
            # Do not hold a stale directory or ignore check while waiting for the author.
            error = "invalid_draft"
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
            if isinstance(parse_text(raw, draft=True), str):
                raise ValueError("Expected a disabled draft")

        error = "unsafe_destination"
        root = project_kb()
        if root is None:
            raise ValueError("No project")
        private = check_root(root / "private")
        index = private / "INDEX.md"
        check_index(index)
        if args.id is not None:
            target = private / (args.id + ".md")
            if any(p.name.casefold() == target.name.casefold() for _, p in entries(root, None)):
                error = "duplicate_id"
                raise ValueError("Duplicate ID")
            check_private(target)
            error = "write_failed"
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
            with os.fdopen(fd, "wb") as out:
                check_private(target)
                if not os.path.samestat(target.lstat(), os.fstat(fd)):
                    raise ValueError("Draft replaced")
                out.write(raw)
            saved = True
        error = "archived_index_failed" if saved else "refresh_failed"
        stats = refresh(root, index)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print(json.dumps({"status": error, "saved": saved}))
        return 1
    print(json.dumps({"status": "archived" if saved else "refreshed", "saved": saved, **stats}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
