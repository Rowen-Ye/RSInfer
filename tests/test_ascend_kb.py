"""Exercise the standalone Ascend skill through its CLI in disposable checkouts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.covers(edges=(), ladder=(), kinds=())
REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / ".claude/skills/rsinfer-ascend/scripts"
KB = Path("doc/rsi/ascend-kb")
QUERY = ("--chip", "A3", "--model", "Qwen4.0-35B", "--quant", "W4A8", "--phase", "decode", "--topic", "GDN")


@pytest.fixture
def kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "项目 1"
    for name in ("engine/framework.toml", "deploy/rsinfer.py"):
        (root / name).parent.mkdir(parents=True)
        (root / name).touch()
    for name in (".gitignore", "private/.gitignore"):
        (root / KB / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / KB / name, root / KB / name)
    (root / KB / "shared").mkdir()
    monkeypatch.chdir(root / "deploy")
    monkeypatch.delenv("RSINFER_ASCEND_KB", raising=False)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root / KB


def card(title: str, *, enabled: str = "是", chip: str = "A3", result: str = "有效") -> str:
    return f"""# {title}

- 允许检索 = {enabled}
- 结论 = {result}
- 芯片 = {chip}
- 模型 = Qwen4.0-35B
- 量化 = W4A8
- 阶段 = decode
- 场景 = 低时延
- 标签 = GDN，短算子

## 经验摘要

evidence-{chip}

## 附注

not-for-output
"""


def cli(*args: str, tool: str = "search", body: str = "", success: bool = True) -> dict[str, Any]:
    p = subprocess.run([sys.executable, "-B", str(SCRIPTS / f"{tool}.py"), *args],
                       input=body.encode(), capture_output=True)
    assert (p.returncode == 0) == success, (p.stdout, p.stderr)
    assert b"not-for-output" not in p.stdout + p.stderr
    return json.loads(p.stdout)


def test_index_is_unfiltered_and_read_is_selective(kb: Path) -> None:
    old = card("A2 fusion", chip="A2", result="无效").replace("- 场景 = 低时延\n", "").replace("Qwen4.0-35B", "Qwen3.8")
    (kb / "private/ASC-A.md").write_bytes(old.replace("\n", "\r\n").encode("utf-8-sig"))
    (kb / "shared/ASC-B.md").write_text(card("A3 state", result="有条件"))
    other = card("A5 overlap", chip="A5", result="待验证").replace("W4A8", "BF16").replace("decode", "prefill")
    (kb / "shared/ASC-C.md").write_text(other.replace("GDN", "MoE"))
    (kb / "private/ASC-D.md").write_text(card("draft-secret", enabled="否"))
    data = cli("--index")
    assert data == cli()
    assert data["total"] == 3 and data["skipped_by_reason"] == {"disabled": 1}
    assert [(h["id"], h["scope"], h["brief"], h["result"]) for h in data["hits"]] == [
        ("ASC-A", "private", "A2 fusion", "无效"), ("ASC-B", "shared", "A3 state", "有条件"),
        ("ASC-C", "shared", "A5 overlap", "待验证")]
    assert data["hits"][0]["model"] == "Qwen3.8" and data["hits"][1]["scenario"] == "低时延"
    assert data["hits"][2]["phase"] == "prefill" and data["hits"][2]["quant"] == "BF16"
    assert "evidence-" not in str(data) and "draft-secret" not in str(data) and "ASC-D" not in str(data)
    assert not (kb / "private/INDEX.md").exists()
    page = cli("--index", "--limit", "2")
    assert page["next_offset"] == 2
    tail = cli("--index", "--offset", "2", "--limit", "2")
    assert page["hits"] + tail["hits"] == data["hits"] and tail["next_offset"] is None
    assert cli("--scope", "private", "--read", "ASC-A")["summary"] == "evidence-A2"
    assert cli("--read", "ASC-D")["status"] == "no_match"
    assert [h["id"] for h in cli(*QUERY)["hits"]] == ["ASC-B"]
    assert cli(*QUERY, "--read", "ASC-A")["status"] == "no_match"


def test_duplicate_ids_revocation_and_invalid_cards(kb: Path) -> None:
    a = kb / "private/ASC-X.md"
    a.write_text(card("private", chip="A2"))
    (kb / "shared/ASC-X.md").write_text(card("shared"))
    (kb / "private/ASC-BAD.md").write_text(card("secret").replace("结论 = 有效", "允许检索 = 否"))
    (kb / "private/ASC-LINK.md").symlink_to(a)
    os.link(a, kb / "private/ASC-HARD.md")
    assert cli("--index")["skipped_by_reason"] == {"invalid": 1, "unsafe_file": 3}
    (kb / "private/ASC-HARD.md").unlink()
    assert cli("--read", "ASC-X") == {"status": "ambiguous", "hits": []}
    assert cli(*QUERY, "--read", "ASC-X")["status"] == "ambiguous"
    assert cli("--scope", "shared", "--read", "ASC-X")["summary"] == "evidence-A3"
    a.write_text(card("revoked", enabled="否"))
    assert cli("--read", "ASC-X")["status"] == "ambiguous"
    assert cli("--scope", "private", "--read", "ASC-X")["status"] == "no_match"
    assert cli("--read", "../ASC-X")["status"] == "no_match"
    assert cli("--index")["total"] == 1


def test_archive_refresh_and_git_boundary(kb: Path) -> None:
    (kb / "shared/ASC-E.md").write_text(card("Shared"))
    draft = card("Private | [link](url)", enabled="否", result="无效")
    result = cli("ASC-D", tool="archive", body=draft)
    index = kb / "private/INDEX.md"
    path = kb / "private/ASC-D.md"
    assert result["status"] == "archived" and path.read_text() == draft
    assert "Shared" in index.read_text() and "Private" not in index.read_text()
    assert cli("--index")["total"] == 1
    for key in ("ASC-D", "ASC-E", "../ASC-D"):
        cli(key, tool="archive", body=draft + "extra", success=False)
    assert path.read_text() == draft
    path.write_text(draft.replace("允许检索 = 否", "允许检索 = 是"))
    assert cli("--index")["total"] == 2
    cli("--refresh", tool="archive")
    view = index.read_text()
    assert "Private" in view and "Shared" in view and "evidence-" not in view
    assert "[link](url)" not in view and "not-for-output" not in view
    cli("--refresh", tool="archive")
    assert index.read_text() == view
    subprocess.run(["git", "add", "-A"], cwd=kb, check=True)
    tracked = subprocess.check_output(["git", "ls-files", "private"], cwd=kb, text=True)
    assert tracked.splitlines() == ["private/.gitignore"]
    path.write_text(draft)
    assert cli("--read", "ASC-D")["status"] == "no_match"
    cli("--refresh", tool="archive")
    assert "Private" not in index.read_text()
    (kb / "shared/ASC-E.md").unlink()
    cli("--refresh", tool="archive")
    assert "Shared" not in index.read_text() and cli("--index")["total"] == 0


def test_archive_refuses_unsafe_writes(kb: Path) -> None:
    for invalid in (card("enabled"), "invalid", card("bad", enabled="否") + "x" * 65536):
        cli("ASC-Z", tool="archive", body=invalid, success=False)
    index = kb / "private/INDEX.md"
    draft = card("safe", enabled="否")
    index.write_text("user notes")
    cli("ASC-Z", tool="archive", body=draft, success=False)
    assert index.read_text() == "user notes"
    index.unlink()
    target = kb / "shared/ASC-E.md"
    target.write_text(card("unchanged"))
    index.symlink_to(target)
    cli("--refresh", tool="archive", success=False)
    assert target.read_text() == card("unchanged")
    index.unlink()
    cli("--refresh", tool="archive")
    subprocess.run(["git", "add", "-f", str(index)], check=True)
    cli("ASC-Z", tool="archive", body=draft, success=False)
    assert not (kb / "private/ASC-Z.md").exists()


def test_no_fallback_write_or_linked_scope(kb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    draft = card("safe", enabled="否")
    root = kb.parents[2]
    monkeypatch.setenv("RSINFER_ASCEND_KB", str(kb))
    monkeypatch.chdir(root.parent)
    cli("ASC-Z", tool="archive", body=draft, success=False)
    monkeypatch.chdir(root)
    (kb / "shared").rmdir()
    (kb / "shared").symlink_to(kb / "private", target_is_directory=True)
    assert cli("--index")["status"] == "invalid_root"
    cli("ASC-Z", tool="archive", body=draft, success=False)
    assert not (kb / "private/ASC-Z.md").exists()


@pytest.mark.parametrize("heading", ["  ## 附注", "   # 附注", "##"])
def test_detail_stops_at_markdown_section_boundaries(kb: Path, heading: str) -> None:
    (kb / "shared/ASC-N.md").write_text(card("Brief").replace("## 附注", heading))
    assert cli("--read", "ASC-N")["summary"] == "evidence-A3"


def test_private_directory_changed_while_waiting_for_input(kb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(SCRIPTS))
    archive = importlib.import_module("archive")

    class DraftStream:
        def read(self, size: int) -> bytes:
            private = kb / "private"
            private.rename(kb / "old")
            private.symlink_to(kb / "shared", target_is_directory=True)
            return card("never publish", enabled="否").encode()[:size]

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=DraftStream()))
    monkeypatch.setattr(sys, "argv", ["archive.py", "ASC-LOCAL"])
    assert archive.main() != 0
    assert not (kb / "shared/ASC-LOCAL.md").exists()
    assert not (kb / "shared/INDEX.md").exists()


def test_refresh_does_not_use_unprotected_tempfiles(kb: Path) -> None:
    (kb / "private/.gitignore").write_text("!tmp*\n")
    (kb / "private/ASC-L.md").write_text(card("Local"))
    cli("--refresh", tool="archive", success=False)
    assert not (kb / "private/INDEX.md").exists()
    assert not list((kb / "private").glob("tmp*"))


def test_offline_copy_rejects_malformed_ignore_rule(kb: Path, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    offline = tmp_path / "export"
    shutil.copytree(kb.parents[2], offline, ignore=shutil.ignore_patterns(".git"))
    monkeypatch.chdir(offline)
    private = offline / KB / "private"
    (private / ".gitignore").write_text(" *\n!.gitignore\n")
    cli("ASC-D", tool="archive", body=card("Local", enabled="否"), success=False)
    assert not (private / "ASC-D.md").exists()
    (private / ".gitignore").write_text("*\n!.gitignore\n")
    assert cli("ASC-D", tool="archive", body=card("Local", enabled="否"))["status"] == "archived"
