"""One-shot isolated A3 verification. Never modify the reference service, model or Python environment."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import zipfile
from typing import Any
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLI = [sys.executable, str(ROOT / "deploy/rsinfer.py")]
PROMPTS = ("中国的首都是", "The sum of two and three is", "def square(x):\n    return x",
           "Once upon a time, a curious child")
TAG = "Q4_ACCEPT_TOKENS "
PROBE = "Q4_GDN_ACTIVE"


def complete(url: str, name: str, prompt: str | list[int], tokens: int, *, reference: bool = False,
             sampled: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = dict(model=name, prompt=prompt, max_tokens=tokens, temperature=0, stream=False)
    if sampled:
        del body["temperature"]
        body["seed"] = 443
    if reference:
        body.update(return_token_ids=True, add_special_tokens=False)
    req = Request(url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1200) as response:
        reply = json.load(response)
    if not reply.get("choices") or reply["usage"]["completion_tokens"] < 1:
        raise ValueError(f"empty generation: {reply!r}")
    return reply


def command(log: Path, *args: str, engine: Path | None = None,
            outcome: dict[str, Any] | None = None) -> str:
    env = os.environ.copy()
    if engine is not None:
        env["PYTHONPATH"] = os.pathsep.join((str(engine), str(ROOT)))
    print(f"Running {log.name}", flush=True)
    err = log.with_suffix(log.suffix + ".stderr")
    with log.open("w") as out, err.open("w") as stderr:
        proc = subprocess.run(args, cwd=ROOT, env=env, stdout=out, stderr=stderr)
    if outcome is not None:
        code = proc.returncode
        outcome.update(returncode=code, exit_code=128 - code if code < 0 else code)
        if code < 0:
            try:
                outcome["signal"] = signal.Signals(-code).name
            except ValueError:
                outcome["signal"] = f"signal {-code}"
    text = log.read_text(errors="replace")
    if proc.returncode:
        detail = err.read_text(errors="replace")[-1800:]
        raise RuntimeError(f"{log.name} failed ({proc.returncode})\n{text[-1800:]}\n{detail}")
    return text


def check_operators(out: Path, engine: Path, result: dict[str, Any]) -> None:
    """Isolate native failures and preserve diagnostics for every numerical check."""
    outcomes: dict[str, dict[str, Any]] = {}
    result["operators"] = outcomes
    failures: list[str] = []
    for op in ("gdn", "ple", "attention", "moe"):
        outcome: dict[str, Any] = {}
        outcomes[op] = outcome
        try:
            command(out / f"{op}.log", sys.executable, "-u", "-X", "faulthandler",
                    str(HERE / f"packages/kernels-qwen4-npu/tests/test_{op}_npu.py"),
                    engine=engine, outcome=outcome)
        except RuntimeError:
            failures.append(f"{op} ({outcome.get('signal', 'exit')} {outcome['exit_code']})")
    if failures:
        raise RuntimeError(f"NPU numerical checks failed for {failures}. See their .log and .log.stderr files.")


def plans(run: Path, ranks: int, npu: bool) -> list[Path]:
    files = sorted((run / "host-a/snapshots/.run").glob("worker-*/log"))
    if len(files) != ranks:
        raise RuntimeError("unexpected worker count or a replaced worker")
    for file in files:
        records = [line.split("core.plan: ", 1)[1] for line in file.read_text(errors="replace").splitlines()
                   if "core.plan: " in line]
        plan = json.loads(records[-1])
        if plan["platform"] != ("npu_eager" if npu else "torch_eager"):
            raise RuntimeError(f"wrong platform in {file}")
        if plan["cuda_graph"]["mode"] != "off" or plan["cuda_graph"]["buckets"]:
            raise RuntimeError("expected eager, graphs disabled")
        for phase in ("prefill", "decode"):
            chosen = plan[phase]["layers.qwen4@1"]
            for op in ("gdn", "attention", "hc", "ple", "moe"):
                key = f"qwen4.{op}@1"
                if chosen[key] != ("ascend." if npu else "reference.") + key:
                    raise RuntimeError(f"unexpected {key} solution in {file}")
    return files


def insert(path: Path, needle: str, code: str) -> None:
    original = path.read_text()
    if original.count(needle) != 1:
        raise ValueError(f"probe anchor mismatch: {path}")
    path.write_text(original.replace(needle, code + needle))


def recent(path: Path, offset: int) -> str:
    with path.open("rb") as f:
        f.seek(offset)
        return f.read().decode(errors="replace")


def run_check(args: argparse.Namespace, result: dict[str, Any]) -> None:
    out: Path = args.out
    ws, run = out / "workspace", out / "engine-run"
    npu = not args.cpu_fixture
    device = "npu" if npu else "cpu"
    model = args.model.resolve()
    if not model.is_dir():
        raise ValueError(f"missing model directory: {model}")
    mask = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if npu:
        devices = mask.split(",")
        if (len(devices) not in (1, 2) or any(not d.isascii() or not d.isdecimal() for d in devices)
                or (len(devices) == 2 and int(devices[0]) >= int(devices[1]))):
            raise ValueError("set ASCEND_RT_VISIBLE_DEVICES to one or two assigned, ascending device IDs")
        ranks = len(devices)
    else:
        ranks = args.cpu_ranks
        if "fixture_shard_rows" not in json.loads((model / "config.json").read_text())["text_config"]:
            raise ValueError("--cpu-fixture is only for the miniature test checkpoint")
    result.update(device=device, ranks=ranks, python=sys.version, visible=mask, versions={})
    for name in ("torch", "torch-npu", "transformers", "safetensors", "vllm", "vllm-ascend",
                 "msgspec", "pyzmq", "cann-ops-transformer", "flash-linear-attention-npu-a3", "fla-npu", "pytest"):
        try:
            result["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["versions"][name] = None
    if npu:
        result["weights"] = json.loads(command(out / "weights.log", sys.executable, str(HERE / "check_weights.py"),
                                               str(model), *(["--sha256"] if args.sha256 else [])))
    archive = args.archive.resolve()
    command(out / "assemble.log", sys.executable, str(HERE / "assemble.py"), "--archive", str(archive),
            "--device", device, "--workspace", str(ws))
    command(out / "package.log", *CLI, "pkg", "verify", "-w", str(ws), "--pytest",
            *(["--pyright"] if args.pyright else []))
    if npu:
        command(out / "platform.log", sys.executable, "-m", "pytest", "-q", "tests/framework/platforms/ascend_checks.py")
        check_operators(out, ws / "engine", result)
    prompts: list[str] = list(PROMPTS) if npu else ["w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14", "w5 w7"]
    if npu:
        # Exercise both the short dense branch and the 2052-token sparse threshold.
        prompts.append("The quick brown fox jumps over the lazy dog. " * 225)
    result["reference"] = "pending" if args.baseline_url else "not supplied"
    # Install token tracing only in the temporary candidate tree. Never edit the source packages.
    insert(ws / "engine/layers/sampler/unit.py", "        indices = None\n",
           '        if not torch.isfinite(logits).all().item():\n            raise ValueError("nonfinite Qwen4 logits")\n')
    insert(ws / "engine/layers/sampler/unit.py", "        return sampled\n",
           '        import json, sys\n        print("Q4_ACCEPT_TOKENS " + json.dumps(sampled.cpu().tolist()), '
           'file=sys.stderr, flush=True)\n')
    probe = out / "probe"
    shutil.copytree(ws, probe)
    kernel = "qwen4_npu" if npu else "qwen4"
    insert(probe / f"engine/kernels/{kernel}/gdn.py", "    q, k, v, beta, decay, z = project(",
           '    import sys\n    print("Q4_GDN_ACTIVE", file=sys.stderr, flush=True)\n')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        port = sock.getsockname()[1]
    addr = f"http://127.0.0.1:{port}"
    mesh = ["--gpus", ",".join(map(str, range(ranks)))] if npu else ["--ranks", str(ranks)]
    cmd = [*CLI, "serve", str(model), "--workspace", str(ws), "--device", device, *mesh,
           "--host", "127.0.0.1", "--port", str(port), "--run", str(run), "--max-rows", "2",
           "--max-context", "4096" if npu else "32", "--token-budget", "256" if npu else "8",
           "--page-size", "16" if npu else "4", "--timeout", "3600", "--cuda-graph", "off", "--detach"]
    result["serve"] = cmd
    generation: list[dict[str, Any]] = []
    result["generations"] = generation
    try:
        command(out / "serve.log", *cmd)
        logs = plans(run, ranks, npu)

        def request(prompt: str, trace: bool = False, *, sampled: bool = False) -> dict[str, Any]:
            before = [p.stat().st_size for p in logs]
            started = time.monotonic()
            res = complete(addr, "Qwen4-35B-A3B", prompt, 8, sampled=sampled)
            parts = [recent(p, mark) for p, mark in zip(logs, before, strict=True)]
            ids = [[int(t) for line in chunk.splitlines() if TAG in line
                    for t in json.loads(line.split(TAG, 1)[1])] for chunk in parts]
            if not all(i == ids[0] and len(i) == res["usage"]["completion_tokens"] for i in ids):
                raise RuntimeError(f"rank tokens disagree or are missing: {ids}")
            if not all((PROBE in text) == trace for text in parts):
                raise RuntimeError(f"GDN probe mismatch, expected active={trace}")
            return dict(seconds=time.monotonic() - started, token_ids=ids[0], usage=res["usage"],
                        text=res["choices"][0]["text"], identities=res["engine_identities"])

        for prompt in prompts:
            generation.append(request(prompt))
        if npu and generation[-1]["usage"]["prompt_tokens"] < 2052:
            raise RuntimeError("long input did not reach QSA threshold")
        result["seeded_sampling"] = request(prompts[1], sampled=True)
        controls = [*CLI, "control"]
        command(out / "check.log", *controls, "check", "--run", str(run), "--source", str(probe))
        apply = [*controls, "apply", "--run", str(run)]
        dry = json.loads(command(out / "dry-run.json", *apply, "--source", str(probe), "--dry-run"))
        if dry["status"] != "planned":
            raise RuntimeError("hot change plan failed")
        for name, source in (("apply", probe), ("rollback", ws)):
            action = json.loads(command(out / (name + ".json"), *apply, "--source", str(source),
                                        "--wait-empty", "--intent", "qwen4-" + name))
            if action["status"] != "committed" or plans(run, ranks, npu) != logs:
                raise RuntimeError("change failed or replaced a worker")
            workers = [v for k, v in action["done"].items() if "/worker/" in k]
            if len(workers) != ranks or not all(f"kernels.{kernel}" in v["loaded"] and
                                                "core.state.weights" not in v["loaded"] for v in workers):
                raise RuntimeError("unexpected unit reloads")
            row = request(prompts[0], name == "apply")
            if row["token_ids"] != generation[0]["token_ids"]:
                raise RuntimeError(f"greedy IDs changed after {name}")
            result[name] = {"identity": action["identity"], "timings_s": action["timings_s"], "request": row}
        if result["apply"]["identity"]["old"] != result["rollback"]["identity"]["new"]:
            raise RuntimeError("rollback did not restore original identity")
    finally:
        if (run / "engine.json").exists():
            command(out / "stop.log", *CLI, "stop", "--run", str(run))

    # Run the external comparison after the isolated candidate is down. A baseline issue
    # must not prevent collecting hot-change evidence or interfere with the cleanup.
    baselines: list[dict[str, Any]] = []
    if args.baseline_url:
        sys.path.insert(0, str(ROOT / "engine"))
        from frontend.tokenizer.unit import HFTokenizer
        tok = HFTokenizer(str(model / "tokenizer-compat" if npu else model), str(model))
        for prompt in prompts:
            # Pass exactly the IDs used by RSInfer, regardless of vLLM tokenizer defaults.
            input_ids = tok.encode(prompt)
            base = complete(args.baseline_url, args.baseline_model, input_ids, 8, reference=True)
            returned = base["choices"][0].get("prompt_token_ids")
            if returned is not None and input_ids != returned:
                raise RuntimeError("reference changed the input IDs")
            baselines.append(base)
        (out / "vllm.json").write_text(json.dumps(baselines, ensure_ascii=False, indent=2))
    match: list[bool] = []
    if baselines:
        for row, base in zip(generation, baselines, strict=True):
            ids = base["choices"][0].get("token_ids")
            if not ids or row["usage"]["prompt_tokens"] != base["usage"]["prompt_tokens"]:
                raise RuntimeError("reference lacks output IDs or the input token counts differ")
            match.append(row["token_ids"] == ids)
        result["reference"] = {"greedy_exact_match": match}
    if baselines and not all(match):
        raise RuntimeError("reference token IDs differ, inspect vllm.json and result.json before tuning")


def report(out: Path) -> None:
    """Collect only validation records and log tails. Never include checkpoints, environments or workspaces."""
    run = out / "engine-run"
    paths = [p for p in out.iterdir() if p.suffix in {".log", ".stderr", ".json"}]
    paths += [run / "engine.log", *(run / "host-a/snapshots/.run").glob("*/log")]
    with zipfile.ZipFile(out / "report.zip", "w", zipfile.ZIP_DEFLATED) as dest:
        for path in sorted(paths):
            if path.is_file() and not path.is_symlink():
                offset = 0 if path.suffix == ".json" else max(0, path.stat().st_size - 262144)
                dest.writestr(str(path.relative_to(out)), recent(path, offset))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "stock.tgz")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--baseline-url", help="Optional existing vLLM root, without /v1")
    parser.add_argument("--baseline-model", default="Qwen4-35B-A3B")
    parser.add_argument("--sha256", action="store_true")
    parser.add_argument("--pyright", action="store_true")
    parser.add_argument("--cpu-fixture", action="store_true")
    parser.add_argument("--cpu-ranks", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["no_proxy"] = ",".join(filter(None, [os.getenv("no_proxy") or os.getenv("NO_PROXY"),
                                                    "127.0.0.1", "localhost"]))
    result: dict[str, Any] = {"status": "failed"}
    try:
        run_check(args, result)
        result["status"] = "smoke_passed" if not args.baseline_url else "smoke_and_greedy_passed"
    except BaseException:
        result["error"] = traceback.format_exc()
        raise
    finally:
        path = args.out / "result.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        report(args.out)
        print(f"{result['status']} — {path}", flush=True)


if __name__ == "__main__":
    main()
