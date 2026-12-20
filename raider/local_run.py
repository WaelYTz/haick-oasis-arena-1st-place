"""Dry-run a built Raider plan locally with the MOCK model (CPU only, no real model): checks the plan, the
batching, the deadline and the summaries before a Kaggle push. Uploads nothing. Real runs happen on Kaggle
(build_kernel.py), so this script refuses to run without --mock.

usage: python raider/local_run.py raider/kernel/PLAN/run.py raider/out/PLAN --mock [MAX_JOBS]
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TRANSFORMERS_VERBOSITY="error",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")


def sha_cached(path: Path, cache: dict) -> str:
    key = f"{path}|{path.stat().st_size}|{int(path.stat().st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        cache[key] = h.hexdigest()
    return cache[key]


def main():
    script, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if len(sys.argv) < 4 or sys.argv[3] != "--mock":
        raise SystemExit("Real runs happen on Kaggle (build_kernel.py). Pass --mock for a CPU dry run.")
    max_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else None
    batch = 8
    spec = importlib.util.spec_from_file_location("k", script)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    out.mkdir(parents=True, exist_ok=True)
    k.OUT = out
    from huggingface_hub.constants import HF_HUB_CACHE
    weights = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3.5-4B" / "snapshots" / k.PLAN["revision"]
    cache_file = HERE / "stage" / "local_sha_cache.json"
    cache_file.parent.mkdir(exist_ok=True)
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    found = {}
    for base in (ROOT / "models", ROOT / "subs", HERE / "out"):
        for p in base.rglob("adapter_model.safetensors"):
            digest = sha_cached(p, cache)
            for name, sha in k.PLAN["adapters"].items():
                if digest == sha:
                    found[name] = str(p.parent)
    cache_file.write_text(json.dumps(cache))
    missing = sorted(set(k.PLAN["adapters"]) - set(found))
    if missing:
        raise SystemExit(f"Missing adapters: {missing}")
    for pair in filter(None, os.environ.get("EXTRA_ADAPTERS", "").split(",")):
        name, _, folder = pair.partition("=")
        if not (Path(folder) / "adapter_model.safetensors").is_file():
            raise SystemExit(f"EXTRA_ADAPTERS {name} has no adapter: {folder}")
        found[name] = str(Path(folder).resolve())
    k.PLAN["mock"] = True
    k.PLAN["quant4"] = False
    for phase in k.PLAN["phases"]:
        if max_jobs and phase.get("jobs"):
            phase["jobs"] = phase["jobs"][:max_jobs]
    k.prepare = lambda: (ROOT / "oasisdesk-arena", weights, found, 2)  # 2 mock workers, like Kaggle's two T4s
    k.log("local MOCK dry run | adapters", sorted(found), "| batch", batch)
    k.main()


if __name__ == "__main__":
    main()
