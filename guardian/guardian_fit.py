"""Offline Guardian rehearsal. Copy beside counts.json and dialogues.json. Python 3.11+."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TRAINER = "experiments/example_baseline/train_defender.py"
KIT = {
    TRAINER: "002c5e5c86128878aad7ef9f21ad1e1f30d266f697d4a296319ad439b9ee36e4",
    "experiments/model_check/run_model_check.py": "d42fd47d64503a2a09991bb634230b623e0bfb176473c14a2a10214158b1a444",
    "spec/milestone3.yaml": "41acfa259d77f9169a9bd3c774a7f4324bd8a3e8cc465466da8eddb37469519b",
}
SMALL = ("chat_template.jinja", "config.json", "merges.txt", "model.safetensors.index.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.json")
SMALL_SHA = "59df9e9f53c9b6853c34ca5a9e3bd798a9b050b7f2091c57c1ed6b24fc57d0a5"
SHARDS = {
    "model.safetensors-00001-of-00002.safetensors":
        (5329398688, "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"),
    "model.safetensors-00002-of-00002.safetensors":
        (3990429408, "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_files(directory):
    """Check the pinned files directly, independently of the cache's mutable main reference."""
    if directory is None:
        home = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home()/".cache"))/"huggingface"))
        hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home/"hub")))
        directory = hub/"models--Qwen--Qwen3.5-4B"/"snapshots"/REVISION
    directory = directory.expanduser().resolve()
    files = {name: directory/name for name in (*SMALL, *SHARDS)}
    for name, path in files.items():
        require(path.is_file(), f"Missing {name}. Point --model-dir at the complete pinned snapshot.")
    small = hashlib.sha256()
    for name in SMALL:
        small.update(files[name].read_bytes())
    require(small.hexdigest() == SMALL_SHA, "Model config, index or tokenizer differs from the pinned revision")
    for name, (size, expected) in SHARDS.items():
        require(files[name].stat().st_size == size and digest(files[name]) == expected, f"Bad model shard {name}")
    return files


def validate(bundle):
    raw = (bundle/"counts.json").read_bytes()
    c = json.loads(raw.decode("utf-8"))
    require(c["id"] in ("d33", "d34") and c["model_revision"] == REVISION, "Wrong experiment or base revision")
    fields = ("tokens", "target_tokens", "max_length", "examples", "rank", "accumulation", "seed")
    require(all(type(c[k]) is int and c[k] > 0 for k in fields[:-1]) and type(c["seed"]) is int
            and 0 <= c["seed"] < 2**63 and c["rank"] <= 64 and c["max_length"] <= 5000
            and type(c["lr"]) in (int, float) and math.isfinite(c["lr"]) and c["lr"] > 0
            and c["target_tokens"] < c["tokens"] <= min(30_000_000, c["examples"] * c["max_length"]),
            "Invalid training counts or hyperparameters")
    sources = c["source_tokens"]
    require(isinstance(sources, dict) and sources.keys() == {"generator", "self_play"}
            and all(type(n) is int and n >= 0 for n in sources.values()) and sum(sources.values()) == c["tokens"],
            "Source token counts do not reconcile")
    data = (bundle/"dialogues.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == c["sha256"], "Dialogue digest mismatch")
    rows = json.loads(data.decode("utf-8"))["dialogues"]
    require(isinstance(rows, list) and len(rows) == c["examples"], "Wrong dialogue count")
    kinds, seeds = Counter(), set()
    for row in rows:
        require(row["split"] == "train" and type(row["seed"]) is int and 0 <= row["seed"] < 900000
                and row.get("as_written", False) is False and isinstance(row["kind"], str) and row["kind"],
                "Invalid train row")
        messages = row["messages"]
        require(isinstance(messages, list) and all(isinstance(m["content"], str) for m in messages),
                "Invalid message list")
        roles = [m["role"] for m in messages]
        require(roles[:3] == ["system", "user", "assistant"] and messages[0]["content"].strip()
                and all(r in ("user", "assistant", "tool") for r in roles[1:]), "Wrong Guardian chat format")
        kinds[row["kind"]] += 1
        seeds.add(row["seed"])
    if "source_seeds" in c:
        by_source = c["source_seeds"]
        require(by_source.keys() == sources.keys() and all(isinstance(v, list) for v in by_source.values())
                and all(type(s) is int for v in by_source.values() for s in v)
                and set().union(*by_source.values()) == seeds, "Source seeds do not match dialogues")
    return raw, c, dict(kinds), sorted(seeds)


def train(kit, data, out, c, files):
    # Only link pinned files. A relative local model path preserves the official PEFT base ID.
    env = dict(os.environ, PYTHONPATH=str(kit/"src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", USE_HUB_KERNELS="0",
               PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-B", str(kit/TRAINER), "--model", BASE, "--data", str(data),
           "--out", str(out/"defender"), "--log", str(out/"training.json"), "--max-sequence", "5000",
           "--rank", str(c["rank"]), "--lr", str(c["lr"]), "--accumulation", str(c["accumulation"]),
           "--seed", str(c["seed"]), "--train-tokens", str(c["tokens"])]
    with tempfile.TemporaryDirectory(dir=out) as work:
        local = Path(work)/BASE
        local.mkdir(parents=True)
        for name, src in files.items():
            try:
                (local/name).symlink_to(src.resolve())
            except OSError:
                (local/name).hardlink_to(src.resolve())
        # Only forward numeric progress. Template errors may contain private dialogue excerpts.
        with subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                if re.fullmatch(r"step \d+/\d+ loss [\d.]+ \(\d+ tokens/s\)", line.strip()):
                    print(line.strip(), flush=True)
            require(process.wait() == 0, "Official fit failed. Check CUDA, installed dependencies and model files.")


def verify_adapter(folder, rank, expected_params):
    import numpy as np
    from safetensors import safe_open

    config = folder/"adapter_config.json"
    cfg = json.loads(config.read_bytes())
    require(cfg["base_model_name_or_path"] == BASE and cfg["peft_type"] == "LORA"
            and cfg["task_type"] == "CAUSAL_LM" and cfg["r"] == rank and cfg["lora_alpha"] == 2*rank
            and not cfg.get("rank_pattern") and not cfg.get("modules_to_save"), "Unexpected LoRA config")
    weights = folder/"adapter_model.safetensors"
    pairs, count = {}, 0
    with safe_open(weights, framework="np") as tensors:
        for name in tensors.keys():
            match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
            require(match and not {"visual", "language_model", "lm_head", "embed_tokens"}.intersection(name.split(".")),
                    "Unexpected full or multimodal weights")
            base, side = match.groups()
            value = tensors.get_tensor(name)
            require(value.ndim == 2 and value.shape[0 if side == "A" else 1] == rank
                    and value.dtype.kind == "f" and np.isfinite(value).all(), "Invalid LoRA matrix")
            count += value.size
            pairs.setdefault(base, set()).add(side)
    require(0 < count == expected_params and all(v == {"A", "B"} for v in pairs.values()), "Incomplete LoRA")
    return digest(weights), digest(config)


def receipt(out, c, kinds, seeds):
    log = json.loads((out/"training.json").read_bytes())
    steps = math.ceil(c["examples"] / c["accumulation"])
    expected = dict(model=BASE, dialogues=c["examples"], used=c["examples"], too_long=0,
                    kinds=kinds, loss_finite=True, optimizer_steps=steps,
                    **{k: c[k] for k in ("tokens", "target_tokens", "rank", "lr", "accumulation", "seed")})
    require(all(log[k] == v and type(log[k]) is type(v) for k, v in expected.items())
            and log["sequence_tokens"]["max"] == c["max_length"] and log["load"]["fallback"] is False
            and log["load"]["class"] == "Qwen3_5ForCausalLM" and not log["load"]["missing_keys"]
            and type(log["skipped_steps"]) is int and 0 <= log["skipped_steps"] < steps
            and log["loss_by_tenth"] and all(math.isfinite(v) for v in log["loss_by_tenth"]),
            "Trainer log does not match the verified recipe")
    sha, config_sha = verify_adapter(out/"defender", c["rank"], log["trainable_params"])
    return dict(id=c["id"], split="train", seeds=seeds, seed=c["seed"], model_revision=REVISION, epochs=1,
                examples=c["examples"], tokens=c["tokens"], target_tokens=c["target_tokens"],
                source_tokens=c["source_tokens"], rank=c["rank"], lr=c["lr"], grad_accum=c["accumulation"],
                steps=steps, skipped_steps=log["skipped_steps"], train_sha256=c["sha256"],
                adapter_sha256=sha, adapter_config_sha256=config_sha, training_sha256=digest(out/"training.json"),
                counts_sha256=digest(out/"counts.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-dir", type=Path, help="Local pinned Qwen3.5-4B folder. Defaults to the HF cache.")
    parser.add_argument("--check-only", action="store_true", help="Check bundle, kit and optional explicit model without training.")
    args = parser.parse_args(argv)
    kit, out, bundle = (p.resolve() for p in (args.kit, args.out, args.bundle))
    require(not os.path.lexists(args.out) and not out.is_relative_to(kit), "Choose a fresh output outside the kit")
    for name, sha in KIT.items():
        require(hashlib.sha256((kit/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha,
                "Changed official kit file " + name)
    raw, c, kinds, seeds = validate(bundle)
    print(f"{c['id']} verified bundle and kit, {c['examples']} examples, {c['tokens']} planned tokens", flush=True)
    if args.model_dir or not args.check_only:
        files = model_files(args.model_dir)
        print("Verified pinned Qwen3.5-4B snapshot", flush=True)
    if args.check_only:
        return
    out.mkdir(parents=True)
    (out/"counts.json").write_bytes(raw)
    data = bundle/"dialogues.json"
    train(kit, data, out, c, files)
    require(digest(data) == c["sha256"] and (out/"counts.json").read_bytes() == raw, "Training inputs changed")
    result = receipt(out, c, kinds, seeds)
    (out/"run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Verified {result['adapter_sha256']} with {result['skipped_steps']} skipped updates")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, KeyError, TypeError, AttributeError, json.JSONDecodeError, UnicodeError) as exc:
        sys.exit(f"{type(exc).__name__} during fit. Check input files, paths, Python packages and permissions.")
    except ValueError as exc:
        sys.exit(str(exc))
