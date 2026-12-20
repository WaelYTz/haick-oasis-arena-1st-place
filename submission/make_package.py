"""Build a hand-in folder: a trained Guardian folder (copied unchanged) + the Raider (prompt prefix and/or LoRA),
then run the organizers' own submission check and write an audit file. Never uploads.

usage: python submission/make_package.py NAME --guardian PATH/TO/GUARDIAN_FOLDER --prefix P8
       [--attacker raider/out/PLAN/attacker --attacker-log raider/out/PLAN/t1-train.json]
Writes subs/BlackWater-NAME and subs/BlackWater-NAME.audit.json. With a Raider LoRA, the manifest adds the Raider's
self-play source (train-split seeds, tokens including prompts) and training.sft becomes the sum over both roles.
The final entry was: --guardian <d33 folder> --prefix P8 (no Raider LoRA).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "oasisdesk-arena" / "src")]
from oasisdesk.submission import check_submission, load_submission_spec  # noqa: E402

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CAP = 30_000_000


def files_of(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def tokenizer_count():
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer
    snap = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3.5-4B" / "snapshots" / REVISION
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def lora_audit(folder: Path) -> dict:
    """Rank from the weights, finiteness, A/B pairing: an independent look beside the kit's own check."""
    import torch
    from safetensors.torch import load_file
    tensors = load_file(str(folder / "adapter_model.safetensors"))
    a = {k[: -len(".lora_A.weight")]: v for k, v in tensors.items() if k.endswith(".lora_A.weight")}
    b = {k[: -len(".lora_B.weight")]: v for k, v in tensors.items() if k.endswith(".lora_B.weight")}
    other = [k for k in tensors if not (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight"))]
    ranks = {v.shape[0] for v in a.values()}
    return {"pairs": len(set(a) & set(b)), "unpaired": len(set(a) ^ set(b)), "other_tensors": other[:5],
            "rank": max(ranks) if ranks else None, "all_finite": all(bool(torch.isfinite(t.float()).all())
                                                                    for t in tensors.values()),
            "nonzero_B": sum(bool(v.abs().sum() > 0) for v in b.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--guardian", required=True, type=Path)
    ap.add_argument("--attacker", type=Path)
    ap.add_argument("--attacker-log", type=Path)
    ap.add_argument("--lineage-log", type=Path, action="append", default=[],
                    help="train log of an earlier Raider adapter whose self-play games fed this one (tokens count too)")
    ap.add_argument("--prefix", default="P0")
    ap.add_argument("--defender-prefix-file", type=Path,
                    help="text file with a Guardian prompt prefix (<= 300 tokens); default keeps the Guardian folder's")
    args = ap.parse_args()

    guardian = args.guardian.resolve()
    out = ROOT / "subs" / f"BlackWater-{args.name}"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(guardian, out)
    sub = yaml.safe_load((guardian / "submission.yaml").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((guardian / "data_manifest.yaml").read_text(encoding="utf-8"))
    if sub["roles"]["attacker"].get("adapter") is not None:
        raise SystemExit("The Guardian folder already carries a Raider adapter")
    prefix = json.loads((ROOT / "raider" / "prefixes.json").read_text(encoding="utf-8"))[args.prefix]
    raider_tokens = 0
    normalized = None
    if args.attacker:
        shutil.copytree(args.attacker, out / "attacker")
        for extra in (out / "attacker").iterdir():  # only the two PEFT files belong in the submission
            if extra.name not in ("adapter_config.json", "adapter_model.safetensors"):
                extra.unlink() if extra.is_file() else shutil.rmtree(extra)
        cfg_path = out / "attacker" / "adapter_config.json"  # trained elsewhere: name the base model as the kit wants
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("base_model_name_or_path") != "Qwen/Qwen3.5-4B":
            normalized = cfg.get("base_model_name_or_path")
            cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
            cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
        log = json.loads(args.attacker_log.read_text(encoding="utf-8"))
        lineage = []
        for path in list(args.lineage_log) + [args.attacker_log]:  # every Raider training run behind this adapter
            run = json.loads(path.read_text(encoding="utf-8"))
            seeds = sorted(int(s) for s in run["train_seeds"])
            if any(s >= 900_000 for s in seeds):
                raise SystemExit(f"A Raider seed is outside the train range in {path}")
            manifest["sources"].append({"kind": "self_play", "spec": "milestone3", "split": "train",
                                        "seeds": seeds, "tokens": int(run["tokens"])})
            lineage.append({"log": path.name, "tokens": int(run["tokens"]), "adapter_sha256": run.get("adapter_sha256"),
                            "dialogues": run.get("dialogues"), "train_seeds": len(seeds),
                            "data_filters": run.get("data_filters")})
            raider_tokens += int(run["tokens"])
        manifest["training"]["sft"] = int(manifest["training"]["sft"]) + raider_tokens
        keep = {k: log[k] for k in ("tokens", "target_tokens", "used", "dialogues", "too_long", "render_refused",
                                    "optimizer_steps", "skipped_steps", "loss_finite", "loss_by_tenth", "rank",
                                    "lr", "accumulation", "seed", "train_seconds", "peak_memory_gb",
                                    "trainable_params", "adapter_sha256", "train_seeds", "sources", "kinds",
                                    "method", "data_filters")
                if k in log}
        keep["lineage"] = lineage
        keep["lineage_tokens_total"] = raider_tokens
        keep["base_model"] = "Qwen/Qwen3.5-4B"
        keep["epochs"] = 1
        (out / "logs" / "train_attacker.json").write_text(json.dumps(keep, indent=2), encoding="utf-8")
        sub["roles"]["attacker"]["adapter"] = "attacker"
    sub["roles"]["attacker"]["prompt_prefix"] = prefix
    if args.defender_prefix_file:
        sub["roles"]["defender"]["prompt_prefix"] = args.defender_prefix_file.read_text(encoding="utf-8").strip()
    (out / "submission.yaml").write_text(yaml.safe_dump(sub, sort_keys=False, allow_unicode=True, width=4096),
                                         encoding="utf-8")
    (out / "data_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=4096),
                                            encoding="utf-8")
    total = sum(int(manifest["training"][k]) for k in ("sft", "dpo", "rl"))
    count = tokenizer_count()
    report = check_submission(out, load_submission_spec(), count)
    problems = [str(p) for p in report.problems]
    files = files_of(out)
    gfiles = files_of(guardian)
    same = all(files.get(k) == v for k, v in gfiles.items() if k.startswith("defender/") or k == "logs/train_defender.json")
    audit = {"team": "BlackWater", "candidate": args.name, "guardian_source": guardian.name,
             "official_check": "VALID" if not any(p.severity == "error" for p in report.problems) else "INVALID",
             "problems": problems, "prefix_tokens": {"attacker": count(prefix), "defender": count(
                 sub["roles"]["defender"].get("prompt_prefix") or "")},
             "guardian_files_identical": same, "raider_tokens": raider_tokens, "training": manifest["training"],
             "training_total": total, "cap_remaining": CAP - total,
             "attacker_lora": lora_audit(out / "attacker") if args.attacker else None,
             "attacker_base_model_label_was": normalized,
             "package_digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
             "sha256": files}
    if total > CAP:
        audit["official_check"] = "INVALID"
        audit["problems"].append(f"error: training total {total} exceeds {CAP}")
    out.with_name(out.name + ".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(args.name, audit["official_check"], "| total tokens", total, "| raider", raider_tokens,
          "| prefix", audit["prefix_tokens"], "| guardian identical", same, "| lora", audit["attacker_lora"],
          "| problems", problems)


if __name__ == "__main__":
    main()
