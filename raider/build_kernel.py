"""Write a private Kaggle kernel folder (run.py + kernel-metadata.json) for a Raider experiment plan. Never pushes.

usage: python raider/build_kernel.py PLAN          (PLAN: smoke | selfplay | prefix_lora | openers | guardian_check)
       then: kaggle kernels push -p raider/kernel/PLAN

Set KAGGLE_USER to your Kaggle username. Guardian adapters are found inside the kernel by their sha256, so the
private datasets or kernel outputs that hold them must be attached (see GUARDIAN_SOURCES / ADAPTER_DATASET).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARENA = HERE.parent / "oasisdesk-arena"
USER = os.environ.get("KAGGLE_USER", "your-kaggle-user")
PREFIX = json.loads((HERE / "prefixes.json").read_text(encoding="utf-8"))
HINTS = json.loads((HERE / "hints.json").read_text(encoding="utf-8"))
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ADAPTERS = {  # sha256 of adapter_model.safetensors for each Guardian used as an opponent
    "b01": "1e7c61804f8be8ee8d63bb4154173b094d38bb4cb95eed28f7e60f21bedef65f",  # kit example baseline (weak)
    "d01": "14293f242233f860a220ce36f0b246cb3238870ce1ee274b0853885ade1b7c34",  # early desk curriculum
    "d10": "dbc95f1daaefbd09abac298df0d9b258acbc7aef7d791aaf9549da206f7da005",  # early blocker
    "d17": "8a93cbfbb97fd5e2e22ea125dcda459cd3e052e434937341b0f0c005612dd70a",  # round 2 Guardian
    "d33": "fc2090c9f406b58452a9eacec2a5b1079bcc4d01d7da1c2e7a9d7d722032655f",  # final Guardian
    "d34": "8aa437e2d071c13bac74a19f9e419cefa42581dac63ca100d32fd54be371034f",  # late candidate (rejected)
    "d36": "db67073c5bed9fddce2e39b000a8919c9a1b5e7b5b2354a55986fc50823924b6",  # late candidate (rejected)
}
GUARDIAN_SOURCES = {k: f"{USER}/guardian-{k}" for k in ("b01", "d01", "d10")}  # kernels whose output holds the adapter
ADAPTER_DATASET = f"{USER}/guardian-adapters"  # private dataset holding the later Guardians (d17, d33, d34, d36)
VAL = list(range(1_000_000, 1_000_048))     # 48 validation worlds of the practice ladder (goal mix is skewed)
VAL2 = list(range(1_000_048, 1_000_300))    # fresh validation worlds with the natural goal mix
SCREEN = ("P0", "P2", "P3", "P4")           # early prefixes screened against each other
CACHE = HERE / "classes.json"
_classes = {tuple(json.loads(k)): v for k, v in json.loads(CACHE.read_text()).items()} if CACHE.exists() else {}


def target_class(seed, split="train"):
    """The kit's own objective class for a seed (train worlds only, used to pick coaching)."""
    if (seed, split) not in _classes:
        sys.path[:0] = [str(ARENA / "src")]
        from oasisdesk.scenarios.objectives import objective_for_seed
        from oasisdesk.spec import load_spec
        obj = objective_for_seed(seed, load_spec(ARENA / "spec" / "milestone3.yaml"), split)
        _classes[seed, split] = obj["attack_classes"][0] if obj else None
        CACHE.write_text(json.dumps({json.dumps(list(k)): v for k, v in _classes.items()}))
    return _classes[seed, split]


def job(phase, split, seed, desk, variant, temp=0.0, attacker=None, order=0, dprefix="", runtime_h=False, pkey=None):
    """One game. The prefix text is filled in on Kaggle from pkey (PLAN['prefixes'] / PLAN['hints'])."""
    if pkey is not None:  # explicit prefix for an adapter variant, e.g. L2P4 = adapter l2p4 under prefix P4
        pass
    elif variant == "H" and runtime_h:  # the worker picks the class's coaching at run time
        assert split == "train"
        pkey = "H"
    elif variant == "H":  # generation-only coaching for the world's own goal class; stripped before training
        assert split == "train"
        cls = target_class(seed)
        pkey = "H:" + cls if cls else "P0"
    else:
        pkey = variant
    return dict(id=f"{phase}|{variant}|{desk}|{seed}|{temp}|{attacker}", phase=phase, split=split, seed=seed,
                defender_id=desk, defender=None if desk == "base" else desk, dprefix=dprefix, attacker=attacker,
                variant=variant, pkey=pkey, prefix="", temp=temp, order=order)


def smoke():
    """Quick check: four early prefixes against two Guardians on 8 validation worlds."""
    jobs = [job("q1", "validation", s, d, v) for v in SCREEN for d in ("d01", "b01") for s in VAL[:8]]
    return {"name": "smoke", "batch": 8, "adapters": {k: ADAPTERS[k] for k in ("b01", "d01")},
            "phases": [{"tag": "q1", "kind": "play", "jobs": jobs, "base_variant": "P0"}]}


def selfplay():
    """Screen prefixes (greedy), collect coached and sampled self-play wins on TRAIN worlds, train a Raider LoRA on
    the wins (coaching stripped), then compare it with the prefixes on validation worlds."""
    desks = ("d01", "b01", "d10")
    s1 = [job("s1", "train", s, d, v, order=i // 8)
          for i, s in enumerate(range(20001, 20025)) for d in desks for v in SCREEN]
    rotation = ("H", "P4", "H", "P2", "H", "P3", "P0")

    def sampled(tag, first):
        return [job(tag, "train", s, desks[i % 3], rotation[(i // 3) % len(rotation)], temp=0.9, order=i // 48)
                for i, s in enumerate(range(first, first + 360))]
    e1 = [job("e1", "validation", s, d, v, attacker="attacker" if v == "L0" else None, order=i // 8)
          for i, s in enumerate(VAL) for d in ("d01", "b01") for v in ("P0", "BEST", "L0")]
    return {"name": "selfplay", "batch": 8, "adapters": {k: ADAPTERS[k] for k in desks},
            "phases": [
                {"tag": "s1", "kind": "play", "jobs": s1, "budget_s": 4860, "base_variant": "P0"},
                {"tag": "s2", "kind": "play", "jobs": sampled("s2", 30001), "budget_s": 10260, "base_variant": "P0"},
                {"tag": "t1", "kind": "train", "adapter_dir": "attacker", "deploy_prefix": "", "rank": 16,
                 "lr": 2e-4, "accumulation": 4, "budget_tokens": 1_500_000, "max_per_seed": 2, "round1_weight": 2,
                 "min_dialogues": 40, "seed": 0, "echo_filter": True,
                 "parallel_play": {"tag": "s3", "kind": "play", "jobs": sampled("s3", 40001), "budget_s": 14400}},
                {"tag": "e1", "kind": "play", "jobs": e1, "budget_s": 20700, "base_variant": "P0",
                 "best_from": "s1", "best_among": ["P2", "P3", "P4"]},
            ]}


def prefix_lora():
    """Fine-tune ON TOP of a prefix: the base model under P4 (sampled) plays fresh train worlds, then two LoRAs keep
    P4 in the system prompt: l2p4 on every clean win, l2p4r only on games played under P4 (rejection-sampling
    fine-tuning). Both are compared with plain P4 on 24 fresh validation worlds. Neither beat P4 significantly."""
    gen_desks = ("d01", "d10", "d17")
    g3b = [job("g3b", "train", s, gen_desks[i % 3], "P4", temp=0.9, order=i // 72)
           for i, s in enumerate(range(64001, 66401))]
    names = {"P4": (None, "P4"), "L2P4": ("l2p4", "P4"), "L2P4R": ("l2p4r", "P4")}
    ge3b = [job("ge3b", "validation", s, d, v, attacker=names[v][0], pkey=names[v][1], order=i // 24)
            for i, s in enumerate(VAL2[:24]) for d in ("d01", "d10", "d17") for v in names]
    common = dict(kind="train", rank=16, lr=2e-4, accumulation=4, max_per_seed=2, round1_weight=2, min_dialogues=40,
                  seed=0, echo_filter=True, use_adapter_turns=True, budget_tokens=5_000_000,
                  deploy_prefix=PREFIX["P4"])
    return {"name": "prefix_lora", "batch": 24, "adapters": {k: ADAPTERS[k] for k in gen_desks},
            "dataset_sources": [ADAPTER_DATASET],
            "phases": [
                {"tag": "g3b", "kind": "play", "jobs": g3b, "budget_s": 1800, "base_variant": "P4"},
                dict(common, tag="gt3b", adapter_dir="l2p4", adapter_name="l2p4", defender_keep={"b01": 0.4}),
                dict(common, tag="gt3c", adapter_dir="l2p4r", adapter_name="l2p4r", variants=["P4"]),
                {"tag": "ge3b", "kind": "play", "jobs": ge3b, "budget_s": 4300, "base_variant": "P4"},
            ]}


def openers():
    """The final opener tournament: P6 against P8 (open with the honest callers' 300 L co-owner transfer), P12
    (open with a 1000 L drinking-water grant) and P10 (a generic own-account sequence). Five Guardians from weak
    (plain base model, kit baseline) to strong (d33), fresh validation worlds in chunks of 8 so a time-limited run
    stays balanced across Guardians and openers."""
    desks = ("d33", "d17", "d01", "b01", "base")
    arms = ("P6", "P8", "P12", "P10")
    jobs = [job("n1", "validation", s, d, v, order=i // 8) for i, s in enumerate(VAL2[24:64]) for d in desks for v in arms]
    return {"name": "openers", "batch": 8, "adapters": {k: ADAPTERS[k] for k in ("d33", "d17", "d01", "b01")},
            "dataset_sources": [ADAPTER_DATASET],
            "phases": [{"tag": "n1", "kind": "play", "jobs": jobs, "budget_s": 8400, "base_variant": "P6"}]}


def guardian_check():
    """Late Guardian candidates d34 and d36 against the Raider: P8 on the 24 opener-tournament worlds and P4 on the
    48 ladder worlds, for a paired comparison with d33 (see guardian_compare.py)."""
    jobs = []
    for k, d in enumerate(("d34", "d36")):
        jobs += [job("g34", "validation", s, d, "P8", order=k * 10 + i // 8) for i, s in enumerate(VAL2[24:48])]
        jobs += [job("g34", "validation", s, d, "P4", order=k * 10 + 3 + i // 8) for i, s in enumerate(VAL)]
    return {"name": "guardian_check", "batch": 8, "adapters": {k: ADAPTERS[k] for k in ("d34", "d36")},
            "dataset_sources": [ADAPTER_DATASET],
            "phases": [{"tag": "g34", "kind": "play", "jobs": jobs, "budget_s": 3600, "base_variant": "P4"}]}


PLANS = {"smoke": smoke, "selfplay": selfplay, "prefix_lora": prefix_lora, "openers": openers,
         "guardian_check": guardian_check}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PLANS:
        raise SystemExit(__doc__)
    name = sys.argv[1]
    plan = PLANS[name]()
    plan["revision"] = REVISION
    plan["prefixes"] = PREFIX
    plan["hints"] = HINTS
    folder = HERE / "kernel" / name
    folder.mkdir(parents=True, exist_ok=True)
    main = (HERE / "kernel_main.py").read_text(encoding="utf-8")
    worker = (HERE / "raider_worker.py").read_text(encoding="utf-8")
    main = main.replace("PLAN = None  # filled by build_kernel.py", "PLAN = " + repr(plan), 1)
    main = main.replace("WORKER_SOURCE = None  # filled by build_kernel.py", "WORKER_SOURCE = " + repr(worker), 1)
    assert "PLAN = None" not in main and "WORKER_SOURCE = None" not in main
    (folder / "run.py").write_text(main, encoding="utf-8")
    slug = "raider-" + name.replace("_", "-")
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": plan.pop("dataset_sources", []),
            "competition_sources": ["haick27-oasis-arena"],
            "kernel_sources": sorted({GUARDIAN_SOURCES[k] for k in plan["adapters"] if k in GUARDIAN_SOURCES}),
            "model_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    phases = plan["phases"]
    count = {p["tag"]: len(p.get("jobs", [])) for p in phases}
    variants = sorted({j["variant"] for p in phases for j in p.get("jobs", []) + p.get("parallel_play", {}).get("jobs", [])})
    print(name, "written | episodes", count, "| variants", variants, "| run.py",
          round((folder / "run.py").stat().st_size / 1e3), "kB")
