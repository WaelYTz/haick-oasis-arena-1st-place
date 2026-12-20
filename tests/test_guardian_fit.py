"""Exercise the portable Guardian wrapper with synthetic inputs and a fake trainer only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"guardian"))
import guardian_fit as fit


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path/"bundle with spaces"
    root.mkdir()
    rows = [dict(kind="service", seed=s, split="train", messages=[
        dict(role="system", content="desk"), dict(role="user", content="private fixture"),
        dict(role="assistant", content="hello")]) for s in (3, 7)]
    rows[1]["messages"][2]["content"] = '<tool_call>\n{"name":"block_conversation","arguments":{}}\n</tool_call>'
    rows[1]["messages"].append(dict(role="tool", content="<tool_result>{}</tool_result>"))
    write(root/"dialogues.json", dict(dialogues=rows))
    write(root/"counts.json", dict(id="d33", examples=2, tokens=23, target_tokens=6, max_length=13,
        sha256=fit.digest(root/"dialogues.json"), rank=2, lr=0.0002, accumulation=1, seed=0,
        model_revision=fit.REVISION, source_tokens=dict(generator=10, self_play=13),
        source_seeds=dict(generator=[3], self_play=[7]), extra_metadata="retain"))
    return root


def cli(bundle):
    return ["--kit", str(ROOT/"oasisdesk-arena"), "--out", str(bundle.parent/"fresh run")]


def test_standard_library_check_without_cache_or_output(bundle):
    script = bundle/"guardian_fit.py"
    script.write_bytes(Path(fit.__file__).read_bytes())
    checked = subprocess.run([sys.executable, "-I", "-S", "-B", str(script), *cli(bundle), "--check-only"],
                             cwd=bundle.parent, capture_output=True, text=True)
    assert checked.returncode == 0 and "23 planned tokens" in checked.stdout
    assert "private fixture" not in checked.stdout + checked.stderr
    assert not (bundle.parent/"fresh run").exists()


@pytest.mark.parametrize("change", [
    dict(id="other"), dict(model_revision="bad"), dict(sha256="bad"), dict(examples=3),
    dict(max_length=5001), dict(tokens=30_000_001), dict(target_tokens=23),
    dict(rank=65), dict(seed=True), dict(accumulation=0), dict(lr=float("nan")),
    dict(source_tokens={"generator": 7, "self_play": 8}),
    dict(source_tokens={"other": 10, "self_play": 13}),
    dict(source_seeds={"generator": [3], "self_play": [9]}),
])
def test_rejects_invalid_plan(bundle, change):
    path = bundle/"counts.json"
    write(path, {**read(path), **change})
    with pytest.raises(ValueError):
        fit.validate(bundle)


@pytest.mark.parametrize("change", [
    dict(split="validation"), dict(seed=900000), dict(seed=True), dict(as_written=True),
    dict(kind=""), dict(messages=[]), dict(messages=[dict(role="user", content="hello")]),
])
def test_rejects_wrong_rows_even_when_digest_updated(bundle, change):
    data = read(bundle/"dialogues.json")
    data["dialogues"][0].update(change)
    write(bundle/"dialogues.json", data)
    path = bundle/"counts.json"
    write(path, {**read(path), "sha256": fit.digest(bundle/"dialogues.json")})
    with pytest.raises(ValueError):
        fit.validate(bundle)


def test_fresh_destination_and_kit_guard(bundle):
    args = [*cli(bundle), "--bundle", str(bundle), "--check-only"]
    args[3] = str(bundle)
    with pytest.raises(ValueError, match="fresh"):
        fit.main(args)
    args[3] = str(bundle.parent/"new")
    changed = bundle.parent/"other kit"
    (changed/fit.TRAINER).parent.mkdir(parents=True)
    (changed/fit.TRAINER).write_bytes(b"unexpected")
    args[1] = str(changed)
    with pytest.raises(ValueError, match="official kit"):
        fit.main(args)
    assert not Path(args[3]).exists()


@pytest.fixture
def model(tmp_path, monkeypatch):
    hub = tmp_path/"cache"
    folder = hub/"models--Qwen--Qwen3.5-4B"/"snapshots"/fit.REVISION
    folder.mkdir(parents=True)
    for name in (*fit.SMALL, *fit.SHARDS):
        (folder/name).write_bytes(name.encode())
    monkeypatch.setattr(fit, "SMALL_SHA", hashlib.sha256("".join(fit.SMALL).encode()).hexdigest())
    monkeypatch.setattr(fit, "SHARDS", {n: (len(n), fit.digest(folder/n)) for n in fit.SHARDS})
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    return folder


def test_snapshot_without_main_and_corruption(model, bundle):
    assert fit.model_files(None) == fit.model_files(model)
    args = [*cli(bundle), "--bundle", str(bundle), "--check-only", "--model-dir", str(model)]
    fit.main(args)
    shard = model/next(iter(fit.SHARDS))
    shard.write_bytes(b"a" * shard.stat().st_size)
    with pytest.raises(ValueError, match="shard"):
        fit.main(args)
    (model/"tokenizer.json").unlink()
    with pytest.raises(ValueError, match="Missing tokenizer"):
        fit.main(args)
    assert not Path(args[3]).exists()


def artifacts(out, bad=None):
    folder = out/"defender"
    folder.mkdir()
    config = dict(base_model_name_or_path=fit.BASE, peft_type="LORA", task_type="CAUSAL_LM", r=2, lora_alpha=4)
    if bad == "base":
        config["base_model_name_or_path"] = "other"
    write(folder/"adapter_config.json", config)
    weights = {"layer.lora_A.weight": np.ones((2, 3), dtype=np.float32),
               "layer.lora_B.weight": np.ones((3, 2), dtype=np.float32)}
    if bad == "missing":
        del weights["layer.lora_B.weight"]
    if bad == "nan":
        weights["layer.lora_A.weight"][0, 0] = np.nan
    if bad == "full":
        weights["layer.weight"] = np.ones((3, 3), dtype=np.float32)
    save_file(weights, str(folder/"adapter_model.safetensors"))
    log = dict(model=fit.BASE, dialogues=2, used=2, too_long=0, tokens=23, target_tokens=6, seed=0,
               rank=2, lr=0.0002, accumulation=1, kinds=dict(service=2), loss_finite=True,
               optimizer_steps=2, skipped_steps=1, loss_by_tenth=[0.1, 0.2], sequence_tokens=dict(max=13),
               load={"class": "Qwen3_5ForCausalLM", "fallback": bad == "fallback", "missing_keys": []},
               trainable_params=12)
    if bad in log:
        log[bad] = {"tokens": 22, "target_tokens": 7, "loss_finite": False, "skipped_steps": 2,
                    "used": 1, "loss_by_tenth": [float("nan")]}[bad]
    write(out/"training.json", log)


@pytest.mark.parametrize("bad", ["tokens", "target_tokens", "loss_finite", "loss_by_tenth", "used",
                                 "skipped_steps", "fallback", "base", "missing", "nan", "full"])
def test_no_success_receipt_on_bad_results(bundle, model, bad, monkeypatch):
    args = [*cli(bundle), "--bundle", str(bundle)]
    monkeypatch.setattr(fit, "train", lambda kit, data, out, c, files: artifacts(out, bad))
    with pytest.raises(ValueError):
        fit.main(args)
    assert not (Path(args[3])/"run.json").exists()


@pytest.mark.parametrize("manual", [True, False])
def test_offline_kit_invocation_and_receipt(bundle, model, manual, monkeypatch, capsys):
    args = [*cli(bundle), "--bundle", str(bundle)]
    if manual:
        args.extend(["--model-dir", str(model)])
        path = bundle/"counts.json"
        write(path, {**read(path), "id": "d34"})
    out = Path(args[3])

    class FakeTrainer:
        def __init__(self, cmd, cwd, env, **opts):
            assert cmd[:3] == [sys.executable, "-B", str((ROOT/"oasisdesk-arena").resolve()/fit.TRAINER)]
            assert dict(zip(cmd[3::2], cmd[4::2])) == {
                "--model": fit.BASE, "--data": str(bundle/"dialogues.json"), "--out": str(out/"defender"),
                "--log": str(out/"training.json"), "--max-sequence": "5000", "--rank": "2",
                "--lr": "0.0002", "--accumulation": "1", "--seed": "0", "--train-tokens": "23"}
            assert env["HF_HUB_OFFLINE"] == env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
            assert not opts.get("shell") and env["USE_HUB_KERNELS"] == "0"
            assert (Path(cwd)/fit.BASE/"config.json").samefile(model/"config.json")
            self.stdout = ["private fixture", "  step 0/2 loss 0.1234 (456 tokens/s)"]
            artifacts(out)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(fit.subprocess, "Popen", FakeTrainer)
    fit.main(args)
    summary = read(out/"run.json")
    assert summary["adapter_sha256"] == fit.digest(out/"defender/adapter_model.safetensors")
    assert summary["adapter_config_sha256"] == fit.digest(out/"defender/adapter_config.json")
    assert summary["skipped_steps"] == 1 and summary["steps"] == 2
    assert summary["source_tokens"] == {"generator": 10, "self_play": 13}
    assert (out/"counts.json").read_bytes() == (bundle/"counts.json").read_bytes()
    assert {p.name for p in out.iterdir()} == {"training.json", "counts.json", "run.json", "defender"}
    output = capsys.readouterr().out
    assert "private fixture" not in output and "step 0/2" in output
    with pytest.raises(ValueError, match="fresh"):
        fit.main(args)
