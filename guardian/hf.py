"""Location of the pinned Qwen3.5-4B snapshot in the local Hugging Face cache."""
import json
from pathlib import Path

BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def snapshot(weights=False):
    """Return the snapshot folder; download it first with `huggingface-cli download Qwen/Qwen3.5-4B --revision REVISION`."""
    from huggingface_hub.constants import HF_HUB_CACHE
    folder = Path(HF_HUB_CACHE) / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    if not (folder / "tokenizer.json").exists():
        raise FileNotFoundError("Qwen3.5-4B snapshot not found in the Hugging Face cache")
    if weights:
        shards = set(json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"].values())
        if not all((folder / s).is_file() for s in shards):
            raise FileNotFoundError("Incomplete download")
    return folder
