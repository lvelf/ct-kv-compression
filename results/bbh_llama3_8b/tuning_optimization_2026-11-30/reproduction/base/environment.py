"""Check the previous BBH environment and resolve the pinned Llama snapshot."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from bbh_eval.run_llama_icl import MODEL, MODEL_REV

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
VERSIONS = {
    "transformers": "4.47.1",
    "accelerate": "1.1.1",
    "huggingface-hub": "0.36.0",
    "numpy": "1.26.4",
    "tokenizers": "0.21.4",
    "safetensors": "0.8.0",
}


def packages():
    from importlib.metadata import version

    if sys.version_info[:2] != (3, 10):
        raise SystemExit(f"Python 3.10 required for the pinned study, found {sys.version.split()[0]}")
    for name, expected in VERSIONS.items():
        actual = version(name)
        if actual != expected:
            raise SystemExit(f"{name}: found {actual}, expected {expected}")
    import torch
    if torch.__version__ != "2.4.0+cu121" or torch.version.cuda != "12.1":
        raise SystemExit(f"Expected torch 2.4.0+cu121, found {torch.__version__} (CUDA {torch.version.cuda})")


def gpu():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("An available BF16 CUDA GPU is required. Run nvidia-smi to check the instance.")
    info = torch.cuda.get_device_properties(0)
    print(f"GPU {info.name}; {info.total_memory / 2**30:.1f} GiB; torch {torch.__version__}")
    if not re.search(r"A100[- ]SXM4", info.name, re.I) or info.total_memory < 78 * 2**30 or torch.cuda.device_count() != 1:
        raise SystemExit("This matched-hardware study requires one visible A100-SXM4-80GB; check nvidia-smi or CUDA_VISIBLE_DEVICES.")


def snapshot_complete(path):
    path = Path(path)
    if path.name != MODEL_REV:
        return False
    required = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                "model.safetensors.index.json"]
    if not all((path / file).is_file() for file in required):
        return False
    try:
        shards = set(json.loads((path / required[-1]).read_text())["weight_map"].values())
        if not shards or any(not (path / file).is_file() or (path / file).stat().st_size == 0 for file in shards):
            return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def model_path(download):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

    repo_dir = "models--" + MODEL.replace("/", "--")
    paths = []
    if os.environ.get("BBH_SNAPSHOT"):
        paths.append(Path(os.environ["BBH_SNAPSHOT"]))
    # Hugging Face may have been configured through any of these in prior runs.
    if os.environ.get("HF_HUB_CACHE"):
        paths.append(Path(os.environ["HF_HUB_CACHE"]) / repo_dir / "snapshots" / MODEL_REV)
    for home in [Path(os.environ["HF_HOME"]), Path("/workspace/bbh-model-cache"),
                 Path.home() / ".cache" / "huggingface"]:
        paths.append(home / "hub" / repo_dir / "snapshots" / MODEL_REV)
    for path in paths:
        if snapshot_complete(path):
            return path.resolve()
    kwargs = dict(
        repo_id=MODEL, revision=MODEL_REV,
        allow_patterns=["config.json", "generation_config.json", "tokenizer*.json", "special_tokens_map.json",
                        "model*.safetensors", "model.safetensors.index.json"],
    )
    try:
        path = Path(snapshot_download(**kwargs, local_files_only=True))
        if snapshot_complete(path):
            return path.resolve()
    except LocalEntryNotFoundError:
        pass
    if not download:
        raise SystemExit("The exact model snapshot is not cached. Run bash study.sh access.")
    try:
        path = Path(snapshot_download(**kwargs))
    except HfHubHTTPError as exc:
        if not isinstance(exc, GatedRepoError) and getattr(exc.response, "status_code", None) not in (401, 403):
            raise
        from getpass import getpass
        if not sys.stdin.isatty():
            raise SystemExit("Run bash study.sh access in an interactive terminal or provide HF_TOKEN in your environment.")
        token = getpass("Approved Hugging Face read token (hidden): ").strip()
        path = Path(snapshot_download(**kwargs, token=token))
    if not snapshot_complete(path):
        raise SystemExit("The downloaded pinned snapshot is incomplete. Run bash study.sh access again.")
    return path.resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("packages", "gpu", "access", "path"))
    action = parser.parse_args().action
    if action == "packages":
        packages()
    elif action == "gpu":
        gpu()
    else:
        print(model_path(download=action == "access"))
