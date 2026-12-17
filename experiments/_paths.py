"""Repository paths and import setup shared by the experiment scripts.

Every script that imports code from outside its own folder starts with

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from _paths import use
    use("ctkv_accuracy_study", "shared")

`use` makes `context-tuning/` (train.py, data_utils.py) and the named experiment folders importable. They are appended
to `sys.path`, so a script's own folder always wins when two folders hold a module of the same name.
"""
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
REPO = EXPERIMENTS.parent
CT = REPO / "context-tuning"      # upstream CT-KV code, task configs, MetaICL data and the model cache
RESULTS = REPO / "results"        # one folder of outputs per experiment, named like its folder here
GUIDELINES = REPO / "docs" / "experiment_guideline"
KIT = EXPERIMENTS / "bbh_kit"     # frozen BBH evaluation kit (Llama-3-8B-Instruct)


def use(*folders):
    """Append context-tuning/ and experiments/<folder> for each name to sys.path."""
    for path in (CT, *(EXPERIMENTS / f for f in folders)):
        if not path.is_dir():
            raise FileNotFoundError(path)
        if str(path) not in sys.path:
            sys.path.append(str(path))
