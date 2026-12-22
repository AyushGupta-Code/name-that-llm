"""Build a self-contained Kaggle CPU experiment for reader and specialist comparisons."""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "stupidxie/ntl-e11b-audit-oofs": "e11b out-of-fold anchor, Kimi and likelihood features",
    "tbn12321/ntl-stack-oof": "transfer check, out-of-fold combiner only",
    "siddhantrajhans/name-that-llm-pipeline-code": "Qwen reader scores",
    "amanatar/ntl-pb115-depth512-and-multifamily-oof-bank": "PB115 and diverse classifiers",
    "harshitakumari256/ntl-atlas-bundle": "ATLAS conditional log likelihoods",
    "tongyuexiao/ntl-gemini-flash-37-38-collection": "matched Flash compilation and contributor credits",
    "c0nn1e/ntl-gemini-37-38-flash-matched-pairs": "Flash generations",
}

INTRO = """# Name That LLM reader comparison

Compare complementary evidence on the two leading labels for each passage.
Each fold holds out complete prompts. The e11b archive supplies multiple simulations
per prompt. Each draw uses the same split. Rotate all five outer folds. Rank on each remaining four by the mean gain
minus 0.25 times its standard deviation across 16 fold and simulation combinations.
The earlier study already evaluated some of these prompts. This is a model selection study on cached scores.
The bootstrap samples prompts and retains every draw of a sampled prompt together.

The second ensemble is a transfer check. Its author reports optimistic validation.
The equal-weight blend illustrates error overlap. The two archives contain official
training predictions and cannot be used directly on hidden passages.

## Data and attribution

Derived Flash and PB115 research uses CC BY-SA 4.0 sources. Consult each linked dataset
for the authors, provenance and license of each component.
"""
SETUP = """from pathlib import Path
import sys

Path("src/tier1").mkdir(exist_ok=True, parents=True)
for package in ("src", "src/tier1"):
    (Path(package) / "__init__.py").touch()
sys.path.insert(0, str(Path.cwd()))
"""
RUN = """from src.config import resolve_data_dir
from src.reader_search import run

def files(name):
    if name == "train.csv":
        return resolve_data_dir() / name
    path, = Path("/kaggle/input").rglob(name)
    return path

report = run(files, Path.cwd())
"""


def build():
    folder = ROOT / "notebooks/reader_search"
    folder.mkdir(parents=True, exist_ok=True)
    attribution = "\n".join(
        f"- [{name}](https://www.kaggle.com/datasets/{name}) supplies {role}."
        for name, role in SOURCES.items()
    )
    cells = [nbf.v4.new_markdown_cell(INTRO + "\n" + attribution), nbf.v4.new_code_cell(SETUP)]
    for module in (
        "config",
        "validation",
        "tier1/features",
        "tier1/postprocess",
        "atlas_policy",
        "atlas_search",
        "reader_search",
    ):
        path = f"src/{module}.py"
        cells.append(nbf.v4.new_code_cell(f"%%writefile {path}\n" + (ROOT / path).read_text()))
    cells.append(nbf.v4.new_code_cell(RUN))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "language": "python", "display_name": "Python 3"}
    nbf.validate(nb)
    nbf.write(nb, folder / "search.ipynb")
    metadata = {
        "id": "desmond6101/ntl-reader-evidence-search",
        "title": "NTL Reader Evidence Search",
        "code_file": "search.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_internet": False,
        "enable_gpu": False,
        "enable_tpu": False,
        "competition_sources": ["name-that-llm"],
        "dataset_sources": list(SOURCES),
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    build()
