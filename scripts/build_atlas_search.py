"""Build a private Kaggle CPU search, or apply its selected policy to our ATLAS copy."""

import argparse
import hashlib
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SEARCH = ROOT / "notebooks/atlas_search"
FLASH_HASH = "d4e01e7595d0be40cad5a9143b2c2d5ff4c35e9e2b6f75f3ae51611586424f67"
ATLAS_HASH = "87b85cb6b3fc55d9e1917e1b655e01471319fdeca16aba5b25e0ab8b3d992f96"
AUDIT = "stupidxie/ntl-e11b-audit-oofs"
TRANSFER = "tbn12321/ntl-stack-oof"
CREDITS = """The Flash feature transforms and fixed pair weights are from
[evereschen](https://www.kaggle.com/code/evereschen/ntl-flash-morphology-gate)
via [maratsaratov v11](https://www.kaggle.com/code/maratsaratov/0-756-line-qwen3-8-27b-flash-morphology-gate).
The adapted vote varies the partner weight, margin and treatment of conflicting evidence.
The pair data comes from c0nn1e, davidpiln, alperen5252525 and lxdlxlxd through
[crtproduction's Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."""

SETUP = """from pathlib import Path
import sys

Path("src/tier1").mkdir(exist_ok=True, parents=True)
for package in ("src", "src/tier1"):
    (Path(package) / "__init__.py").touch()
sys.path.insert(0, str(Path.cwd()))
"""

RUN = """from src.atlas_search import run_search
from src.config import resolve_data_dir

def input_file(filename):
    path, = Path("/kaggle/input").rglob(filename)
    return path

report = run_search(
    resolve_data_dir() / "train.csv",
    input_file("e11b_oof_rows.parquet"),
    input_file("stack_oof.npz"),
    flash_scores,
    flash_neighbors,
    Path.cwd(),
)
"""

APPLY = """if not FAST_COMMIT:
    from src.atlas_policy import apply_policy, partners
    from src.tier1.features import extract_stylometric_features
    from src.tier1.postprocess import discover_families, fit_sibling_evidence

    prior_frame = validate_submission(OUT)
    assert prior_frame.id.tolist() == query_df.id.tolist()
    current = pd.Index(labels).get_indexer(prior_frame.model)
    assert (current >= 0).all()
    texts = query_df.text.fillna("").tolist()
    evidence = None
    if policy["style"]:
        evidence = fit_sibling_evidence(
            extract_stylometric_features(texts),
            extract_stylometric_features(train_df.text.fillna("").tolist()),
            pd.Index(labels).get_indexer(train_df.model),
            discover_families(labels),
            len(labels),
        )
    views = flash_scores(texts) if policy["flash"]["priority"] != "off" else None
    peers = partners(texts, base_lp, current, labels, flash_neighbors)
    revised = apply_policy(base_lp, current, evidence, labels, peers, views, policy)
    print("ATLAS policy changes", int((revised != current).sum()))
    updated = prior_frame.assign(model=np.asarray(labels)[revised])
    staged = Path(OUT).with_suffix(".candidate.parquet")
    updated.to_parquet(staged, index=False)
    assert validate_submission(staged).equals(updated)
    staged.replace(OUT)
"""


def flash_source(path):
    if path is None:
        # Keep the fixed external scorer reproducible if the upstream notebook changes.
        path = SEARCH / "search.ipynb"
    notebook = nbf.read(path, as_version=4)
    (cell,) = [
        c.source for c in notebook.cells if c.cell_type == "code" and "def flash_docs(" in c.source
    ]
    scorer = cell.split("def revise(")[0]
    if hashlib.sha256(scorer.encode()).hexdigest() != FLASH_HASH:
        raise ValueError("Expected the reviewed maratsaratov v11 gate or bundled scorer")
    return scorer


def save(folder, notebook, metadata):
    folder.mkdir(exist_ok=True, parents=True)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbf.validate(notebook)
    nbf.write(notebook, folder / metadata["code_file"])
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(folder)


def build(args):
    scorer = flash_source(args.flash)
    files = ["tier1/features", "tier1/postprocess", "atlas_policy"]
    if args.report is None:
        files += ["config", "validation", "atlas_search"]
    cells = [nbf.v4.new_code_cell(SETUP)]
    for module in files:
        name = f"src/{module}.py"
        cells.append(nbf.v4.new_code_cell(f"%%writefile {name}\n" + (ROOT / name).read_text()))
    cells.append(nbf.v4.new_code_cell(scorer))
    if args.report is None:
        intro = f"""# Name That LLM policy search

Replay public predictions from [stupidxie](https://www.kaggle.com/datasets/{AUDIT})
and check transfer to [tbn12321](https://www.kaggle.com/datasets/{TRANSFER}).
These estimates describe proxy ensembles. The second source cross-fits only its stack combiner.

Reserve fold 4 for a single check of the selected policy. Rank configurations by the mean
balanced accuracy gain across four simulated class mixes and four development folds,
minus a quarter of the standard deviation of those gains. Break ties by fewer stages
and then fewer changed predictions. The first row of trials.csv is the selected configuration.
The prompt bootstrap in report.json keeps repeated passages together.

{CREDITS}"""
        notebook = nbf.v4.new_notebook(
            cells=[nbf.v4.new_markdown_cell(intro), *cells, nbf.v4.new_code_cell(RUN)]
        )
        save(
            SEARCH,
            notebook,
            {
                "id": f"{args.user}/ntl-atlas-policy-search",
                "title": "NTL Atlas Policy Search",
                "code_file": "search.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": False,
                "competition_sources": ["name-that-llm"],
                "dataset_sources": [AUDIT, TRANSFER],
            },
        )
        return

    metadata = json.loads((args.base / "kernel-metadata.json").read_text())
    notebook = nbf.read(args.base / metadata["code_file"], as_version=4)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    if hashlib.sha256(json.dumps(code).encode()).hexdigest() != ATLAS_HASH:
        raise ValueError("Use version 1 of the Lightningv08 reproduction")
    policy = json.loads(args.report.read_text())["chosen"]
    if not policy["order"] and policy["flash"]["priority"] == "off":
        raise ValueError("Identity won. Use the original reproduction.")
    cells.insert(0, nbf.v4.new_markdown_cell("## Selected postprocessing experiment\n\n" + CREDITS))
    cells.append(nbf.v4.new_code_cell("policy = " + repr(policy) + "\n" + APPLY))
    insertion = next(
        i
        for i, c in enumerate(notebook.cells)
        if c.source.startswith("# Verify a real predictions file")
    )
    if notebook.nbformat_minor < 5:
        for cell in cells:
            cell.pop("id", None)
    notebook.cells[insertion:insertion] = cells
    metadata.pop("id_no", None)
    metadata.update(
        id=f"{args.user}/ntl-atlas-policy-candidate",
        title="NTL Atlas Policy Candidate",
        is_private=True,
        enable_internet=False,
        code_file="candidate.ipynb",
    )
    save(ROOT / "notebooks/atlas_candidate", notebook, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="desmond6101")
    parser.add_argument("--flash", type=Path, help="Original maratsaratov v11 notebook")
    parser.add_argument("--report", type=Path, help="Build a candidate using this search report")
    parser.add_argument("--base", type=Path, help="Directory of the private ATLAS reproduction")
    options = parser.parse_args()
    if bool(options.report) != bool(options.base):
        parser.error("Provide both --report and --base for a candidate, or neither for search")
    build(options)
