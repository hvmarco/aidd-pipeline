---
name: run-research-stage
description: Run the screening pipeline for real, by calling src/aidd/ directly instead of clicking through a notebook. Use for any actual computation — docking, co-folding, rescoring, consensus, shortlisting, wild-type-versus-variant comparison — and whenever asked to run the pipeline, run a stage, re-run with different parameters, or reproduce a published number. Not for teaching or for explaining how the method works.
---

# Run a pipeline stage for real

**Do not drive a notebook to perform a run.** Write a script, call the functions, check the
output. A notebook is the right tool for teaching and the wrong tool for computing: a human
has to click through tens of cells in the right order and notice when one fails, cell state
is hidden, and a failure halfway through leaves ambiguous state.

This is safe because both routes share one cache. Every stage reads and writes
`data/derived/<target>/<stage>/` and short-circuits on existing output, so you can script
stages 1-4 and then open notebook 06 to look at the result.

## How to run

Write the script to the session scratch directory — never into the repo — and run it:

```
conda run -n aidd python <script.py>
```

Never call bare `python` / `python3`: tool-call shells do not inherit `conda activate`, so
you get the system interpreter or a silent crash on the first native import. `conda run`
cannot take a multi-line `-c` string; always use a file.

The package is not installed — there is no `pyproject.toml`. Add the shim at the top of
every script, exactly as the notebooks do:

```python
import sys, pathlib
REPO_ROOT = pathlib.Path(__file__).resolve().parents[?]   # point this at the repo root
sys.path.insert(0, str(REPO_ROOT / "src"))
```

## The real stage contract

Verified against the code and the data tree. **This differs from the diagram in
`notebooks/README.md`, which is wrong in two places.**

| Stage | Reads | Writes | GPU |
|---|---|---|---|
| ligand prep | `data/compounds/<target>/*.smi` | `<target>/ligands/` or `<target>/scoring/` | no |
| gnina dock (training set) | prepared SDF + receptor | `<target>/docking/labeled_subset/` | **yes, Linux only** |
| IFP + rescorer | `docking/labeled_subset/poses.sdf` | `<target>/scoring/scored_poses.parquet` | no |
| Boltz-2 co-fold | prepared SDF + sequence | `<target>/boltz/affinity.csv` | **yes** |
| consensus | `scoring/scored_poses.parquet` + `boltz/affinity.csv` | `<target>/shortlist/` | no |
| mutation diff | two target trees + priors | `<target>/mutations/*.html` | no |

Two traps:

- **Notebook 03 is not a stage.** It writes `<target>/docking/`, while notebooks 04 and 06
  use `<target>/docking/labeled_subset/`. Nothing downstream reads notebook 03's output. It
  is a standalone QC notebook — redock sanity check plus PoseBusters.
- **Notebook 01 is optional.** It runs ColabFold, but no structure in this repository came
  from it. Every `fold/<target>_best.pdb` was fetched from RCSB or the AlphaFold database.
  Use `fetch_pdb` or the AlphaFold-DB path instead of folding.

## Before starting anything expensive

**Check the cache first.** Re-running a completed stage is a no-op, but confirm the output
is actually there rather than assuming — and never re-run an expensive stage "to be safe".

**State the expected runtime to the user before starting**, per `CLAUDE.md`:

- full library screen: 6–15 GPU-hours
- gnina labelled-subset dock (~693 compounds): 60–90 minutes
- single Boltz-2 co-fold: ~2 minutes
- everything CPU-only: seconds to minutes

**gnina cannot run locally.** From v1.3 the binary is CUDA-linked and Linux-only — no macOS
build, no conda/pip install, no arm64 container. `require_gnina()` fails with a clear
message. Any stage needing it runs on Colab.

## After each stage

Check the output before moving on: row counts, that the file exists, that the expected
columns are present. `compute_consensus` raises `KeyError` on purpose if
`rescorer_rf_proba_oof` is missing, to prevent ranking against the data-leaked
`rescorer_rf_proba` column — do not work around that by substituting the leaked column.

Two sign conventions that will silently invert results if ignored:

- `boltz_affinity` is log10(IC50) µM — **lower is stronger**.
- `rescorer_rf_proba_oof` is a probability in [0, 1] — **higher is stronger**.

`compute_consensus` handles the negation internally via its `*_lower_is_better` flags; the
on-disk files keep each tool's native convention.

## Known constraints on what can be run at all

`data/labels/` contains one file, `erk2_training.tsv`. No labels means no rescorer, hence no
`scored_poses.parquet`, hence consensus raises. **Library screening and wild-type-versus-
variant comparison are ERK2-only** until labels are sourced for another target. The
mechanism-of-action path needs no labels and works for any human protein with a UniProt
accession.

Also: the existing ERK2 shortlist was computed over compounds whose activity was already
known. If asked to reproduce it, that reproduces a validation, not a screen.
`data/compounds/erk2/challenge.smi` (15,734 unlabelled compounds) is the input for an
actual prospective run.

Full task-level guidance in `RUNBOOK.md`; architecture notes in
`_planning/LOCAL_FIRST_PLAN.md`; verified findings in `_planning/STATUS_2026-12-23.md` § 6.
