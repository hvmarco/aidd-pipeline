---
name: moa-report
description: Produce a mechanism-of-action report for one drug against one or more variants of a human target — fetch the structure, introduce the variant, look up the priors, co-fold the ligand with Boltz-2, and render an HTML report. Use when asked how a variant changes a specific drug's binding, whether a variant explains a drug response or resistance, or for a per-compound-per-variant report. This is the main clinical workflow.
---

# Mechanism-of-action report

One drug, one or more variants, one HTML report per pair. This is what the pipeline is for
day to day.

## What actually happens

Five steps, of which **exactly one needs a GPU**:

1. Fetch the protein structure — `fetch_pdb` from RCSB by PDB ID, or
   `_fetch_alphafold_pdb` from the AlphaFold database when there is no human crystal
   (UGT1A1 takes this path). CPU.
2. Introduce the variant with PDBFixer. CPU. Note this leaves the backbone unchanged, so
   pocket Cα-RMSD comes out at 0.000 Å — the signal is in the sidechain-level interaction
   fingerprint diff, not in the RMSD.
3. Look up the three priors. CPU, network. See the `interpret-variant` skill for how to
   read them.
4. **Co-fold the ligand with Boltz-2. This is the GPU step.** ~2 minutes per pair on an
   A100.
5. Render the HTML report. CPU.

There is **no gnina and no ColabFold** anywhere in this path. Do not provision for them.

## Before running

- **Verify the wild-type residue at the position** before mutating. `aidd.inputs.assert_wt_residue`
  exists for this. Famous co-crystals are a trap: PDB 6OIM *is* the KRAS G12C structure, so
  "mutating" G12C into it is a no-op that silently passes review. Check the (PDB ID, chain,
  position, expected residue) tuple first.
- **Check the cache.** `data/derived/<target>/moa_reports/` and
  `data/derived/<target>/boltz/per_compound/<compound>/` may already hold the answer. Every
  stage short-circuits on cached output — look before spending GPU time.
- **Tell the user the runtime** before starting, per `CLAUDE.md`.

## Running it

`_run_target_moa` in `notebooks/_build_99_screen_library.py` is the reference
implementation, used with `RUN_MODE = "moa"`. For a research run, call the underlying
functions directly rather than driving the notebook — `CLAUDE.md` § *Two modes* explains
why.

Notebook `09_moa_small_n.ipynb` teaches the same logic with stub affinity scores, so it
runs with no GPU at all. Point a user there to learn the method; do not use it for a real
answer.

## The GPU step, and how to avoid it

Boltz-2 needs CUDA and a ~5 GB checkpoint — it will not run on a laptop. Options:

- **Colab** with a GPU runtime. A100 for targets over ~500 residues; DPYD (~1025 aa) hits
  CUDA OOM on a T4's 16 GB. The helper degrades gracefully: a failed pair gets
  `error = "boltz_oom"` in `moa_reports/summary.csv` and a priors-only HTML report, and the
  remaining pairs continue.
- **A hosted endpoint** (NVIDIA NIM) which would remove the GPU requirement entirely. This
  is **documented but not implemented** — see `_planning/LOCAL_FIRST_PLAN.md`. Do not
  assume it works; it has never been called.

If no GPU is available, run steps 1-3 and 5 and produce a priors-only report. That is a
real, useful output — say clearly that the binding prediction is absent.

## Reading the affinity — get this right

`affinity_pred_value` is **log10(IC50) in µM. LOWER means stronger binding.**

Flip the sign before any ranking, ROC-AUC, Spearman or enrichment calculation. Getting this
wrong yields `1 − real_AUC` and makes a working model look broken. This has bitten the
project before.

**Boltz-2 does not model covalent bond formation.** For sotorasib against KRAS G12C it
predicted the variant binding ~2× tighter than wild type (−0.892 vs −0.618 log10 IC50 µM).
The *direction* is right — the pocket geometry at the G12C site is genuinely preferred —
but the true selectivity of a covalent inhibitor is effectively infinite in vitro, so the
prediction understates it enormously. Report this as "pocket preference exists, in the
right direction", never as "the model captured covalent selectivity".

## Reporting

State what was predicted and what was not. Every number is a prediction awaiting
experimental confirmation. The pipeline does not predict catalytic rate, patient outcome,
or off-target binding — `README.md` § *Scope* has the full boundary.

Full context in `RUNBOOK.md` § Task B.
