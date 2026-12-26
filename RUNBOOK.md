# Runbook — what to run, for which question

This is the practical guide: you have a question, this tells you what has to run to answer
it. It is written for the person doing the work and for the Claude agent helping them.

For *how the method works*, read the notebooks — they teach. For *what to run right now*,
read this.

> **The short version.** Tell the agent the clinical question, not which notebook to open.
> Most questions need two or three stages, not the whole chain. Two of the eleven notebooks
> are not pipeline stages at all.

---

## 1 — First, know what you have

After cloning this repository you have **inputs only**. Every computed result is excluded
from git by design (`data/derived/**` in `.gitignore`).

| What | Size | In the clone? |
|---|---|---|
| Compound libraries (`data/compounds/`) | 7.5 MB | yes |
| ERK2 activity labels (`data/labels/`) | — | yes |
| Reference structures (`data/structures/`, `data/ligands/`) | — | yes |
| **All computed results** (`data/derived/`) | **222 MB, 2,312 files** | **no** |

So a fresh clone can run anything, but nothing is pre-computed. If the previous operator's
`data/derived/` tree was transferred to you separately, drop it in at `data/derived/` and
every stage below will find its cache and skip recomputing.

**Check what you have before planning a run:**

```bash
ls data/derived/                      # which targets have any results
find data/derived -name '*.csv' | head # spot-check
```

---

## 2 — Pick your task

| You want to… | Stages needed | GPU? | Rough time |
|---|---|---|---|
| **A.** Interpret one variant — is it damaging, how common is it | priors only | no | minutes |
| **B.** Explain how a variant changes one drug's binding | priors + structure + co-fold | **one GPU call** | ~2 min/pair |
| **C.** Compare wild-type vs variant across a whole library | two full library runs + priors | yes, heavily | hours |
| **D.** Screen a compound library against a target | ligand prep + dock + co-fold + score + consensus | yes, heavily | 6–15 GPU-h |
| **E.** Add a new target | see § 5 — read before promising anything | — | — |

**A and B are the clinical workflow.** They are what this pipeline is for day to day.
C and D are research-scale and currently possible for one target only.

---

### Task A — interpret one variant

The fastest useful output. No structure, no GPU, no docking.

**What it gives you:** an AlphaMissense pathogenicity score, the gnomAD population allele
frequency, and a RaSP ΔΔG stability estimate — for one amino-acid substitution.

**What runs:** `aidd.variants.alphamissense_score`, `aidd.variants.gnomad_frequency`,
`aidd.stability.rasp_ddg`. Notebook `07_variant_effect_prediction.ipynb` teaches this and
has committed outputs you can read without running anything.

**Caveats that matter clinically:**

- AlphaMissense scores common functional pharmacogene variants in the benign range —
  NAT2 \*5/\*6/\*7 all come back ≈0.08–0.10 despite being established slow-acetylator
  alleles. Do not read a low AM score as "no effect" for a pharmacogene.
- RaSP coverage is partial. In the bundled experimental-structure cache it covered only
  NAT2 of seven demo genes; DPYD, CYP2D6, KRAS, BRCA1, ESR1 and UGT1A1 returned `None`.
- Promoter and splice variants (UGT1A1\*28, DPYD\*2A) are **out of scope** — this pipeline
  reads missense substitutions. The code says so rather than guessing.

---

### Task B — mechanism-of-action report for a drug × variant

The main clinical workflow. Produces an HTML report per (compound, variant) pair.

**What happens, in order:** fetch the protein structure (RCSB by PDB ID, or the AlphaFold
database if there is no crystal) → introduce the patient's variant with PDBFixer → look up
the three priors from Task A → co-fold the drug with the protein using Boltz-2 → render the
report.

**GPU:** exactly one step, the Boltz-2 co-fold. Everything else is CPU and runs on a laptop.

**Where it lives:** `_run_target_moa` in `notebooks/_build_99_screen_library.py`, with
`RUN_MODE = "moa"`. Notebook `09_moa_small_n.ipynb` teaches the same logic using stub
affinity scores, so it runs with no GPU at all and is the right place to learn the method.

**Reading the output:** `affinity_pred_value` is **log10(IC50) in µM — lower means stronger
binding**. Flip the sign before any ranking or correlation, or your results will come out
exactly backwards.

---

### Task C — wild-type versus variant, across a library

Runs the full library chain twice, once per genotype, then diffs them: Cα-RMSD, interaction
fingerprint gained/lost, ΔΔG, and the difference between the two shortlists.

Taught by `08_mutation_analysis.ipynb`, which currently demonstrates on a **synthetic stub
fixture** for DPYD, not a real paired run.

**This is only possible for ERK2 today.** See § 5.

---

### Task D — screen a compound library

The full chain: prepare ligands → dock → interaction fingerprints → train the rescorer →
Boltz-2 affinity → consensus → shortlist.

**Also ERK2-only today.** See § 5.

**Know what the existing ERK2 result is before you cite it.** The published numbers —
42 compounds shortlisted, 25 of 126 actives recovered, 19.8% recall, 1.95× enrichment — come
from running the pipeline over compounds **whose activity was already known**. All 42
shortlisted compounds carry a known label. That is a *validation* of the method, and a
legitimate one. It is not a prospective screen, and this pipeline has never ranked a
compound of unknown activity. `data/compounds/erk2/challenge.smi` holds 15,734 unlabelled
compounds and is the input if you want to change that.

---

## 3 — What needs Colab, and what does not

| Stage | Needs GPU | Why | Can it run locally? |
|---|---|---|---|
| Variant priors | no | database lookups | yes |
| Structure | no | fetched from RCSB or AlphaFold DB | yes |
| Ligand preparation | no | RDKit | yes |
| **gnina docking** | **yes** | CUDA-linked Linux binary from v1.3 | **no — Colab only** |
| **Boltz-2 co-folding** | **yes** | ~5 GB checkpoint, CUDA | no locally; a hosted API exists, see below |
| Interaction fingerprints | no | ProLIF | yes |
| Rescorer training | no | scikit-learn / XGBoost | yes |
| Consensus + shortlist | no | pandas | yes |
| Mutation analysis, reports | no | PDBFixer, pandas | yes |

**Folding is not a GPU requirement in practice.** Notebook 01 runs ColabFold, but it has
never actually produced a structure used by this pipeline — every structure in
`data/derived/*/fold/` was fetched from RCSB or downloaded from the AlphaFold database.
Treat notebook 01 as optional.

**A hosted Boltz-2 endpoint exists** (NVIDIA NIM, `build.nvidia.com/mit/boltz2`) which would
remove the last GPU step from the clinical workflow and make a laptop sufficient for Task B.
It is **documented, not implemented** — see `_planning/LOCAL_FIRST_PLAN.md`.

---

## 4 — The notebooks, honestly

| Notebook | What it actually is |
|---|---|
| 00 quickstart | IFP demo, sanity check |
| 01 fold_target | **Optional.** Never produced a structure this pipeline used |
| 02 prepare_ligands | Pipeline stage |
| 03 dock_gnina | **Not a pipeline stage.** Standalone QC — redock check + PoseBusters. Its output feeds nothing |
| 04 score_classical | Pipeline stage. Docks its own labelled training set, separate from 03 |
| 05 dock_boltz | Pipeline stage |
| 06 consensus | Pipeline stage. Reads `docking/labeled_subset/`, not `docking/` |
| 07 variant_effect | Task A |
| 08 mutation_analysis | Task C, currently on a stub fixture |
| 09 moa_small_n | Task B, teaching version with stub scores |
| 99 screen_library | Production runner, `RUN_MODE` = `library` or `moa` |

The pipeline diagram in `notebooks/README.md` draws `03 → 04 → 06`. **That edge does not
exist in the code.** Full detail in `_planning/STATUS_2026-12-23.md` § 6.

---

## 5 — Before you add a new target

`data/labels/` contains exactly one file: `erk2_training.tsv`. No labels means no trained
rescorer, which means no `scored_poses.parquet`, which means the consensus step raises an
error. So:

- **Tasks C and D need activity labels** for the target. Only ERK2 has them. Sourcing them
  (from ChEMBL, typically) is the prerequisite, not an afterthought.
- **Tasks A and B need no labels** and work for any human protein with a UniProt accession.

This is the honest shape of the project: a working clinical tool for Tasks A and B across
the seven demo targets, plus a method validated on ERK2 for Tasks C and D.

---

## 6 — Working with the agent

**Say what you want to know, not what to run.** "Does this patient's DPYD variant explain
their 5-FU toxicity?" is a better instruction than "run notebook 07", because the agent can
pick the shortest path and tell you what it needs.

**For a real run, the agent should call `src/aidd/` directly rather than click through a
notebook** — it is faster, it cannot run cells out of order, and it fails at a named stage
instead of leaving a notebook half-executed. Both routes share the same cache, so you can
script the computation and then open a notebook to look at the result. The rule is in
`CLAUDE.md` § *Two modes*.

**Everything is cached and idempotent.** Re-running a stage whose output exists is a no-op.
You will not lose work by re-running, and you will not silently recompute something
expensive.

**Expensive stages, so you are never surprised:** a full library screen is 6–15 GPU-hours;
the gnina labelled-subset dock is 60–90 minutes; a single MoA co-fold is about 2 minutes.
The agent is instructed to tell you the expected runtime before starting any of these.

---

## 7 — What the outputs are, and are not

Every number this pipeline produces is a **prediction awaiting experimental confirmation**.
Predicted binding affinities are not measured affinities; predicted stability changes are not
measured ΔΔG. The pipeline tells you whether a ligand plausibly fits a pocket and how a
variant perturbs that fit. It does not predict catalytic rate, patient outcome, or
off-target effects.

It is a tool for forming a hypothesis before ordering an assay — not for replacing one.
Scope boundaries in `README.md` § *Scope*.
