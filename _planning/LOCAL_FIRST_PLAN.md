# Local-first restructuring — design notes

**Status: design only. Nothing here is implemented.** Written 2026-12-26 for whoever picks
up the engineering work. Facts marked *verified* were checked against the code and the data
tree; everything else is a proposal.

## Why

Two separate drivers, often conflated:

1. **The research path should not run through a notebook.** Notebooks teach well and are a
   poor instrument for a real run — a person has to click through tens of cells in order and
   notice failures. An agent calling the same functions in sequence is faster and cannot skip
   a stage. See `CLAUDE.md` § *Two modes*.
2. **The clinical workflow needs exactly one GPU call.** *(verified)* A hosted endpoint for
   that one call would make a laptop sufficient for the work that matters day to day.

Neither needs the architecture rebuilt. The logic already lives in `src/aidd/` and the stage
contract (`data/derived/<target>/<stage>/`, idempotent, short-circuits on cached output) is
already right. What is missing is a way to call it that is not a notebook.

## What is already local

*(verified — all fourteen `aidd` modules import cleanly, and the consensus stage reproduces
the ERK2 step-12 numbers exactly against the restored cache)*

Variant priors, structure fetch and preparation, ligand preparation, interaction
fingerprints, rescorer training, consensus and shortlisting, mutation diffing, and HTML
report rendering are all CPU-only and run on a laptop today. Of the eleven notebooks, six
(`00`, `02`, `06`, `07`, `08`, `09`) have no GPU dependency at all.

The GPU set is small: **gnina** and **Boltz-2**. ColabFold is listed as a third but is not
load-bearing — *(verified)* no `fold/` directory in the repo contains a ColabFold run; every
structure came from RCSB or the AlphaFold database.

---

## Step 1 — make the package installable

*(verified)* There is no `pyproject.toml` and no `setup.py`. Every notebook reaches the
package with `sys.path.insert(0, REPO_ROOT / "src")`. That works, and it is why no command
line is possible.

Add a minimal `pyproject.toml` declaring `aidd` as a package under `src/`, then
`pip install -e .` in the `aidd` env. After that `import aidd` works from any directory and
`python -m aidd` becomes available.

**Watch the Colab path.** On Colab the repo is cloned fresh each session and never installed,
so the `sys.path` shim must stay in the notebook setup cells, or `pip install -e .` has to be
added to them. Do not remove the shim before deciding which.

## Step 2 — a command per stage

Thin wrappers over functions that already exist. This is argument parsing plus the path
conventions the notebook builders currently hardcode — **the path blocks in the builders are
the specification**, in particular `_build_04_score_classical.py` (the `SCORING_DIR` /
`DOCK_DIR` block) and `_build_06_consensus_and_shortlist.py`.

Proposed surface:

```
aidd priors     --gene DPYD --variant I560S
aidd structure  --target dpyd  [--pdb 1H7W | --uniprot Q12882]
aidd ligands    --target erk2  --smiles data/compounds/erk2/challenge.smi
aidd dock       --target erk2                      # gnina; refuses off-Linux with a clear message
aidd cofold     --target nat2  --compound isoniazid [--backend local|nim]
aidd score      --target erk2
aidd consensus  --target erk2  [--method rank_product_topk --top 0.10]
aidd moa        --target nat2  --variants '*5,*6,*7' --compound isoniazid
aidd diff       --target dpyd  --variant i560s
```

Requirements for each command, mirroring the existing stage contract:

- Idempotent — an existing output short-circuits, as the notebooks already do.
- Reads and writes only `data/derived/<target>/<stage>/`.
- Exits non-zero with a named stage and a real traceback, never a half-finished state.
- Prints expected runtime before anything expensive, per `CLAUDE.md`.

The notebooks keep working unchanged and share the same cache, so a scripted run and a
notebook run are interchangeable.

## Step 3 — a co-folding backend seam

*(verified)* `predict_complex` in `src/aidd/co_folding.py` shells out to the local `boltz`
CLI and parses the result directory. A `--backend` switch would let the same function reach a
hosted endpoint instead.

**NVIDIA hosts Boltz-2 v2.2.1** at `build.nvidia.com/mit/boltz2` — REST, free API key, no
card, documented limit of 4096 residues per chain. DPYD at ~1025 aa fits comfortably.

**This has not been tested.** Before designing around it, make one real call with a small
protein and check that the response carries what `_parse_boltz_outputs` expects: the affinity
value, the confidence block, and the complex structure. If the shape differs materially, the
seam belongs *above* `predict_complex` rather than inside it. Do not build the abstraction
before that call succeeds.

**Privacy.** A hosted backend sends the protein sequence and the ligand SMILES to a third
party. For public protein sequences and approved drugs that is unremarkable, but it should be
stated in the docs and the backend should be **opt-in, never the default**.

## Step 4 — what stays on Colab

**gnina**, and only gnina. *(verified)* From v1.3 the release binary is CUDA-linked and
Linux-only: no macOS build, no conda/pip/apt install, no arm64 container, no hosted
equivalent. The pinned asset `v1.3.2/gnina.1.3.2` is still live; `v1.3.3` ships only a
`cuda12.8` variant.

Consequence: library screening and WT-vs-variant comparison (Runbook tasks C and D) keep a
Colab leg. The clinical workflow (tasks A and B) does not.

If that becomes painful, the options are a rented Linux GPU box, or swapping gnina for a
docker with a macOS build (Vina or smina) at the cost of the CNN rescoring that gnina
provides. That is a chemistry decision with a real accuracy trade-off — surface it, do not
decide it silently.

## Transport between local and Colab

Google Drive for Desktop is **not available on the target machine**, so the automatic folder
sync the notebooks assume is gone. Drive still works *on* Colab (`drive.mount()` is
server-side and needs only a Google account).

Working shape: **git carries inputs, the browser carries results back.**

```
local   prepare inputs → commit → push
colab   clone → run the GPU stage → zip the stage output → download
local   unzip into data/derived/ → continue
```

A "package results for download" cell (about five lines, `files.download()`) would make the
return leg one click. The volumes are small: *(verified)* the essential artifact set across
all eleven cached targets is 32 MB, and the largest single file is
`erk2/docking/labeled_subset/poses.sdf` at 9.4 MB.

`mount_drive_if_colab` in `src/aidd/io.py` already supports `use_drive=False`, which writes to
the ephemeral runtime disk — simpler, at the cost of losing work on a disconnect.

An `AIDD_DATA_ROOT` environment variable in that function (~20 lines) would let a caller point
the stage tree anywhere without editing notebooks, which is worth having once the CLI exists.

---

## Open questions

- **Editable install versus the `sys.path` shim** — decides whether the Colab setup cells
  change. Affects all eleven builders.
- **Notebook 01** — retire it, or keep it as explicitly-optional teaching? It has never
  produced a structure the pipeline used.
- **Notebook 03** — relabel as QC, or fold its PoseBusters check into notebook 04? Its output
  is currently consumed by nothing.
- **Activity labels for the clinical targets** — blocks tasks C and D entirely. Only ERK2 has
  them. Sourcing from ChEMBL is the obvious route and is a project decision, not a coding one.

## Suggested order

1. `pyproject.toml` and editable install — unblocks everything else.
2. CLI for the **CPU stages only** (`priors`, `structure`, `ligands`, `score`, `consensus`,
   `moa`, `diff`). Immediate value, no GPU, nothing to test on Colab.
3. **Test the NVIDIA endpoint** with one real call before writing any backend code.
4. The backend seam, if step 3 succeeded.
5. `aidd dock` last — it is the least useful locally, since it cannot run locally at all.

Write the starter tests alongside step 2, not after it. The consensus join, the Boltz affinity
sign convention, the gnomAD reference-flip matcher and the RaSP parser are the four places
where a silent wrong number is most likely, and the repo currently has **no tests at all**.
