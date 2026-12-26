---
name: interpret-variant
description: Look up the computational priors for a single clinically observed human variant — AlphaMissense pathogenicity, gnomAD population allele frequency, and RaSP stability change. Use when asked what a variant means, whether it is damaging, how common it is, or whether it explains a drug response, and when no structure or binding prediction is needed. Covers missense substitutions only.
---

# Interpret one variant

The fastest useful output in this pipeline. No structure, no docking, no GPU. Minutes.

## Before you run anything

Establish three things from the request, and ask only if they are genuinely absent:

- **Gene** and its **UniProt accession** (DPYD = Q12882, NAT2 = P11245, CYP2D6 = P10635,
  KRAS = P01116, UGT1A1 = P22309, ESR1 = P03372, BRCA1 = P38398, ERK2/MAPK1 = P28482).
- **The substitution**, as position plus reference and alternate amino acid (I560S, G12C,
  P34S). A star allele (`*2A`, `*28`, `*5`) is not a substitution — resolve it to one
  first, and see the scope check below.
- Whether they want **just the priors** or a full mechanism report. If a drug is named and
  they want to know about binding, this is the wrong skill — use `moa-report`.

## Scope check — do this first

This pipeline reads **missense substitutions**. Several famous pharmacogene alleles are not
missense and must be reported as out of scope rather than guessed at:

- `DPYD*2A` — splice donor variant. Out of scope.
- `UGT1A1*28` — TATA-box promoter repeat. Out of scope.
- `CYP2D6*4` — splice defect. Out of scope.

Say so plainly. The code has an `out_of_scope_splice` / `out_of_scope_promoter` path for
exactly this; producing a number anyway would be wrong.

## Running it

Write a short script to the scratch directory and run it with
`conda run -n aidd python <script>`. Do not open a notebook for this.

```python
from aidd.variants import alphamissense_score, alphamissense_class, gnomad_frequency
from aidd.stability import rasp_ddg, rasp_covers
```

Call each for the (accession, position, ref, alt) tuple. Each caches to disk on first call,
so a repeat lookup is instant. Report all three plus whether RaSP covered the protein at
all.

## Interpreting the result — read this before reporting numbers

**AlphaMissense is unreliable on common functional pharmacogene variants.** NAT2 `*5`,
`*6` and `*7` score 0.086, 0.100 and 0.081 — benign range — despite being established
slow-acetylator alleles with CPIC guidance behind them. A low AM score is *not* evidence
of no effect for a pharmacogene. This was cross-confirmed twice in this project.

**RaSP coverage is partial.** In the bundled experimental-structure cache it covered only
NAT2 of seven demo genes; DPYD, CYP2D6, KRAS, BRCA1, ESR1 and UGT1A1 all returned `None`.
A `None` means "not covered", not "no effect". Where RaSP does return a value it is often
the load-bearing prior for this variant class — the NAT2 slow-acetylator mechanism is
stability loss, and RaSP caught it (ΔΔG +2.88 / +1.56 / +5.07 kcal/mol) where
AlphaMissense did not.

**gnomAD** returns an overall allele frequency and a `found` flag. Somatic variants
(KRAS G12C, ESR1 Y537S) are legitimately absent from a germline database — report that as
"germline-absent", not as a failure. The matcher handles reference-flip cases where
UniProt and Ensembl disagree on the reference residue; it reports `flipped` when it fires.

## Reporting

Give the three numbers, say which were unavailable and why, and state the clinical reading
in one or two sentences. Every value is a **prediction awaiting experimental
confirmation** — say so. Do not convert a prior into a dose recommendation; the pipeline
produces a hypothesis for a clinician, not a decision.

Full context in `RUNBOOK.md` § Task A.
