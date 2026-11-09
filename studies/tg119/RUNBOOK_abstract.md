# Runbook: the conference-abstract plans (option A)

For the Claude session that runs this study on the institute's A6000 PC, and for the
person directing it. Read `AGENTS.md` and `CLAUDE.md` at the repository root first; they
apply here unchanged. This file adds what a fresh session cannot know.

## What this is

Monte Carlo direct aperture optimization (MC DAO) of VMAT arcs on SynthRAD lung
patients, against a conventional baseline (DAO on an MC beamlet Dij with a dosimetric
leaf gap model), at 0 T and at 1.5 T. Per patient: four plan sets, graded against the
SynthRAD limits. TOPAS recalculations of the final plans are done separately, not here.

**Machine (option A):** `--machine y`, an x MLC (22+ pairs of 5 mm leaves) with tracking
y jaws, a generic 6 MV fan at SAD 100 cm; each patient's field from `case.SYNTHRAD_FIELDS`
(its target's arc envelope plus 1.5 cm a side). A typical C-arm layout, not a model of a
clinical head.

## Ownership (two sessions work on this code at once)

- **This session owns:** runs, logs, `results/<patient>/`, and the tuned objective files
  `objectives/<patient>.json`. Commit those to its own branch.
- **It changes no shared code** (anything under `studies/tg119/*.py`, `pyradmc/`). A bug
  or a missing feature is reported back, with the failing command and output; the fix
  is made on the main development branch and pulled.
- Results are only valid on the tagged commit they were made on; record the commit in
  each report.

## Fixed choices (decided; do not revisit without the person directing)

| Choice | Value | Why |
|---|---|---|
| Density | `TG119_PTV_OVERRIDE_HU=0`: PTV voxels below 0 HU raised to 0 HU | the target moves within its PTV; normalizing on a lung rim overcompensates |
| Normalization | D95 = 60 Gy on the target, on each plan's own dose | the class solution's prescription |
| Scoring | independent recompute at 2M/8M and 8M/32M histories per segment (`rescore.py`); the 32M dose is what the limits and figures read | quadratic losses are biased up by noise; **never quote a 1M or in-run score** |
| Reported baseline stage | its MC recalculation (`final`), not the MC segment weights (`swo`) | re-weighting in MC overfits (worse on TG-119 and on 1THA210) |
| MC DAO setting | `pipeline.py` 150+60 (8 deg stage, then 4 deg) | the runtime screen's default |
| Grading (decided 2026-11-08) | clinical acceptance: the SynthRAD limits (`patient_report.py`), then the DVHs, an axial slice per plan and the apertures (`abstract_figures.py`) looked at side by side; the loss is recorded, not used to rank plans | a lower loss can be a more modulated plan with hot spots, worse clinically than a smoother one; this is an initial abstract, not a benchmark. The stored matRad plans are class solutions on pencil beams: a baseline for the limits, never a plan reference; never claim a plan "beats" matRad |
| Images | the figures are for judging the plans here; what goes into the abstract is the person directing's call | patient images have not been published so far |
| Baseline length (decided 2026-11-08) | 1000 iterations (`--beamlet-iterations`, set in `abstract_plans.sh`), no wall-clock limit | a count does not depend on the machine's load; on 1THA210 every limit was met by 557 iterations and the beamlet loss settled by about 2000 |

## Setup on the PC

1. Clone from the internal GitLab (`git.dkfz.de:e040/e0404/pyradmc`) and check out the
   tag named in the handover message.
2. Python 3.13 venv; `pip install -e ".[warp,dev]"`, then
   `pip install pyRadPlan==0.8.0 warp-lang==1.15.0 numpydantic==1.10.0`. The laptop's
   reference numbers were made with pyRadPlan 0.4.1; the A6000 reproduced its MC DAO
   losses exactly with 0.8.0 (1THA210, 2026-11-07). numpydantic 2.0 deprecates the string shape
   expressions pyRadPlan 0.8.0 uses, and `filterwarnings = ["error"]` then fails test
   collection, so it is held below 2 (pyRadPlan needs `>=1.6.9`).
3. EPICS cross sections download on first use into `~/.cache/pyradmc/epics` (needs
   internet once; or copy that folder from another machine).
4. SynthRAD data: set `SYNTHRAD_ROOT` to the folder holding `1TH/`, `2TH/` (default
   `D:/synthrad_plandata`).
5. Shell: Git Bash. Run everything from `studies/tg119`.
6. Check: `python -m pytest` in `studies/tg119` passes (124 tests at the handover, CUDA
   ones included); `nvidia-smi` shows no throttle reason during a run (clocks are logged).

## Steps

**1. Tests.** `python -m pytest` in `studies/tg119`.

**2. Reference.** `bash abstract_reference.sh` (both arms on 1THA210, 0 T and 1.5 T,
seed 1; then scored). Compare `results/1THA210/reference_y.log` with the laptop's:
losses and limits should agree within the seed spread (bit equality across GPUs is
impossible); the elapsed times give this card's speed. Report both before going on.

The laptop's reference (RTX 4070 Laptop, 8 GB; Warp 1.15.0; class-solution objectives,
field 10 x 8.5 cm, 17 pairs):

| | MC DAO 0 T | baseline 0 T | MC DAO 1.5 T | baseline 1.5 T |
|---|---|---|---|---|
| loss, 8M/32M extrapolated | 12,810 | 12,182 | 11,299 | 11,622 |
| runtime (see step 4) | 114 s | 632 s | 166 s | 646 s |
| target V66 (limit 2.5 %) | 4.11 % NO | 1.39 % ok | 0.89 % ok | 0.99 % ok |
| other limits | all ok | all ok | all ok | all ok |

The baseline's Dij: 18,112 beamlets on 90 angles (26 s at 0 T, 39 s at 1.5 T); its DAO
ran 557 and 849 iterations in its 600 s (its step is host-bound, about 0.7-1.0 s). The
MC DAO's medians, 4 deg stage: forward 0.33 s / gradient 0.19 s at 0 T, 0.51 / 0.27 at
1.5 T. MC DAO seeds differ by about 2-5 % in loss on this patient, so agreement within
that is a pass; a systematic shift of the same sign in all four is not.

**3. Tune objectives, per patient.** The objectives are tuned once per patient on a
beamlet FMO at 0 T and then used unchanged by both arms and both field strengths.

```bash
export TG119_OBJECTIVES=<patient> TG119_PTV_OVERRIDE_HU=0 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
python tune.py                              # first call builds the Dij (minutes), then the FMO
python tune.py --objectives try.json        # a candidate; about a minute per round
python tune.py --objectives try.json --save # keeps it as objectives/<patient>.json
```

A candidate is `{"objectives": [rows]}`. A squared row is `[structure, kind, dose_Gy,
priority]` (`SquaredDeviation`, `SquaredOverdosing`, `SquaredUnderdosing`); a DVH row
has the volume in percent before the priority, `[structure, kind, dose_Gy, volume_%,
priority]`, as pyRadPlan's `MaxDVH(d, v_max)` / `MinDVH(d, v_min)`:

```json
{"objectives": [["Target", "MinDVH", 60, 95, 5000],
                ["Target", "SquaredOverdosing", 63, 2000],
                ["Lungs", "MaxDVH", 20, 30, 300]]}
```

`["Lungs", "MaxDVH", 20, 30, 300]` asks for V20 <= 30 %: it penalizes, squared, the lung
voxels between 20 Gy and the lungs' 70th-percentile dose, so it stops once at most the
hottest 30 % lie above 20 Gy. `MinDVH` mirrors it for coverage: `["Target", "MinDVH", 60,
95, 5000]` penalizes target voxels between the 5th-percentile dose and 60 Gy (V60 >= 95 %).
They are matRad's DVH objectives (pyRadPlan's classes): not convex, and the voxels beyond
the quantile are left alone, so pair a `MaxDVH` with a squared overdose of the same organ
if its hot spots matter. Both run on the host and on the device (FMO and DAO loop).

Each round prints each objective's share of the loss, the limit table (stored matRad
plan beside the FMO), and writes `results/<patient>/tune_dvh.png`. The FMO has no
leaves: it shows what the objectives ask for, and an arc delivers less. Aim for the
FMO to meet the limits with some room, then confirm with one MC DAO run:
`python pipeline.py --tag tune_s1 --seed 1 --coarse-iterations 100 --fine-iterations 30 --machine y`
and `rescore.py arc_tune_s1`, `rescore.py arc_tune_s1 --stage final --check`,
`patient_report.py arc_tune_s1`. Saving a new objective file makes every earlier plan of
that patient unscoreable (`rescore.py` refuses plans of other objectives), by design.

**4. Production, per patient.** `bash abstract_plans.sh <patient>`: MC DAO seeds 1-3 and
the beamlet DAO, at 0 T and 1.5 T. **Nothing else on the GPU or a heavy CPU load
meanwhile** (tuning, scoring, tests): the times are the abstract's runtimes, and a
shared machine has faked 2-5x slowdowns before. Check each plan's clocks line and that
`setup` stays near its usual value before trusting a time.

Runtimes: the MC DAO's is its `elapsed` line (setup included, scoring excluded). The
baseline's is the sum of `beamlet_build`, `dij`, `field_columns` and `dao_wall` in its
JSON; its `elapsed` also holds the MC segment weights, which are not reported.

To go faster, tune patient n+1 (step 3) while patient n scores (step 5): neither is
timed. Never tune or score while `abstract_plans.sh` runs.

**5. Score, per patient.** `bash abstract_score.sh <patient>` (may run when no timed run
is going): `results/<patient>/abstract_scores.log`, `abstract_report.txt` and
`abstract_figure.png` and `.pdf`: the MC DAO's seed 1 and the baseline, 0 T on the left,
1.5 T on the right; a slice per plan, one DVH per field (structures by colour, methods by
line style), and per field two polar plots over the gantry angle: the open area and the
leaf pair through the isocentre. Every panel is also on its own in
`abstract_figures/` (line plots as PDF and SVG, slices as PDF and PNG). matRad is not
drawn. Look at the figure: say which plans meet every limit, and anything a table hides,
such as a hot spot outside the target, an unusually spread low dose, a large difference
between 0 T and 1.5 T, or apertures that differ much between the two methods.

**6. Report back** per patient: the commit, `abstract_plans.log`, `abstract_scores.log`,
`abstract_report.txt`, `abstract_figure.png` and `abstract_figures/`,
`objectives/<patient>.json`, and the tuning
rounds' tables. Keep the `.npz` plans; they go to TOPAS.

## Patients (decided 2026-11-08)

At least five, ten if the pace allows, in this order; the first five already span the
sizes, so stopping after any patient leaves a usable set. All are lung-like in
`survey_synthrad.py` (at least 20 cc, at least 40 % in the lungs, cord, oesophagus,
heart and lungs contoured); fields from `case.SYNTHRAD_FIELDS`.

| # | patient | target | field (cm) | why |
|---|---|---|---|---|
| 1 | 1THA210 | 55 cc | 10.0 x 8.5 | the reference patient |
| 2 | 1THA232 | 457 cc | 17.5 x 19.5 | large, stage III-like |
| 3 | 2THA072 | 147 cc | 12.0 x 14.0 | middle; second centre |
| 4 | 1THA225 | 200 cc | 12.5 x 11.0 | 89 % in lung: the hard V66/V5 case |
| 5 | 2THB085 | 583 cc | 22.0 x 21.0 | the largest target |
| 6 | 1THA233 | 24 cc | 8.5 x 7.0 | small, SBRT-sized |
| 7 | 1THB116 | 232 cc | 15.0 x 14.5 | middle; cohort 1THB |
| 8 | 2THC050 | 487 cc | 14.5 x 18.5 | large; cohort 2THC |
| 9 | 1THA241 | 83 cc | 13.0 x 9.0 | small-middle, half in lung |
| 10 | 1THB065 | 487 cc | 14.0 x 14.0 | large, 95 % in lung (low density) |

The lungs' limits are read on **lungs minus PTV** (`case.limit_organs`; the report labels
them `Lungs-PTV`); the objectives already were (overlapping voxels belong to the target).

## Option C: other collimator heads (not yet released for production)

The same patients, objectives and settings on two other generic heads, run only when the
person directing releases them: 0 T on the stacked MLC (`dual`, Ethos-like: two 1 cm
layers half a leaf apart), 1.5 T on the turned head (`TG119_HEAD=unity`, Unity-like:
0.72 cm leaves travelling along the gantry axis, the field's direction, with tracking x
diaphragms). `bash abstract_c_plans.sh <patient>` and `bash abstract_c_score.sh <patient>`
write `abstract_c_plans.log`, `abstract_c_scores.log`, `abstract_c_report.txt` and
`abstract_figure_c.png` with `abstract_figures_c/` (the stacked layers in orange and
violet, beam's-eye views of every plan); `bash abstract_c_reference.sh` is the 1THA210
reference next to option A's (`results/1THA210/reference_c.log`). The beamlet DAO on the stacked MLC
optimizes both layers' leaves with each layer's own DLG and transmission
(`results/mlc_calibration_dual.json`); the turned head has its own calibration
(`results/mlc_calibration_unity.json`). Both files come from `calibrate_mlc.py`
(`--machine dual`; `TG119_HEAD=unity`) and must exist before the beamlet runs.

## Open decisions (ask the person directing; defaults in brackets)

1. **1.5 T objectives** [the 0 T tuned set, so the field is the only change].
2. **Seeds** [MC DAO 3, beamlet DAO 1].

The baseline's runtime is the wall time its 1000 iterations took (step 4). Its log and
JSON also give `tail_drop`, the beamlet loss's fall over its last fifth; it is recorded,
not a criterion.

## Known traps

- `rescore.py` refuses a plan whose field or objectives differ from the patient's
  current ones: plans made before a field-table or objective-file change cannot be
  rescored, on purpose. Likewise a plan of another head (`TG119_HEAD`).
- In-run losses (`--evaluate`) and 1M scores are noise-dominated; on 1THA210 the
  baseline's 1M recalculation read twice its true loss.
- A GPU timing is only valid with the clocks line unthrottled (`0x0` or `0x1`); a
  software power cap (`0x4`) has faked large regressions.
- Air voxels carry 1/density noise; `patient_report.py` already scores patient voxels
  only.
