# Code for "Per-trial audio-synchronized auditing of overt speech positive controls in low-density, EMG-free scalp-EEG brain-computer interfaces"

Anonymous repository for peer review. It contains the analysis code, the per-trial audio annotations, the
result files from which every number in the manuscript and the Supplementary Material is taken, an English
summary of the time-stamped analysis plan with its SHA-256 manifest, and the figure scripts. The EEG and audio
recordings are not included; they are the public UNER corpus. Internal working documents of the authors (the
plan in its original language, auto-generated reports) are not included; `docs/prereg/20261212_135323/REDACTION.md`
lists what was left out and every change made to an included file.

## Dataset

UNER imagined- and pronounced-speech database (Pressel Coretto, Gareis, Rufiner 2017, *Proc. SPIE* 10160,
1016002; http://fich.unl.edu.ar/sinc/downloads/imagined_speech/). Download it and enter the local folder in
`data/paths.json` (`data_root`: the folder that contains `S01/` ... `S15/`). `data/manifest.sha256` lists the
size and SHA-256 of every dataset file used; `data/seed_registry.json` holds the random seeds.

## Requirements

Python 3.11 with the packages in `requirements.txt`. Tested with numpy 1.26.4, scipy 1.17.1,
scikit-learn 1.3.2, xgboost 2.1.4, PyWavelets 1.5.0, torch 2.15.0 (CPU), joblib 1.6.0 and matplotlib 3.11.2.
A CPU is sufficient.

## Layout

```
scripts/                        analysis code (see below)
src/                            data I/O (io_uner.py) and statistics helpers (stats.py)
tests/                          unit tests on synthetic data (no dataset needed)
data/                           paths.json, dataset manifest, seeds
results/timing_study/           per-trial annotations (annotations*.csv), manual-check sheets
                                (annot_check/), result files (*.json), R3_REPORT.md
docs/prereg/20261212_135323/   FREEZE.md (SHA-256 manifest, English rendering), English summary of the
                                analysis plan, REDACTION.md
docs/paper/optimized/           figure scripts and the seven manuscript figures
MANIFEST.sha256                 SHA-256 of every file in this repository
```

| Script | Content |
|---|---|
| `scripts/timing_study.py` | Main audit: audio annotation, overt decoding and its secondary families, injections and ocular audit, acoustic timing features, envelope tracking, lag and duration regression, timing-control tests, cue confound in imagined trials, zero-shot overt-to-imagined transfer |
| `scripts/revision_analyses.py` | Additional analyses I: clean acoustic ablation, regularized duration regression, nested and nonlinear residualization, six transfer pipelines |
| `scripts/revision_r2.py` | Additional analyses II: cue verification in imagined trials, segmentation variants and agreement, matched-sample comparison of EEG and timing, transfer controls, envelope measures, 5,000-permutation inference, effect sizes and equivalence tests |
| `scripts/revision_r3.py` | Third revision: label permutations inside the temporal blocks (class counts kept) with permutation-null thresholds, cross-fitted residualization, onset-aligned pre-voicing windows, temporal features along the detector threshold (post hoc), robustness to gain and noise, lag bootstrap, and a simulation of what the residual test can show; writes `revision_r3.json` and `R3_REPORT.md` |
| `scripts/pilot_word_vs_vowel.py` | Helper module and cache builder (imagined trials) |
| `scripts/method_battery.py` | Helper module: classifiers, time-frequency and DWT features, injections, ICA |
| `scripts/make_manifest.py` | SHA-256 manifest of the dataset files |

`binomial_threshold` in `src/stats.py` is kept only so that the earlier scripts still run. It is a one-sided
threshold for a proportion of correct trials, not a threshold for balanced accuracy, and no inference reported in
the manuscript uses it (see `scripts/revision_r3.py`).

## Reproducing the results

Run from the repository root, in this order:

```
python scripts/pilot_word_vs_vowel.py cache      # per-subject cache of imagined trials
python scripts/timing_study.py annot             # per-trial audio annotations
python scripts/timing_study.py stimchk           # trial counts and cue timing
python scripts/timing_study.py check             # manual-check sheets (annot_check/)
python scripts/timing_study.py t1                # overt decoding (builds the overt cache on first use)
python scripts/timing_study.py t2                # acoustic timing features
python scripts/timing_study.py t3                # envelope tracking, lag, duration regression
python scripts/timing_study.py t4                # timing-control tests
python scripts/timing_study.py t6                # cue confound in imagined trials (separate paper)
python scripts/timing_study.py t7                # overt-to-imagined transfer
python scripts/revision_analyses.py              # -> results/timing_study/revision_r1.json
python scripts/revision_r2.py cue                # additional analyses II, one block per call
python scripts/revision_r2.py seg
python scripts/revision_r2.py match              # EEG vs timing on identical trials and splits
python scripts/revision_r2.py resid
python scripts/revision_r2.py xfer               # blink-matched, distance-stratified and guarded transfer
python scripts/revision_r2.py env
python scripts/revision_r2.py fold
python scripts/revision_r2.py perm               # 5,000 permutations (about 15 minutes)
python scripts/revision_r2.py stat               # effect sizes, confidence intervals, sign-flip and equivalence tests
python scripts/revision_r3.py all                # corrected inference, subject-level blocks (several hours on 8 cores)
python scripts/revision_r3.py eegnetnull         # label-shuffle null of the EEGNet transfer
python scripts/revision_r3.py stat               # collation
python scripts/revision_r3.py report             # R3_REPORT.md
```

The subject-level blocks accept an optional comma-separated subject list for smoke tests, e.g.
`python scripts/revision_r2.py match S01,S02` or `python scripts/revision_r3.py perm S01,S02`. The environment
variables `R2_NPERM` and `R3_NPERM`, `R3_NSEC`, `R3_NNET`, `R3_NRECOVER` override the permutation and simulation
counts; `R3_OUT` names another result file for smoke tests. Unit tests: `python tests/test_timing_annot.py`,
`python tests/test_revision_r2.py` and `python tests/test_revision_r3.py`.

Figures. `make_figures_en.py` needs the dataset and the overt cache built by `t1`; the other three need only the
result files:

```
python docs/paper/optimized/scripts/make_figures_en.py          # Fig. 1 and Fig. 3; first versions of the other figures
python docs/paper/optimized/scripts/update_figures_en_r3.py     # Fig. 4, Fig. 5 and Fig. 7 with the final wording and numbers
python docs/paper/optimized/scripts/make_fig2_r2.py             # Fig. 2
python docs/paper/optimized/scripts/make_fig7_r3.py             # Fig. 6
```

File names keep the numbering of an earlier draft: `fig2_overt_localization.png` is Fig. 3,
`fig3_timing_and_tracking.png` is Fig. 4, `fig4_timing_control_tests.png` is Fig. 5,
`fig7_envelope_structure.png` is Fig. 6 and `fig5_overt_to_imagined_transfer.png` is Fig. 7.

The protocol is the same throughout: five contiguous temporal blocks, a 12-row guard band, seed 0,
class-balanced L2 logistic regression, six-class balanced accuracy (chance 1/6), subjects as the unit of
inference.

## Analysis plan

`docs/prereg/20261212_135323/FREEZE.md` is the time-stamped manifest (12 December 2026, 13:53) with the
SHA-256 of the plan and of the code files present at that time, here as an English rendering of the original
file with unchanged hash values. The plan itself is an internal working document written in the authors'
language and is not included; `analysis_plan_summary_en.md` summarizes it in English, and the deviations from
it that the manuscript discloses are listed there.
