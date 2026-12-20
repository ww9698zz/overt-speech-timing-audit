# Analysis plan v3.0 (12 December 2026): English summary

This file summarizes the analysis plan, which was written in the authors' language; the original is not part of
this repository (its SHA-256 is in `FREEZE.md`). The plan was fixed in a snapshot with a SHA-256 manifest
(`FREEZE.md`, 12 December 2026, 13:53) after exploratory work on the same 15 subjects and before any analysis
under the blocked protocol had been run. The manuscript therefore calls it a time-stamped analysis plan frozen
after exploratory inspection of the same dataset, and calls the analyses it specifies pre-specified, not
pre-registered.

## What had been seen when the plan was fixed (Sections 0.1 and 1.2, Appendix D)

Seen: the six overt command words and the five overt vowels decoded under random splits, with band-resolved
results (0.314 for the six words); the structure of the recordings (four repetitions per command-word trial,
their onsets and durations); the median single-trial correlation between slow EEG and the audio envelope,
which determined the choice of F3 and F4 as primary channels; blink prevalence and acquisition order; and,
for imagined trials, the results of a pilot study and of a comparison of feature and classifier combinations.

Not seen: overt decoding under the blocked protocol, decoding from timing features, duration prediction, lag
analysis, onset-locked waveforms, and all four timing-control tests.

## Research questions and hypotheses

1. How much of overt six-word decoding is explained by the timing structure of articulation (when voicing
   starts, how long each repetition lasts, how many segments there are), measured from the synchronized
   recording of every overt trial?
2. Does EEG track that timing structure?
3. In imagined trials, how much of the command-word-versus-vowel decoding comes from cue-locked responses?
   (outside the scope of the manuscript)
4. Does a decoder trained on overt command words transfer to imagined command words?

Hypotheses H-T1 to H-T4 state the predicted direction of each primary endpoint; H-T6 concerns the imagined
condition.

## Primary endpoints (Holm-corrected)

1. P1: balanced accuracy of six-word overt decoding (T1).
2. P2: envelope tracking at F3 and F4, per-trial correlation minus a mismatched-trial control (T3a).
   Direction observed beforehand.
3. P3: correlation across the 15 word pairs between EEG separability and timing separability (T4 i).
4. P4: balanced accuracy in the no-event window of imagined command-word versus vowel trials (T6; not part
   of the manuscript).

## Protocol

Five contiguous temporal blocks per subject, 12-row guard band, 200 block-level label permutations, seed
registry, class-specific amplitude injections as positive controls, binomial thresholds per subject.
Secondary localization families are each compared with the primary baseline.

## Experiments

- T0, recording annotation (Appendix A): 20 ms RMS frames; noise floor = median of the first 0.6 s; onset
  threshold floor + 5 dB, offset threshold floor + 3 dB; segments shorter than 80 ms dropped, gaps shorter
  than 40 ms merged; four repetition windows per command-word trial; trials with fewer than three voiced
  windows or first voicing before 0.75 s flagged as atypical and excluded from the timing analyses;
  thresholds shifted by 1 dB as a sensitivity analysis; manual check of 4 randomly drawn command-word trials
  per subject (60 trials; acceptance criterion: at least 90% of onsets within 50 ms).
- T1, overt decoding: primary endpoint, secondary localization families, blink sensitivity analyses,
  overt vowels.
- T2, acoustic timing features: timing and loudness descriptors; decoding from timing alone.
- T3: envelope tracking, lag, duration regression, onset-locked waveforms (descriptive).
- T4, timing-control tests with predicted directions: (i) positive correlation across word pairs (P3);
  (ii) decoding from EEG residuals after regression on timing features decreases (paired p < 0.05);
  (iii) decoding in the pre-voicing window (0.45-0.75 s) not above chance; (iv) trials close to a word's
  median timing decoded better than distant trials (paired p < 0.05); (v) EEG added to timing, descriptive.
- T6, cue confound in imagined trials (separate paper).
- T7, zero-shot transfer from overt to imagined command words; the plan specified that overt trials within
  12 rows of an imagined test segment be excluded from training.
- T8, extension to another dataset (optional; not done).

## Decision rule

Outcome A, timing-dominated: overt decoding above chance and at least three of the four timing-control tests
in the predicted direction. Outcome B, a component beyond timing: decoding from the residuals still above
chance in at least 8 of 15 subjects and concentrated in central 8-30 Hz activity. Outcome C: overt decoding
not above chance under temporal blocking. No additional tuning and no change of primary endpoints under any
outcome.

## Deviations disclosed in the manuscript (Section 2.2)

10 ms RMS frames instead of 20 ms; 5,000 label permutations rather than the 200 specified; the transfer
guard of T7 applied per contiguous imagined test block instead of per trial; and all analyses listed as
exploratory in Table S1 of the Supplementary Material. The inference used for the manuscript
(`scripts/revision_r3.py`) differs from the plan in the following respects: labels are permuted inside the
temporal blocks, which keeps every class count, instead of permuting the labels of same-class runs; the
subject-level threshold is the 95th percentile of the subject's own permutation null instead of the binomial
threshold, which applies to a proportion of correct trials and not to balanced accuracy; residuals are
cross-fitted for every residualizer; the pre-voicing window was additionally evaluated in windows aligned to
each trial's voice onset; and the fourth cue-locked response of imagined trials, which the plan counted as
verified, is reported as not established.
