# rtmcheck - specification (S1, 26 Dec 2026)

**Problem.** Prediction studies often define the outcome as a recorded change above a threshold
(orthodontic relapse: overjet increase > 0.7 mm from debond to 2-year follow-up) and use the first recorded
value, or changes/ratios that contain it, as predictors. Measurement error of the first value then enters
predictor and outcome with opposite signs (mathematical coupling / regression to the mean) and inflates
apparent discrimination; it also misclassifies the outcome.

**Source paper.** Liu J, Vassis S, Noeldeke B, Pedersen T, Kuseler A, Pauwels R, Stoustrup P. Using machine
learning to predict relapse following orthodontic class II treatment. Prog Orthod 2026;27.
doi:10.1186/s40510-026-00659-6, PMID 43203309, PMC13882000 (CC BY). n = 300, relapse 35%, top predictors
overjet at debond (univariable AUROC 0.703) and overjet ratio; no reliability analysis reported; data and
code not public.

**What we add (edges).** Closed-form coupling model (null AUROC, replicate AUROC, outcome misclassification,
ceiling AUROC); inversion from published summaries over assumed error SDs; simulation with 0.5 mm rounding
calibrated to the summaries at n = 300, including a ratio predictor; empirical checks on raw data (bootstrap
AUROC, replicate predictor, Oldham, Blomqvist, error SD from replicates); real-data demonstration on NHANES
repeated blood pressure; fold-level AUROC noise at n = 300; CLI; tests; CI.

**Data + licence.** NHANES 2013-2014 BPX_H and DEMO_H (NCHS, public domain), downloaded by script, not
committed. Paper used for summary statistics only (CC BY). Code MIT.

**Metrics.** AUROC (Mann-Whitney), correlations, sensitivity/specificity/PPV of the recorded outcome.

**Acceptance.** Closed forms agree with Monte Carlo (tests); from_summary round-trips; calibration matches
targets within 0.02; CLI errors exit 2; all README numbers traceable to results/*.json; ruff clean; CI green
on Python 3.10-3.12.

**Repo.** `rtmcheck` - "Measurement-error and regression-to-the-mean checks for predicting a thresholded
change (e.g. orthodontic relapse)". Topics: dental-ai, oral-health, orthodontics, regression-to-the-mean,
measurement-error, prediction-models, research-software, python.
