# rtmcheck

[![tests](https://github.com/Decadentry/rtmcheck/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/rtmcheck/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25666133.svg)](https://doi.org/10.5281/zenodo.25666133)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

**Measurement-error and regression-to-the-mean checks for predicting a thresholded change**, for example
orthodontic relapse defined as "overjet increased by more than 0.7 mm between debond and follow-up".

> Research and education use only. Not a medical device, not for clinical decisions.

## Why

When the outcome is a recorded change, `D = X2 - X1`, and a predictor contains the first recorded value
`X1` (the value itself, a change up to `X1`, or a ratio with `X1` in it), the measurement error of `X1`
enters the predictor with a plus sign and the outcome with a minus sign. A patient whose debond overjet was
recorded slightly too low looks both like "small debond overjet" and like "large increase afterwards".
The predictor is then associated with the outcome even if the true change has nothing to do with the true
debond value. This is mathematical coupling, the measurement-error form of regression to the mean
(Oldham 1962; Blomqvist 1977; Tu and Gilthorpe 2007; Barnett et al. 2005).

`rtmcheck` measures how large that artefact can be, from raw data or from published summary statistics,
and shows the standard remedies.

Coupling-driven AUROC is real for predicting the recorded label in new data measured the same way; the
problem is what the label and the predictor mean. The label mixes true relapse with error, and SHAP or
permutation importance of such predictors should not be read as biology.

The motivating paper is Liu, Vassis, Noeldeke, Pedersen, Küseler, Pauwels and Stoustrup,
*Using machine learning to predict relapse following orthodontic class II treatment*,
Progress in Orthodontics 2026;27, [doi:10.1186/s40510-026-00659-6](https://doi.org/10.1186/s40510-026-00659-6).
In 300 treated patients, 35% relapsed (overjet increase > 0.7 mm in two years after debond), and the most
informative predictors were overjet at debond (univariable ROC-AUC 0.703) and the overjet ratio
(debond / initial, univariable ROC-AUC 0.701); overjet change (debond - initial), which also contains the
debond value, was selected in some folds. By the SHAP direction, higher debond overjet went with lower
relapse risk. The paper states that overjet was measured by a single calibrated clinician but does not
report its measurement reliability. This tool does not use the authors' data (not public) and does not
re-analyse their models; it asks how much of such an association measurement error alone could produce.
The authors have not reviewed or endorsed this tool.

## What it does

* **Closed-form model** (bivariate normal true scores plus independent errors): correlation of `X1` with
  the recorded change, AUROC of `X1` for `D > c`, the **null AUROC** that error alone produces
  (true change unrelated to true `X1`), the AUROC of an **independent replicate** of `X1` (no coupling),
  how well the recorded outcome agrees with the true outcome (sensitivity, specificity, PPV), and the
  **ceiling AUROC** that even perfect knowledge of the true change can reach for the recorded outcome.
* **From published summaries**: backs the model out of means, SDs and the outcome proportion for a range
  of assumed error SDs (`rtmcheck summary`, preset `rtmcheck paper`).
* **Simulation** with rounding of recorded values (for example to 0.5 mm), calibrated to the published
  summaries, at the study's sample size, including a ratio predictor.
* **On your data** (`rtmcheck analyse`): AUROC of `X1` with bootstrap CI, the replicate predictor,
  Oldham's correlation, Blomqvist's error-corrected slope, error SD from replicate recordings, and the
  error-only model prediction.
* **Real-data demonstration** on NHANES 2013-2014 repeated blood-pressure readings (public domain), where
  the true change between two readings taken about 30 seconds apart is small.

## Quickstart

```bash
git clone https://github.com/Decadentry/rtmcheck
cd rtmcheck
python -m pip install -e ".[dev]"
python -m pytest -q

rtmcheck paper                       # scenario table for the orthodontic relapse paper
rtmcheck summary --mean1 2.22 --sd1 0.71 --mean2 2.72 --sd2 0.81 --prop 0.353 --threshold 0.7 --err-sd 0.2 0.3
rtmcheck scenario --mu1 2.2 --sd1 0.65 --mu-d 0.5 --sd-d 0.4 --err-sd 0.25 --threshold 0.7
rtmcheck analyse examples/mydata.csv --before debond --after discharge --threshold 0.7 --replicate debond_rep --resolution 0.1
```

`analyse` reads a CSV (`examples/mydata.csv` is synthetic, see `examples/README.md`); `--replicate` is a second,
independent recording of the first value on the same occasion (for example a second examiner or a second
measurement of the same cast). With it, or with `--err-sd`, the report adds Blomqvist's correction and, when
the equal-error model fits, the error-only model (a `note` field says why a part was skipped). `--resolution`
gives the recording grid, so that "> 0.7" is modelled as "at least the next grid value".

Reproduce the results below (under a minute in total on 2 CPU cores):

```bash
python -m pip install -e ".[experiments]"
python scripts/download_nhanes_bp.py      # NHANES files into data/ (not redistributed here)
python experiments/run_paper.py           # E1, E2, E4 -> results/paper_normal.json, results/paper_sim.json
python experiments/run_nhanes.py          # E3 -> results/nhanes.json
python experiments/make_figures.py        # docs/figures/*.png
```

## Results

All numbers come from `results/*.json`. AUROC is oriented so that values above 0.5 mean "lower first
value goes with the outcome".

### E1. The orthodontic paper's summary statistics, normal model (`results/paper_normal.json`)

Inputs from the paper: overjet at debond 2.22 ± 0.71 mm, at discharge 2.72 ± 0.81 mm, relapse 106/300.
With a continuous threshold of 0.7 mm these imply an SD of recorded change of 0.531 mm, a correlation of
-0.173 between debond overjet and recorded change, and a recorded AUROC of 0.579 for debond overjet.

| assumed error SD (mm) | reliability of debond OJ | AUROC from error alone | AUROC of an independent replicate | PPV of recorded relapse | ceiling AUROC |
|---|---|---|---|---|---|
| 0.10 | 0.980 | 0.512 | 0.567 | 0.880 | 0.978 |
| 0.20 | 0.921 | 0.549 | 0.531 | 0.731 | 0.912 |
| 0.25 | 0.876 | 0.576 | 0.503 | 0.634 | 0.858 |
| 0.30 | 0.821 | 0.610 | 0.470 | 0.500 | 0.784 |

PPV is the share of recorded relapses that are true increases above 0.7 mm under the model; under the
null this misclassification is also related to the recorded debond value (differential).

**The inversion is fragile (E1b).** The threshold lies only 0.2 mm above the mean change, so the implied SD
of change depends strongly on the relapse proportion. Over the Wilson 95% CI of 106/300 (0.301-0.409) the
implied recorded AUROC of debond overjet runs from 0.496 to 0.726 with a continuous threshold. On a measurement
grid "> 0.7 mm" means "at least 0.8 mm" (midpoint threshold 0.75); then the point estimate is 0.642
(range 0.554-0.814). The reported 0.703 lies inside both ranges, so the summaries cannot test normality.
The sign of the true association is not identified either: at an error SD of 0.2 mm the implied true
correlation r is -0.08 at the point estimate but +0.24 at the lower CI limit (continuous threshold).

### E2. Discrete recording, at n = 300 (`results/paper_sim.json`, 1,000 samples per row)

A true-score model was fitted so that the recorded (error + rounding) values reproduce the paper's means,
SDs and relapse proportion, for a 0.1 mm grid (typical of digital scan models) and a coarser 0.5 mm grid
(one scenario; the paper does not state the recording resolution).

| error SD (mm) | 0.1 mm grid: matched model | 0.1 mm grid: error alone | 0.5 mm grid: matched model | 0.5 mm grid: error + rounding alone |
|---|---|---|---|---|
| 0.0 | 0.641 (0.582-0.705) | 0.503 (0.429-0.571) | 0.648 (0.589-0.710) | 0.521 (0.456-0.588) |
| 0.1 | 0.640 (0.578-0.704) | 0.512 (0.440-0.578) | 0.649 (0.587-0.713) | 0.532 (0.461-0.596) |
| 0.2 | 0.641 (0.578-0.700) | 0.541 (0.469-0.607) | 0.648 (0.585-0.711) | 0.558 (0.489-0.625) |
| 0.3 | 0.639 (0.578-0.707) | 0.589 (0.516-0.656) | 0.646 (0.584-0.713) | 0.608 (0.540-0.672) |

Median AUROC of lower debond overjet (95% range over samples). The rise from 0.58 (E1) to about 0.64 comes
from where the threshold falls on a discrete scale, not from coarse rounding as such. Error alone
gives median AUROCs of 0.50-0.59 (0.1 mm grid) or 0.52-0.61 (0.5 mm grid) for error SDs of 0-0.3 mm,
against about 0.64-0.65 for the matched models and 0.703 reported. Values of 0.703 or more occurred in
2.4-3.2% (0.1 mm) and 4.2-5.2% (0.5 mm) of samples from the matched models, and in 0-0.1% without a grid.
The overjet ratio (debond / initial) behaves similarly under the null (median 0.500-0.576 on the 0.1 mm grid,
assuming a correlation of 0.3 between true initial and true debond overjet).

At the point estimate of the relapse proportion and with discrete recording, the matched models keep a
negative true association (r -0.30 to -0.14). Without discreteness at an error SD of 0.3 mm, or at the lower
end of the proportion's CI, r is zero or positive. The summaries cannot settle whether debond overjet carries
true signal beyond coupling; a reliability study of overjet measurement can.

![null AUROC](docs/figures/paper_null_auroc.png)

### E3. Real data with small true change: NHANES blood pressure (`results/nhanes.json`)

5,277 adults with three systolic readings taken about 30 seconds apart at one visit (unweighted). Readings
are even numbers, so "increase > 0" means "at least 2 mmHg". Outcome: reading 2 higher than reading 1.
Predictor: the lower reading 1 (shares its error with the outcome) or the lower reading 3 (a later
recording of the same occasion, sharing no error with reading 1).

| outcome | proportion | AUROC reading 1 (95% CI) | AUROC reading 3 (95% CI) | fitted model | error-only model |
|---|---|---|---|---|---|
| increase ≥ 2 mmHg | 0.402 | 0.581 (0.564-0.597) | 0.491 (0.475-0.507) | 0.590 | 0.565 |
| increase ≥ 4 mmHg | 0.246 | 0.577 (0.559-0.594) | 0.480 (0.462-0.498) | 0.593 | 0.567 |

With the error SD estimated from readings 2 and 3 (3.74 mmHg; reading SD 17.8 mmHg, so reliability is high),
the closed-form error-only model predicts an AUROC of 0.565-0.567 for reading 1, close to the observed
0.577-0.581, while reading 3 shows no positive signal. The fitted equal-error model gives r -0.20 (fitted AUROC
0.590-0.593), but it would then predict a replicate AUROC of 0.525, above the observed 0.491; with the error SD
from readings 1-2 (3.89) or 1-3 (4.23 mmHg) error alone exceeds the observed coupling and the model cannot be
fitted. So r is better read as a sign that reading 1 is noisier (for example a transient alerting reaction)
than as a true association. The equal-error model fits imperfectly: error SDs from reading pairs
differ (1-2: 3.89, 1-3: 4.23, 2-3: 3.74 mmHg), variances fall across readings, and error grows with blood-pressure
level (2-3 pair: 3.53, 3.63, 4.04 mmHg by tertile), which can also push the replicate AUROC below 0.5. Correlation
of reading 1 with change is -0.198 and Blomqvist's slope moves from -0.061 to -0.018 after correction.
In random subsamples of 300, reading 1 gave a median AUROC of 0.581 (95% range 0.518-0.642).

![NHANES](docs/figures/nhanes_bp.png)

### E4. Fold-to-fold noise at n = 300 (`results/paper_sim.json`)

For a fixed score with true AUROC 0.74 (prevalence 35%, 5 stratified folds of about 60 patients), the SD of
the five fold AUROCs averages 0.062 and the SD of their mean is 0.030 (0.068 and 0.032 at AUROC 0.67),
consistent with the fold SDs of 0.04-0.08 reported in the paper. This is approximately a lower bound
(trained models add variation). Unpaired differences of a few hundredths between models evaluated in one
cross-validation of 300 patients are within this noise; a paired comparison on the same folds can be more
precise.

## Remedies (what the tool supports)

1. Measure the first value twice (or by two examiners) and use one recording as predictor and the other
   in the outcome, or report the replicate predictor next to the original (`--replicate`).
2. Report reliability (error SD, ICC) of the measurement that defines the outcome, and the misclassification
   it implies for a threshold such as 0.7 mm (`rtmcheck scenario` / `summary`); state the recording
   resolution (`--resolution`).
3. Use Blomqvist's correction (with a known error SD) or a replicate predictor to target the relation of
   true change to the true first value. Oldham's correlation tests a different question (whether the true
   variance changes between occasions); it is unaffected by error only if error variance is equal at both
   occasions, and it is not zero when the true change is unrelated to the first value.
4. Model the follow-up value with an error-corrected first value (for example regression calibration with a
   replicate). ANCOVA on the recorded first value removes the dichotomisation but not the measurement-error
   bias (Glymour et al. 2005).

## Limitations

* The closed-form results assume bivariate normal true scores and independent, homoscedastic errors with
  equal variance at both occasions. Real data are discrete and may be skewed or heteroscedastic; E2 handles
  discreteness by simulation only.
* The orthodontic scenarios use published summaries, not patient data. The inversion is sensitive to the
  relapse proportion (E1b), the recording resolution is not reported, and the error SD of overjet in that
  study is unknown, so results are scenario ranges, not estimates.
* Multivariable models with many predictors can exploit coupling through several variables at once
  (value, change and ratio of the same measurement); the tool quantifies the univariable case and one ratio.
* NHANES readings are serially correlated, the readings drift downwards, error grows with level, and reading 3
  is closer in time to reading 2 (part of the outcome) than to reading 1; the replicate is therefore not a
  perfect copy of reading 1, and its AUROC is slightly below 0.5. The analysis is unweighted.

## Intended use

Teaching, study design and critical appraisal of prediction studies with change-score outcomes.
Not for individual patient prediction.

## How to cite

Hossein Boustani Hezarani. rtmcheck: measurement-error and regression-to-the-mean checks for predicting a
thresholded change (v1.0.0). Decadentry, 2026. doi:[10.5281/zenodo.25666133](https://doi.org/10.5281/zenodo.25666133)
(all versions: [10.5281/zenodo.25666132](https://doi.org/10.5281/zenodo.25666132)). Technical note:
doi:[10.5281/zenodo.25666170](https://doi.org/10.5281/zenodo.25666170). See [CITATION.cff](CITATION.cff).

Please also cite the source paper (Liu et al. 2026, doi:10.1186/s40510-026-00659-6) and NHANES (National
Center for Health Statistics).

## References

* Liu J, Vassis S, Noeldeke B, Pedersen T, Küseler A, Pauwels R, Stoustrup P. Using machine learning to predict relapse following orthodontic class II treatment. Prog Orthod. 2026;27. doi:10.1186/s40510-026-00659-6 (PMID 43203309)
* Oldham PD. A note on the analysis of repeated measurements of the same subjects. J Chronic Dis. 1962;15:969-977. doi:10.1016/0021-9681(62)90116-9
* Blomqvist N. On the relation between change and initial value. J Am Stat Assoc. 1977;72:746-749. doi:10.1080/01621459.1977.10479950
* Barnett AG, van der Pols JC, Dobson AJ. Regression to the mean: what it is and how to deal with it. Int J Epidemiol. 2005;34:215-220. doi:10.1093/ije/dyh299
* Tu YK, Gilthorpe MS. Revisiting the relation between change and initial value: a review and evaluation. Stat Med. 2007;26:443-457. doi:10.1002/sim.2538
* Glymour MM, Weuve J, Berkman LF, Kawachi I, Robins JM. When is baseline adjustment useful in analyses of change? An example with education and cognitive change. Am J Epidemiol. 2005;162:267-278. doi:10.1093/aje/kwi187

## Acknowledgement

Built independently (no code from the source paper; none was published). Data: NHANES 2013-2014, National
Center for Health Statistics, public domain. Code licence: MIT, (c) Hossein Boustani Hezarani / Decadentry.
