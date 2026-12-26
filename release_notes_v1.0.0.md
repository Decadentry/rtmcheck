rtmcheck v1.0.0 - first public release.

Measurement-error and regression-to-the-mean checks for predicting a thresholded change (for example orthodontic relapse, overjet increase > 0.7 mm).

- `model`: closed-form AUROC of the first recorded value, AUROC from measurement error alone, independent-replicate AUROC, outcome misclassification, ceiling AUROC; inversion from published summaries
- `simulate`: calibration to published summaries with discrete recording (0.1 / 0.5 mm grids), null distributions at the study size, ratio predictor, fold-level AUROC noise
- `analysis`: AUROC with bootstrap CI, replicate predictor, Oldham, Blomqvist correction, error SD from replicates, recording-resolution option
- CLI: `rtmcheck summary | paper | scenario | analyse`
- Experiments: scenario analysis of Liu et al. (Prog Orthod 2026, doi:10.1186/s40510-026-00659-6) from summary statistics; NHANES 2013-2014 repeated blood-pressure demonstration (public domain, downloaded by script)
- 25 tests; technical note attached (docs/technical_note.pdf)

Research and education use only; not a medical device.
