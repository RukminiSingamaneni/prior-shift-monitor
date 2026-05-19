# prior-shift-monitor

[![CI](https://github.com/RukminiSingamaneni/prior-shift-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/RukminiSingamaneni/prior-shift-monitor/actions/workflows/ci.yml)

![prior-shift-monitor](assets/hero.png)

prior-shift-monitor keeps a urine-culture triage classifier honest when the prevalence of culture results changes between sites and seasons. It re-estimates class priors from unlabelled target data with three estimators (classify-and-count, BBSE and calibrated EM), corrects the classifier's posteriors and the predicted PPV of a send-to-culture rule, and runs a goodness-of-fit check that flags shifts which are not label shift, so the correction is never applied where its assumption fails. A weekly monitor raises an alert when the estimated prior leaves its training value. All data is synthetic and seeded.

## The problem

A hospital lab uses a classifier on urinalysis and patient features to predict the culture result (no growth, gram-negative, gram-positive) and to decide which samples go to full culture. It is trained at the central hospital and then rolled out to outpatient clinics and through seasonal peaks, where prevalence is very different. Its probabilities drift out of calibration and its predicted positive value is wrong, while the culture results that would reveal this arrive days later. The lab needs prevalence estimates from unlabelled target data, corrected probabilities, and a warning when the shift is not one that prior correction can fix.

## How it works

```mermaid
flowchart LR
    A["Labelled source specimens<br/>(central site)"] --> B["Train classifier<br/>standardised multinomial LR"]
    A --> C["Calibrate<br/>temperature + per-class bias"]
    B --> C
    C --> D["Calibrated p_s(y|x)<br/>and source confusion matrix"]
    U["Unlabelled target specimens"] --> D
    D --> E1["CC<br/>count hard predictions"]
    D --> E2["BBSE<br/>invert confusion matrix"]
    D --> E3["EM (Saerens)<br/>calibrated probabilities"]
    E3 --> G{"Label-shift<br/>consistency check<br/>energy distance"}
    G -- "label_shift_consistent" --> H["Posterior reweighting<br/>PPV and culture workload"]
    G -- "not_label_shift" --> X["Refuse to correct"]
    U --> M["Weekly monitor<br/>99% bootstrap CI vs training prior"]
    M --> W["Alert after two weeks outside"]
```

* `simulate` generates a source site (`central`), target sites with different priors (`clinic_a`, `flu_season_ed`), a covariate-shift site (`clinic_cath`) and a 12-week stream with a prevalence step at week 7.
* `model` trains a multinomial logistic regression on standardised features, then fits one temperature and per-class biases by minimising NLL with SciPy on a held-out calibration split. Hard predictions use the balanced rule `argmax p(y|x) / pi_s(y)`, which depends on source priors only.
* `estimate` implements CC, BBSE (confusion matrix inversion, clipped and renormalised to the simplex, refused above a condition number of 50), EM on calibrated probabilities, a direct maximum-likelihood fit of the same mixture weights, and bootstrap intervals.
* `correct` reweights posteriors by `pi_t / pi_s` and predicts PPV and workload for the rule "send to culture if P(growth) >= t" (default t = 0.2).
* `diagnose` compares the target's calibrated score vectors with a class-stratified resample of the labelled source test split at the estimated target priors, using energy distance and a 199-permutation p-value on subsamples of 1,000. The verdict is `label_shift_consistent` when p >= 0.05 and `not_label_shift` below it.
* `monitor` estimates the no-growth prior per week with 99% bootstrap intervals and alerts when the interval excludes the training no-growth prior for two consecutive weeks. Only the no-growth class is tested, which keeps the per-week false-alarm rate at 1% (about 0.01% for two consecutive weeks); watching all three classes would need a multiplicity correction.

## Quick start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

prior-shift-monitor train
prior-shift-monitor estimate --site clinic_a
prior-shift-monitor correct --site clinic_a
prior-shift-monitor diagnose
prior-shift-monitor monitor
prior-shift-monitor simulate --out data   # writes the sites and the weekly stream as CSV

pytest -q
```

Requires Python 3.12 or newer. Every command takes `--seed` (default 7); the same seed always prints the same output.

## Example output

All of the following comes from running the commands above with the default seed.

`prior-shift-monitor estimate --site clinic_a` (95% bootstrap intervals, 200 resamples):

```text
site clinic_a: 4000 specimens, 200 bootstrap resamples
class       truth            CC                     BBSE                     EM
no_growth   0.850   0.797 [0.785, 0.807]    0.854 [0.836, 0.873]    0.848 [0.836, 0.858]
gram_neg    0.110   0.109 [0.100, 0.119]    0.110 [0.098, 0.122]    0.107 [0.097, 0.118]
gram_pos    0.040   0.094 [0.087, 0.104]    0.036 [0.019, 0.054]    0.045 [0.039, 0.054]
max abs error  CC 0.054  BBSE 0.004  EM 0.005
```

`prior-shift-monitor correct --site clinic_a` (rule: send to culture if P(growth) >= 0.2; both PPV predictions are made for the specimens flagged on the uncorrected scores):

```text
diagnosis: label_shift_consistent (p = 0.665)
estimated target priors: 0.848, 0.107, 0.045
                        uncorrected  corrected
NLL                          0.1010     0.0859
ECE (15 bins)                0.0085     0.0045
culture workload              0.199      0.168
predicted PPV                 0.831      0.749
observed PPV                             0.741
```

`prior-shift-monitor diagnose`:

```text
site              energy  p-value  verdict
clinic_a         0.00776    0.665  label_shift_consistent
flu_season_ed    0.00986    0.580  label_shift_consistent
clinic_cath      0.12090    0.005  not_label_shift
```

`prior-shift-monitor correct --site clinic_cath` stops with exit code 2 and the message "refusing to correct: the shift is not pure label shift". `--force` overrides it.

`prior-shift-monitor monitor`:

```text
training prior (no_growth) 0.620; 99% bootstrap CI
week  planted  estimate      99% CI        outside  alert
   1    0.620     0.625 [0.543, 0.691]       no
   2    0.620     0.613 [0.544, 0.685]       no
   3    0.620     0.617 [0.549, 0.686]       no
   4    0.620     0.609 [0.543, 0.691]       no
   5    0.620     0.637 [0.574, 0.718]       no
   6    0.620     0.613 [0.541, 0.693]       no
   7    0.800     0.791 [0.722, 0.848]      yes
   8    0.800     0.814 [0.755, 0.869]      yes  ALERT
   9    0.800     0.803 [0.744, 0.857]      yes
  10    0.800     0.793 [0.723, 0.853]      yes
  11    0.800     0.805 [0.744, 0.863]      yes
  12    0.800     0.804 [0.737, 0.871]      yes
first alert: week 8
```

## Design decisions

* **Synthetic data with planted truth.** Features are drawn from documented class-conditional distributions (see `simulate.py`), and every site has planted priors, so each estimator is scored against the truth. Class counts are fixed rather than sampled, so empirical shares equal planted priors up to rounding. The source split is stratified for the same reason: training priors, calibration priors and test priors are all the source priors.
* **BBSE is guarded, not assumed.** BBSE needs an invertible confusion matrix. `bbse` computes the condition number and raises `ValueError` with its value above 50. A test feeds it a classifier that never predicts gram-positive and checks the refusal.
* **EM only on calibrated probabilities, checked against a direct fit.** Saerens EM is only valid when `p_s(y|x)` is calibrated, so the model gets a temperature and per-class bias head fitted on a separate split. A test compares the EM fixed point with the mixture weights from a constrained SciPy optimiser (agreement to 1e-4) and checks that EM on a resample of the calibration split returns the source priors.
* **Hard predictions use the balanced rule.** CC and BBSE count hard predictions. Using `argmax p(y|x) / pi_s(y)` flags any specimen that looks like an infection, as a lab would want, and makes CC visibly biased under a prevalence shift. The rule depends on source priors only, which BBSE requires.
* **Correction is gated by a diagnostic.** Posterior reweighting is only correct under pure label shift. The energy-distance check against a prior-matched source resample separates `clinic_a` and `flu_season_ed` (p > 0.05) from `clinic_cath`, where catheterised no-growth specimens have raised leukocytes and bacteria (p = 0.005, the minimum for 199 permutations). The verdict threshold is 0.05, the same level the acceptance checks use for the label-shift sites, so a p-value between 0.01 and 0.05 is `not_label_shift`. Because the permutation p-value is uniform when the null holds, a genuine label-shift site is wrongly flagged (and correction refused) in about 5% of runs; the check is a guard, not a proof. The permutation generator is seeded directly from `--seed` with no tuned constant, and on seeds 1 to 8 every label-shift site had p >= 0.2 and `clinic_cath` had p = 0.005. The trade-off is power: a shift confined to a small subgroup needs a large enough subgroup to be seen.
* **PPV is predicted for a fixed flagged set.** The deployed rule flags on uncorrected scores. The uncorrected and corrected PPV predictions are both evaluated on that same set and compared with the observed PPV, so the difference between them is only the prior correction.

## Testing

```bash
pytest -q
```

57 tests, no network, with `filterwarnings = ["error"]`. They cover the generator (class shares, documented feature rates, determinism), the calibration head, the estimators (hand-computed confusion matrices, the BBSE refusal, EM against the direct fit, bootstrap coverage of 0.85 for `clinic_a`), the invariance of sensitivity under pure label shift while PPV moves, the correction (NLL, ECE, predicted versus observed PPV), the diagnosis on seeds 1 to 3, the monitor's alert week, and the CLI output with ANSI codes stripped.

## Project layout

```text
src/prior_shift_monitor/
  simulate.py   seeded generator, sites, weekly stream, stratified source split
  model.py      classifier, calibration head, balanced hard predictions, confusion matrix
  estimate.py   CC, BBSE, EM, direct MLE, bootstrap intervals
  correct.py    posterior reweighting, culture rule, PPV and workload
  diagnose.py   energy-distance label-shift consistency check
  monitor.py    weekly estimates and the two-week alert rule
  metrics.py    NLL and expected calibration error
  cli.py        argparse command line
tests/          pytest suite
.github/workflows/ci.yml
```

## License

MIT. See `LICENSE`.

## Maintainer

Maintained by **Rukmini Singamaneni**, AI Product Engineer, with 3+ years of experience building AI solutions and cloud-native applications across healthcare and financial services.

- GitHub: [RukminiSingamaneni](https://github.com/RukminiSingamaneni)
- Email: [rukminisingamaneni03@gmail.com](mailto:rukminisingamaneni03@gmail.com)