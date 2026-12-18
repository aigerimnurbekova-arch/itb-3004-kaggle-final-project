# Project report

## Submission details

- Project title: Predicting credit card default, and why balancing the classes harms the risk estimates
- Target level (A, B, or D): A
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset
- Repository URL: https://github.com/aigerimnurbekova-arch/itb-3004-kaggle-final-project

**Result.** On 6,000 clients the models never saw, a gradient-boosting model ranks future defaulters with a ROC AUC of 0.787. A rule based only on the client's September repayment status reaches 0.708. The predicted risks are also close to calibrated: across the test set the average predicted risk is 22.4%, and the actual default rate is 22.1%.

## Prediction task and data

**Question.** What is the probability that a credit card client will default on next month's payment?

**Intended use.** A bank risk team could use the probability to set credit limits or to decide whom to contact early. Expected losses are computed from the probability itself, so the probabilities must be correct, not only the ranking of clients. That is why this project measures calibration as well as AUC.

- **Target:** `default payment next month` (1 = default). This is binary classification.
- **Unit of observation:** one client of a bank in Taiwan, observed from April to September 2005.
- **Size:** 30,000 clients. 6,636 of them (22.1%) defaulted.
- **Licence:** the Kaggle copy is CC0 (public domain). The original [UCI page](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) publishes the data under CC BY 4.0.
- **Access:** `src/data.py` downloads the UCI file without a login and checks its checksum. The Kaggle copy holds the same 30,000 rows as a CSV file; the scripts read the UCI `.xls` file. No data are committed to this repository.

## Data preparation and split

**Data issues**

| Issue | What we did |
|---|---|
| Education code 0 is undocumented, codes 5 and 6 are "unknown" on Kaggle (UCI defines only 1–4), and marriage code 0 is undocumented | Merged into "other": 345 clients for education, 54 for marriage. This is our choice |
| Repayment status uses −2 and 0, which the description does not define. It defines −1 as "paid duly" and 1–9 as months of delay | Kept as numbers. The default rate is flat for codes −2, −1 and 0 (13%, 17%, 13%) and rises steeply from 1 (34%) and 2 (69%). Trees can split the codes in any way, but for logistic regression this is an assumption |
| The September status column is named `PAY_0`; there is no `PAY_1` | Kept the names and noted the month for each column |
| 590 clients have a negative September bill (an overpayment), and 866 have no bill in any month | Kept. Amounts are transformed by sign × log(1 + \|x\|) |
| Money amounts are heavy-tailed (credit limit up to 1,000,000 NT$) | Same transform. It matters for the linear model; tree models are unaffected |
| 35 rows are exact copies of another row, apart from the ID | Kept: they may be different clients with the same values |
| No empty cells | Nothing to impute |
| 22% defaulters | Kept the original ratio. Whether to correct it is the subject of the A-level experiment |

**Features.** 22 inputs: education, marital status, age, credit limit, and for each of the last six months the repayment status, bill amount and amount paid. `SEX` is not used as a feature, because lenders should not score clients on it. It is used only to compare errors between groups.

**Split.** A stratified random split puts 24,000 clients in development and 6,000 in a test set, with the default rate equal in both (22.1%). Each row is a different client and all rows cover the same months, so there is no time order or client group to keep together. Development data are divided into five stratified folds for every comparison. The seed is 2026.

**Leakage checks**

- The target is never an input. The repayment columns end in September; the target is October's payment.
- Encoding, scaling and transforms are fitted inside each training fold. In the A-level experiment, resampling is applied to training folds only, never to validation data.
- Tests in `tests/test_data.py` check that the split and the folds do not overlap.
- The test set was scored once, after the model and settings were fixed.

## Metric, baseline, and experiments

**Metric.** ROC AUC, higher is better. It measures how well the model ranks defaulters above non-defaulters and does not depend on a cut-off. Because the probabilities matter, we also report:

- **Calibration intercept:** 0 is ideal; below 0 means predicted risks are too high.
- **Calibration slope:** 1 is ideal; below 1 means predictions are too extreme, above 1 too cautious.
- **Brier score:** mean squared error of the probability, lower is better.
- **Log loss:** lower is better.

**Baselines.** "Base rate" gives every client the training default rate. "September status only" is a logistic regression on the latest repayment status alone.

**Model families.** Logistic regression (linear), histogram gradient boosting (an ensemble of shallow trees built one after another) and a random forest (trees built independently and averaged). All receive one-hot categories, log-transformed amounts and standardised numbers.

**Best setting of each family, validation AUC by fold**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Boosting, learning rate 0.02** | 0.781 | 0.782 | 0.785 | 0.788 | 0.778 | **0.783** | 0.004 |
| Random forest, min. 50 rows per leaf | 0.776 | 0.780 | 0.785 | 0.790 | 0.780 | 0.782 | 0.005 |
| Logistic regression, C = 1 | 0.733 | 0.746 | 0.747 | 0.752 | 0.739 | 0.743 | 0.008 |
| Baseline: September status only | 0.675 | 0.689 | 0.691 | 0.690 | 0.680 | 0.685 | 0.007 |
| Baseline: base rate | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 |

All 13 trained configurations are in [results/validation.csv](results/validation.csv).

![Validation AUC by model, with single folds as small dots](results/figures/validation.png)

**One modelling choice at a time**

| Change | Mean AUC | SD |
|---|---:|---:|
| Boosting reference (learning rate 0.05, 15 leaves) | 0.781 | 0.006 |
| Learning rate 0.02 | 0.783 | 0.004 |
| Learning rate 0.1 | 0.779 | 0.007 |
| 7 leaves | 0.782 | 0.005 |
| 31 leaves | 0.780 | 0.006 |
| Without the six repayment-status columns | 0.734 | 0.005 |
| Logistic regression reference (log amounts, C = 1) | 0.743 | 0.008 |
| Raw amounts instead of log | 0.720 | 0.008 |
| C = 0.01 | 0.743 | 0.008 |

Two choices matter. Repayment history is the strongest signal: removing it costs boosting 0.047 AUC. For the linear model, log-transforming amounts adds 0.023. The tree settings change AUC by less than its spread across folds.

**Selection.** We chose boosting with learning rate 0.02 because it has the highest mean validation AUC. The random forest is practically tied: 0.0009 behind on average, ahead in 2 of 5 folds. Both trees beat logistic regression in every fold, by about 0.04, which suggests the relationships are not linear. For example, default risk jumps between repayment codes 0 and 2.

## Final result and limitations

The selected model was retrained on all 24,000 development clients and scored once on the 6,000 test clients.

| Model | AUC | Brier | Log loss | Cal. intercept | Cal. slope | Mean predicted |
|---|---:|---:|---:|---:|---:|---:|
| **Boosting** | **0.787** | 0.134 | 0.426 | −0.02 | 1.07 | 22.4% |
| Baseline: September status only | 0.708 | 0.146 | 0.468 | −0.01 | 1.11 | 22.3% |
| Baseline: base rate | 0.500 | 0.172 | 0.528 | 0.00 | n/a (constant) | 22.1% |

The actual default rate in the test set is 22.1%. The calibration slope of 1.07 means the predictions are slightly too cautious: high risks are a little too low and low risks a little too high. Single risk deciles differ from the observed rate by up to 4 percentage points. Boosting improves AUC over the September-status rule by 0.079 (95% interval 0.063 to 0.093, from 2,000 bootstrap resamples of test clients). Among the 10% of clients with the highest predicted risk, 69.7% defaulted.

![Predicted risk against observed default rate on the test set](results/figures/test_calibration.png)

**Errors by group (test set)**

| Group | Clients | Defaults | Observed rate | Mean predicted | AUC |
|---|---:|---:|---:|---:|---:|
| Female | 3,642 | 776 | 21.3% | 21.6% | 0.789 |
| Male | 2,358 | 551 | 23.4% | 23.7% | 0.784 |
| Credit limit up to 50k | 1,529 | 496 | 32.4% | 31.5% | 0.728 |
| Credit limit over 240k | 1,442 | 190 | 13.2% | 15.2% | 0.798 |
| Education "other" | 91 | 10 | 11.0% | 8.4% | 0.549 |
| Late in September | 1,404 | 728 | 51.9% | 49.0% | 0.709 |
| Not late in September | 4,596 | 599 | 13.0% | 14.3% | 0.674 |

The model works equally well for women and men, even without the sex column. It ranks clients with small credit limits less well (AUC 0.728) than those with large limits (0.798). For clients with limits over 240k it predicts 15.2% risk against an actual rate of 13.2%. The "other" education group has only 91 clients and 10 defaults, so its AUC of 0.549 is too uncertain to interpret. All groups, including age bands, are in [results/test_groups.csv](results/test_groups.csv).

![Test AUC by credit limit and education](results/figures/test_groups.png)

**Failure case.** The model misses defaulters who look healthy. 410 of the 1,327 test defaulters received a predicted risk below 20%, and 97% of those 410 were not late in September. One example: a 26-year-old with a limit of 270,000 NT$, no delay, and a September payment larger than the bill, was given 3% risk and defaulted. The data contain no income, job or account-balance information that could warn about such cases.

**Limitations**

- The data come from one bank in one country over six months in 2005. The model may not transfer to other times or markets.
- A random split cannot show how the model ages. A later period would be a stricter test, but the data cover only one.
- The meaning of repayment codes −2 and 0 is undocumented. We treat all codes as ordered numbers, although −1 ("paid duly") has a higher default rate than 0. This mainly limits the linear model.
- The settings were chosen on the same five folds reported above, so validation scores are slightly optimistic. The test score is not affected.

**Kaggle result link:** N/A. This is a public dataset without a competition or leaderboard.

## Reproduction steps

Tested with Python 3.12 on macOS (Apple silicon).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

`bash run_all.sh` runs the tests and then these scripts in order. The full run takes a few minutes on 8 cores.

| Step | Script | Output in `results/` |
|---|---|---|
| 1 | `src/validate.py` | `validation.csv`, `validation_runs.csv`, `selected.json` |
| 2 | `src/paper_experiment.py` | `paper_runs.csv`, `paper_summary.csv`, `paper_checks.csv` |
| 3 | `src/final_test.py` | `test*.csv`, `test_gain.json` |
| 4 | `src/plots.py` | `figures/` |

The data download automatically to `data/raw/`. Seeds: 2026 for the split and folds and 0 for models in steps 1 and 3. In step 2, seeds 0–2 drive resampling, the models and thinning of training folds; validation folds are thinned with seeds 100–102.

## Sources and assistance

- **Data:** Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Introduced in Yeh, I.-C. and Lien, C.-H. (2009), "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", *Expert Systems with Applications*.
- **Paper:** cited in the last section.
- **Libraries:** NumPy, pandas, SciPy, scikit-learn, imbalanced-learn (resampling and SMOTE), xlrd, joblib and Matplotlib. Versions are in [requirements.txt](requirements.txt).
- **AI assistance:** Claude Code (Anthropic) wrote the code, ran the experiments and drafted this report and the defence materials at the student's request.
- No Kaggle notebooks or other external code were used.

## Defence materials

- Slides: [defence/slides.pptx](defence/slides.pptx), also as [PDF](defence/slides.pdf)

## Related machine learning paper (A level)

**Citation.** van den Goorbergh, R., van Smeden, M., Timmerman, D. and Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association*, 29(9), 1525–1534. https://doi.org/10.1093/jamia/ocac093

**Research question.** Does correcting class imbalance by resampling improve logistic regression models that predict risk?

**Method.** The authors compare no correction with random undersampling, random oversampling and SMOTE. They use standard and ridge logistic regression in a simulation (event rates of 30%, 10% and 1%) and in a case study of ovarian cancer diagnosis. They measure AUC, calibration, and sensitivity and specificity at a 0.5 cut-off.

**Key finding.** The corrections did not raise AUC, and they made the models badly calibrated, strongly overestimating the risk of the minority class. In the case study the calibration intercept fell from about 0.06 to between −1.32 and −1.50. Moving the cut-off of the uncorrected model gave similar sensitivity and specificity.

**Limitation.** Only logistic regression was studied; flexible models such as random forests and neural networks were outside the paper's scope.

**Idea we adapted.** We applied the same three corrections to training folds of our data. We tested logistic regression, as in the paper, and boosting, which the paper did not test. We also repeated two of its comparisons: the uncorrected model with the cut-off moved to the training default rate, and the corrected models after recalibrating their intercept on the training data. The code is in [src/paper_experiment.py](src/paper_experiment.py).

**Hypotheses, fixed before the run**

1. No correction raises AUC by more than 0.005 on average.
2. Every correction gives a calibration intercept below −0.5 in all five folds and a worse Brier score.

**Change in conditions.** Defaults are rarer in many credit portfolios than in this dataset. We removed random defaulters from both training and validation folds until they made up 5% of rows. The paper found the harm grows as events become rarer, so we expected more negative intercepts. Each result is averaged over three seeds.

**Result (mean over 5 folds)**

| Data | Model | Method | AUC | Cal. intercept | Mean predicted | Brier |
|---|---|---|---:|---:|---:|---:|
| 22% defaulters | Logistic | None | 0.743 | 0.00 | 22.1% | 0.143 |
| | | Undersampling | 0.746 | −1.26 | 44.9% | 0.199 |
| | | Oversampling | 0.746 | −1.25 | 44.8% | 0.199 |
| | | SMOTE | 0.745 | −1.25 | 44.7% | 0.199 |
| | Boosting | None | 0.783 | 0.00 | 22.1% | 0.134 |
| | | Undersampling | 0.781 | −1.25 | 43.4% | 0.183 |
| | | Oversampling | 0.782 | −1.21 | 42.7% | 0.180 |
| | | SMOTE | 0.775 | −0.93 | 37.8% | 0.161 |
| 5% defaulters | Logistic | None | 0.736 | 0.01 | 5.0% | 0.045 |
| | | Undersampling | 0.738 | −2.98 | 41.6% | 0.198 |
| | | Oversampling | 0.741 | −2.95 | 41.3% | 0.195 |
| | | SMOTE | 0.740 | −2.96 | 41.2% | 0.196 |
| | Boosting | None | 0.772 | 0.01 | 5.0% | 0.043 |
| | | Undersampling | 0.765 | −2.94 | 39.7% | 0.185 |
| | | Oversampling | 0.770 | −2.75 | 35.5% | 0.158 |
| | | SMOTE | 0.743 | −2.13 | 25.7% | 0.097 |

All metrics, including the recalibrated models and per-fold checks, are in [results/paper_summary.csv](results/paper_summary.csv) and [results/paper_checks.csv](results/paper_checks.csv).

![AUC, calibration intercept and overestimation by correction method](results/figures/paper.png)

**Hypothesis 1 (AUC): met with 22% defaulters, not met in one case with 5%.** With 22% defaulters the largest average gain is 0.003, and no fold gains more than 0.005. With 5% defaulters, oversampling raised the AUC of logistic regression by 0.0051 on average, just over our threshold. Two of five folds were above 0.005 for oversampling and two for SMOTE. So by our own rule the hypothesis fails in that case. In practice the gain is tiny: it is smaller than the spread between folds and far smaller than the gap to boosting (0.03). For boosting, every correction lowered AUC, and SMOTE lowered it by 0.029 with 5% defaulters.

**Hypothesis 2 (calibration): supported.** Every correction, for both models and both conditions, gave an intercept below −0.5 in all five folds and a worse Brier score in all five folds. With 22% defaulters, corrected models predicted an average risk of 38–45% for a group where 22% defaulted.

**Robustness check: rarer defaults.** As the paper predicts, the harm grows. Intercepts fell from −0.9 to −1.26 with all data to −2.1 to −3.0 with 5% defaulters, and with 5% defaulters the corrected models predicted average risks of 26–42%, five to eight times the true rate.

**The paper's suggested alternatives also hold here.**

- Moving the cut-off of the uncorrected logistic model to the training default rate (22%) gave sensitivity 62.6% and specificity 76.3%. Undersampling with a 0.5 cut-off gave 62.5% and 76.1%. Resampling only moved the cut-off, at the price of wrong probabilities.
- The paper also found that corrections lowered the calibration slope. For logistic regression this holds here: with 5% defaulters the slope fell from 0.96 to 0.82–0.85. For boosting the slope stayed near 1 (0.99–1.01), which differs from the paper.
- Recalibrating the intercept on the training data brought every corrected model back to an intercept near 0. Its AUC stays where the correction left it, so it was not better than using no correction.

**Where we agree with the paper.** Resampling does not improve ranking and makes the probabilities wrong, and the effect is stronger when events are rarer.

**Where we go beyond it.**

- The finding holds for gradient boosting, which the paper did not test.
- For boosting, SMOTE also hurt ranking, which the paper did not report for logistic regression. One possible reason: synthetic points between neighbours blur the sharp jumps between repayment codes that trees rely on.
- Credit data differ from the paper's medical data, so the result is not specific to one field.

**Limits of this experiment.** We did not retune model settings after resampling, so a retuned corrected model might do somewhat better. SMOTE interpolates one-hot columns, creating values between categories. Thinning to 5% defaulters makes the minority class smaller in absolute terms as well as rarer.
