# Bank Failure Prediction

I wanted to see whether a handful of bank ratios can flag a failing bank early, and how honest the numbers look when you do the machine learning properly. So I built a small model that estimates failure risk from capital, asset quality, liquidity and funding ratios.

The banks are made up. All 1,500 of them. I generated them from a known risk formula plus noise, because real bank failure data is rare, messy and mostly not public. This is a learning project. It is not a rating of any real bank, it uses no live data, and it is not financial advice.

## What it does

- Generates a sample dataset of 1,500 made up banks, each with ten ratios and a failed or survived label. 230 failed, which is 15.3%. That is far higher than real life. I kept it high on purpose, because a model cannot learn from a handful of failures, but it means the probabilities only make sense inside this sample.
- Splits the data properly: 900 train, 300 validation, 300 test, stratified so each part has the same failure rate.
- Compares three models with 5-fold cross-validation on the training part: logistic regression (with its C picked by an inner cross-validation grid), a random forest, and gradient boosting.
- Picks the winner and the alert threshold on the validation part only, refits the winner on train plus validation, and scores the test part once at the end.
- Scores new banks from a CSV or a single JSON object, riskiest first, with a risk band, an alert flag, and a plain note on which ratios look worse than the typical bank in training.
- Refuses ratios outside plausible ranges instead of guessing. A CET1 ratio of 99% is a data error, not a strong bank.

The ten ratios: CET1 capital ratio, leverage ratio, non-performing loan ratio, loan growth, deposit outflow last quarter, liquid assets, return on assets, cost to income ratio, wholesale funding share, and commercial real estate share of loans.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 scripts/demo.py
python3 -m bank_failure_prediction train
python3 -m bank_failure_prediction score
python3 -m bank_failure_prediction score --format markdown
python3 -m bank_failure_prediction validate
python3 -m bank_failure_prediction generate --count 1500 --seed 42
```

Score one bank by hand:

```bash
python3 -m bank_failure_prediction score-one --json '{"cet1_ratio_pct": 7.8, "leverage_ratio_pct": 3.9, "npl_ratio_pct": 7.5, "loan_growth_pct": 22, "deposit_outflow_pct": 11, "liquid_assets_pct": 9, "roa_pct": -0.6, "cost_income_pct": 82, "wholesale_funding_pct": 48, "cre_exposure_pct": 42}'
```

Exit code 0 means fine, 2 means bad input. Scoring a risky bank is a finding, not an error, so it still exits 0. Training takes about 20 seconds, mostly the cross-validation.

Run the tests with `pip install -r requirements-dev.txt` and then `python3 -m pytest`. There are 43 tests. One of them trains all three models end to end, so the suite takes about 20 seconds too.

## The results, as they came out

| Model | CV PR-AUC (train) | Validation PR-AUC | Validation ROC-AUC | Validation Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.801 | 0.813 | 0.945 | 0.063 |
| Random forest | 0.761 | 0.759 | 0.925 | 0.073 |
| Gradient boosting | 0.753 | 0.700 | 0.912 | 0.088 |

Logistic regression won on validation PR-AUC, which is the metric I trust here. Failures are the minority, so precision and recall on the failures matter more than overall accuracy. Saying every bank survives would be 84.7% accurate on the test set and catch nothing.

The alert threshold came from the validation set: 0.28, the value that gave the best F1 there. Then I refit logistic regression on train plus validation and scored the test set once:

- Test PR-AUC 0.857, against a baseline of 0.153 for always guessing the failure rate.
- Test ROC-AUC 0.947.
- Test Brier score 0.053, against 0.130 for always guessing the failure rate. Lower is better.
- At the 0.28 threshold: precision 0.679, recall 0.783, F1 0.727. It caught 36 of the 46 test failures, with 17 false alarms.

One honest wrinkle. On the test set, a threshold of 0.5 would have given a higher F1 (0.765, catching 31 failures with only 4 false alarms). I did not switch to it. Picking the threshold on the test set is cheating, and for an early warning tool, catching 36 failures with more false alarms is arguably the better trade anyway. A supervisor would rather look at a healthy bank than miss a dying one.

Calibration on the test set, in fifths:

| Banks | Mean predicted | Actual failure rate |
|---:|---:|---:|
| 60 | 0.003 | 0.000 |
| 60 | 0.014 | 0.017 |
| 60 | 0.042 | 0.017 |
| 60 | 0.133 | 0.117 |
| 60 | 0.596 | 0.617 |

That is decent. When the model says about 60%, about 62% actually failed. When it says under 5%, almost none did. The middle is a bit overconfident, which is normal.

## What the model leans on

Permutation importance on the validation set, measured as the PR-AUC drop when one ratio is shuffled:

| Ratio | PR-AUC drop |
|---|---:|
| Leverage ratio | 0.120 |
| Non-performing loan ratio | 0.103 |
| Commercial real estate share | 0.073 |
| CET1 capital ratio | 0.055 |
| Return on assets | 0.044 |
| Loan growth | 0.031 |
| Liquid assets | 0.027 |
| Wholesale funding share | 0.017 |
| Cost to income ratio | 0.002 |
| Deposit outflow | -0.002 |

Two things surprised me. Deposit outflow looks useless to the model even though I put it in the generating formula, because weak banks in the sample also tend to have bad capital, bad loans and thin liquidity, so the other ratios already carry the same signal. Cost to income is similar. Importance here means "what this model still needs given the rest", not "what matters in real life". A real deposit run can kill a bank in days, whatever the model says. You can see that in the sample scoring below, where RUN-01 loses 24% of its deposits in a quarter and only scores 0.187. I would not trust that, and neither should you. It is the clearest limit of learning from ratios alone.

The other lesson was about class weighting. My first version used balanced class weights to help with the minority class. Ranking barely changed, but every probability came out far too high and the alert threshold landed at 0.82. A risk score that is badly calibrated is worse than useless, so I took the weighting out. The calibration table above is the result.

## Scoring the sample banks

`data/score_input.csv` has six hand made banks. After training:

| Bank | Probability | Band | Alert |
|---|---:|---|---|
| WEAK-01 | 0.988 | severe | yes |
| CRE-01 | 0.875 | severe | yes |
| WATCH-01 | 0.419 | high | yes |
| RUN-01 | 0.187 | watch | no |
| TYPICAL-01 | 0.040 | low | no |
| STRONG-01 | 0.001 | low | no |

WEAK-01 is weak everywhere at once: CET1 7.8%, bad loans 7.5%, deposits leaving, heavy wholesale funding. CRE-01 is the concentrated lender, with 58% of loans in commercial real estate. STRONG-01 is the boring bank, and boring is good.

## How the sample data was made

Each bank gets a hidden weakness score. It shifts several ratios at once, the way a badly run bank tends to be weak in more than one place. Then the failure label is drawn from a probability that depends on the ten ratios plus that hidden weakness.

The hidden part matters. Real failures also turn on things a ratio table does not show, like fraud, one very large borrower, or a sudden run. Because part of the risk is hidden from the features, no model can score perfectly on this data. That cap is deliberate. A model that scores 0.99 on made up data has usually just memorised the formula.

## Honest limits

- The data is synthetic and the failure rate is far higher than real life. Nothing here transfers to a real bank as a number.
- One snapshot per bank. Real early warning watches ratios move over time, and the speed of change often matters more than the level.
- No country, size, business model or management quality. A small lender and a global bank with the same ratios are not the same risk.
- The generating formula is a simple weighted sum, which favours logistic regression. That is likely why the simple model beat the trees. On real data the ranking could flip.
- The driver notes compare a bank with the typical bank in training. That says what looks off. It does not say what will cause a failure.
- The saved model file is not in the repo. Run the train command and it writes `models/model.joblib` and `models/metrics.json`. Copies of the metrics and sample outputs are in `examples/`.

## Use it as a library

```python
from bank_failure_prediction import generate_banks, train

result = train(generate_banks(1500, seed=42))
print(result.model_name, result.threshold)
print(result.report["test"])
```

## Layout

- `bank_failure_prediction/data.py` generates and loads the sample banks, and validates ratios.
- `bank_failure_prediction/model.py` does the split, cross-validation, model choice, threshold and final test score.
- `bank_failure_prediction/report.py` formats scores and the training report.
- `bank_failure_prediction/cli.py` is the command line: generate, train, score, score-one, validate.
- `data/sample_banks.csv` is the 1,500 bank training set. `data/score_input.csv` is the six hand made banks.
- `examples/` holds the training report, the sample scores and the metrics from the run quoted above.
- `tests/` has 43 tests covering generation, loading, validation, splits, metrics, the full training run and the CLI.

MIT licence. Built by Sriram Balasubramanian as part of a daily repo portfolio.
