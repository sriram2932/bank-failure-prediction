# Bank failure risk scores

Model: logistic_regression. Alert threshold: 0.28.

Trained on made up sample data. Not a rating of any real bank.

| Bank | Probability | Band | Alert | What looks worse than typical |
|---|---:|---|---|---|
| WEAK-01 | 0.988 | severe | yes | Non-performing loan ratio (%) is 7.50, typical bank 2.05; Deposit outflow, last quarter (%) is 11.00, typical bank 0.03; Wholesale funding (% of funding) is 48.00, typical bank 17.63 |
| CRE-01 | 0.875 | severe | yes | Commercial real estate (% of loans) is 58.00, typical bank 17.41; Non-performing loan ratio (%) is 5.20, typical bank 2.05; Loan growth, year on year (%) is 18.00, typical bank 5.62 |
| WATCH-01 | 0.419 | high | yes | Wholesale funding (% of funding) is 30.00, typical bank 17.63; Commercial real estate (% of loans) is 28.00, typical bank 17.41; Loan growth, year on year (%) is 14.00, typical bank 5.62 |
| RUN-01 | 0.187 | watch | no | Deposit outflow, last quarter (%) is 24.00, typical bank 0.03; Liquid assets (% of assets) is 7.00, typical bank 21.84; Wholesale funding (% of funding) is 38.00, typical bank 17.63 |
| TYPICAL-01 | 0.040 | low | no | nothing stands out |
| STRONG-01 | 0.001 | low | no | nothing stands out |
