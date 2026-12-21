# Fraud & AML Transaction Analysis

Detects suspicious transactions in 6.36 million mobile-money transactions using **SQL rules** on a SQLite database and a **Random Forest model**, then compares how well each approach catches fraud.

## Data
**PaySim** (Kaggle: "Synthetic Financial Datasets For Fraud Detection", Edgar Lopez-Rojas). 6,362,620 transactions over a simulated 30 days, 8,213 labelled fraud cases. PaySim is a simulation built from real mobile-money logs, so it is realistic but is not raw bank data. The CSV is not included in this repo because of its size (download it from Kaggle and save it as `data/paysim.csv`).

## Run
```bash
pip install -r requirements.txt
python3 load_to_sqlite.py data/paysim.csv   # builds fraud.db (~25 seconds)
python3 fraud_analysis.py                    # rules + ML + charts (~1 minute)
```
SQL queries are in `sql/aml_rules.sql` (run in DB Browser for SQLite or any SQLite client).

## Key findings
- **All fraud sits in two transaction types.** TRANSFER and CASH_OUT contain every one of the 8,213 fraud cases; PAYMENT, CASH_IN and DEBIT have none. Fraud rate: 0.77% of TRANSFERs, 0.18% of CASH_OUTs.
- **Account-drain rule:** flagging transactions that move an account's entire balance to zero caught **97.5% of fraud with 100% precision** (8,008 alerts, all fraud).
- **A naive amount threshold performs badly:** flagging everything over 200,000 generated 1.2 million alerts at 0.5% precision. Fraud rate is highest for 500k+ transactions (1.23%) but a single threshold is not a usable control.
- **Time pattern:** fraud rate peaks around 3-6 AM (up to ~22% of transactions at hour 5) versus ~0.05% in the evening, partly because far fewer legitimate transactions occur overnight.
- **The dataset's built-in flag is weak:** `isFlaggedFraud` marked only 16 of 8,213 fraud cases.
- **ML model (Random Forest, 70/30 stratified split):** recall 99.5%, precision 100%, ROC-AUC 0.9986, PR-AUC 0.997. It misses 13 of 2,464 fraud cases in the test set.

| Rule (TRANSFER + CASH_OUT) | Alerts | True fraud | Precision | Recall |
|---|---|---|---|---|
| A: account drained | 8,008 | 8,008 | 1.000 | 0.975 |
| B: destination balance unchanged | 5,776 | 4,070 | 0.705 | 0.496 |
| C: amount > 200k | 1,197,669 | 5,471 | 0.005 | 0.666 |
| A and B combined | 3,912 | 3,912 | 1.000 | 0.476 |

## Method notes
- Legitimate transactions were downsampled (400k kept) to train faster. Metrics were re-weighted back to the true fraud rate (0.296% of TRANSFER/CASH_OUT) so precision is not inflated by the sampling.
- Features: amount, balances before/after, hour of day, and balance-error terms (`new_balance + amount - old_balance`).

## Limitations (read this)
- PaySim is simulated, and its fraud follows very regular patterns (fraudsters drain the account and the balance does not update correctly). That is why near-perfect scores are achievable here. **Real bank fraud is far messier**, with customer history, device, location and network signals, so these scores should not be expected in production.
- The balance-error features make detection easy in this dataset; a production model would also need to avoid relying on fields that leak the outcome.
- Real AML work includes KYC data, sanctions screening and investigator workflow, which are out of scope here.

## Tools
Python (pandas, scikit-learn, matplotlib), SQL (SQLite), Git
