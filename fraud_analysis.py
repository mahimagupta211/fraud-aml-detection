"""Rule-based AML checks (SQL) + ML fraud model (scikit-learn) on the PaySim database."""
import sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score)

con = sqlite3.connect("fraud.db")
q = lambda s: pd.read_sql(s, con)

print("=== FRAUD BY TYPE ===")
by_type = q("""SELECT type, COUNT(*) txns, SUM(is_fraud) fraud,
               ROUND(100.0*SUM(is_fraud)/COUNT(*),3) fraud_rate_pct
               FROM transactions GROUP BY type ORDER BY fraud DESC""")
print(by_type.to_string(index=False))

# ---- Rule performance ----
SCOPE = "type IN ('TRANSFER','CASH_OUT')"
RULES = {
    "A: account drained": "old_balance_orig > 0 AND new_balance_orig = 0 AND amount = old_balance_orig",
    "B: dest balance unchanged": "amount > 0 AND old_balance_dest = 0 AND new_balance_dest = 0",
    "C: amount > 200k": "amount > 200000",
    "A and B combined": "old_balance_orig > 0 AND new_balance_orig = 0 AND amount = old_balance_orig "
                        "AND old_balance_dest = 0 AND new_balance_dest = 0",
}
total_fraud = q(f"SELECT SUM(is_fraud) f FROM transactions WHERE {SCOPE}").f[0]
rows = []
for name, cond in RULES.items():
    r = q(f"SELECT COUNT(*) flagged, COALESCE(SUM(is_fraud),0) tp FROM transactions WHERE {SCOPE} AND {cond}").iloc[0]
    rows.append([name, int(r.flagged), int(r.tp),
                 r.tp / r.flagged if r.flagged else 0, r.tp / total_fraud if total_fraud else 0])
rules = pd.DataFrame(rows, columns=["rule", "flagged", "true_fraud", "precision", "recall"]).round(3)
print("\n=== RULE PERFORMANCE (TRANSFER + CASH_OUT) ===")
print(rules.to_string(index=False))
rules.to_csv("output/rule_performance.csv", index=False)

# ---- ML model ----
df = q(f"""SELECT step, type, amount, old_balance_orig, new_balance_orig,
           old_balance_dest, new_balance_dest, is_fraud
           FROM transactions WHERE {SCOPE}""")
legit_total = int((df.is_fraud == 0).sum())
LEGIT_KEEP = 400_000
scale = 1.0
if legit_total > LEGIT_KEEP:  # keep all fraud, downsample legit for speed
    df = pd.concat([df[df.is_fraud == 1], df[df.is_fraud == 0].sample(LEGIT_KEEP, random_state=0)])
    scale = legit_total / LEGIT_KEEP   # each kept legit row stands for `scale` real rows
df["hour"] = df.step % 24
df["err_orig"] = df.new_balance_orig + df.amount - df.old_balance_orig
df["err_dest"] = df.old_balance_dest + df.amount - df.new_balance_dest
df["is_transfer"] = (df.type == "TRANSFER").astype(int)
feats = ["amount", "old_balance_orig", "new_balance_orig", "old_balance_dest",
         "new_balance_dest", "hour", "err_orig", "err_dest", "is_transfer"]
X, y = df[feats], df.is_fraud
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample",
                               min_samples_leaf=3, n_jobs=-1, random_state=42).fit(Xtr, ytr)
proba = model.predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)
print("\n=== ML MODEL (Random Forest) ===")
print(classification_report(yte, pred, digits=3))
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(yte, pred))
print(f"ROC-AUC: {roc_auc_score(yte, proba):.4f} | PR-AUC: {average_precision_score(yte, proba):.4f}")

# Prevalence-adjusted metrics: re-weight legit rows so the test set mirrors real fraud rates
w = np.where(yte == 1, 1.0, scale)
tn, fp, fn, tp = confusion_matrix(yte, pred, sample_weight=w).ravel()
print("\n=== PREVALENCE-ADJUSTED (true fraud rate in TRANSFER/CASH_OUT) ===")
print(f"Fraud rate in scope: {y.sum() / (y.sum() + legit_total):.3%}")
print(f"Precision: {tp / (tp + fp):.3f} | Recall: {tp / (tp + fn):.3f} | "
      f"False positives per 1,000 alerts: {1000 * fp / (tp + fp):.1f}")

imp = pd.Series(model.feature_importances_, index=feats).sort_values()
imp.plot(kind="barh", title="Feature importance", figsize=(7, 4))
plt.tight_layout(); plt.savefig("output/feature_importance.png", dpi=120); plt.close()
by_type.set_index("type").fraud.plot(kind="bar", title="Fraud count by type", figsize=(6, 4))
plt.tight_layout(); plt.savefig("output/fraud_by_type.png", dpi=120)
print("\nSaved charts + rule_performance.csv to output/")
