"""Load the PaySim CSV into a SQLite database (fraud.db) in chunks."""
import sqlite3, sys
import pandas as pd

csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/paysim.csv"
RENAME = {"nameOrig": "name_orig", "oldbalanceOrg": "old_balance_orig",
          "newbalanceOrig": "new_balance_orig", "nameDest": "name_dest",
          "oldbalanceDest": "old_balance_dest", "newbalanceDest": "new_balance_dest",
          "isFraud": "is_fraud", "isFlaggedFraud": "is_flagged_fraud"}

con = sqlite3.connect("fraud.db")
con.execute("DROP TABLE IF EXISTS transactions")
total = 0
for chunk in pd.read_csv(csv_path, chunksize=500_000):
    chunk = chunk.rename(columns=RENAME)
    chunk.to_sql("transactions", con, if_exists="append", index=False)
    total += len(chunk)
    print(f"loaded {total:,} rows")

con.execute("CREATE INDEX idx_type ON transactions(type)")
con.execute("CREATE INDEX idx_dest ON transactions(name_dest)")
con.execute("CREATE INDEX idx_step ON transactions(step)")
con.commit()
print("Done -> fraud.db")
