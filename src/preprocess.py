import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    in_path = "data/iris_raw.csv"
    if not os.path.exists(in_path):
        raise FileNotFoundError("Exécutez d'abord: python src/make_data.py")

    df = pd.read_csv(in_path)
    if "target" not in df.columns:
        raise ValueError("Colonne 'target' manquante.")

    X = df.drop(columns=["target"])
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    out = pd.DataFrame(X_scaled, columns=[f"{c}_scaled" for c in X.columns])
    out["target"] = y.values

    os.makedirs("data", exist_ok=True)
    out.to_csv("data/iris_processed.csv", index=False)
    print("[OK] data/iris_processed.csv généré")

if __name__ == "__main__":
    main()