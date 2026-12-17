from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def main() -> None:
    df = pd.read_csv(DATA / "train_test.csv")
    val = pd.read_csv(DATA / "validation.csv")
    df["rpm"] = df["posted_rate"] / df["distance"]

    print("\nDATASET SHAPES")
    print(f"train_test: {df.shape} | dates: {df['date'].min()} to {df['date'].max()}")
    print(f"validation: {val.shape} | dates: {val['date'].min()} to {val['date'].max()}")

    print("\nMISSING VALUES (TRAIN / VAL)")
    print(pd.DataFrame({"train_nulls": df.drop(columns=["rpm"]).isnull().sum(), "val_nulls": val.isnull().sum()}))

    print("\nDATA QUALITY ANOMALIES")
    print(f"Negative weights in train: {(df['weight'] <= 0).sum()} | in val: {(val['weight'] <= 0).sum()}")
    print(f"Corrupted rate outliers (rpm < 1.2 or > 4.0) in train: {((df['rpm'] < 1.2) | (df['rpm'] > 4.0)).sum()}")
    print(f"Mean within-day market_index std in train: {df.groupby('date')['market_index'].std().mean():.5f}")

    print("\nMONTHLY CORRELATION OF quote_signal WITH rpm (CLEAN ROWS)")
    clean = df[(df["rpm"] >= 1.2) & (df["rpm"] <= 4.0)]
    print(clean.groupby(clean["date"].str[:7]).apply(lambda g: g["quote_signal"].corr(g["rpm"]), include_groups=False))


if __name__ == "__main__":
    main()
