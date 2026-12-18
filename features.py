"""Cleaning and feature engineering for the UCI credit-card default dataset."""
import numpy as np
import pandas as pd

TARGET = "default.payment.next.month"
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # PAY_0 = most recent month


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Merge undocumented EDUCATION / MARRIAGE codes into 'other' and drop the ID column."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df.drop(columns=["ID"], errors="ignore")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add utilisation, payment-to-bill, delinquency and repayment-trend features."""
    df = df.copy()
    limit = df["LIMIT_BAL"].replace(0, np.nan)
    df["UTIL_RECENT"] = (df["BILL_AMT1"] / limit).clip(-1, 3)
    df["UTIL_AVG"] = (df[BILL].mean(axis=1) / limit).clip(-1, 3)
    ratios = np.column_stack([
        np.where(df[b] > 0, df[p] / df[b].where(df[b] > 0), 1.0) for b, p in zip(BILL, PAID)
    ])
    df["PAY_TO_BILL_AVG"] = np.clip(ratios, 0, 2).mean(axis=1)
    df["MONTHS_LATE"] = (df[STATUS] > 0).sum(axis=1)
    df["MAX_DELAY"] = df[STATUS].max(axis=1)
    t = np.arange(6)[::-1]  # PAY_6 oldest -> PAY_0 newest
    x = t - t.mean()
    df["REPAY_TREND"] = (df[STATUS].values * x).sum(axis=1) / (x ** 2).sum()
    return df


if __name__ == "__main__":
    data = add_features(clean(pd.read_csv("data/UCI_Credit_Card.csv")))
    print(data.shape)
    print(data[["UTIL_RECENT", "PAY_TO_BILL_AVG", "MONTHS_LATE", "REPAY_TREND", TARGET]].corr()[TARGET].round(3))
