import math
import numpy as np
import pandas as pd
from src.utils.versioning import save_versioned_csv
from src.utils.config import PROCESSED_DATA_DIR

def build_features(df, drift=False):
    df = df.copy()
    np.random.seed(42)

    # ----------------------------
    # Base Feature Engineering
    # ----------------------------
    if "year" in df.columns:
        df["year_squared"] = df["year"] ** 2

    if "Income" in df.columns:
        df["log_income"] = df["Income"].apply(
            lambda x: 0 if x <= 0 else math.log(x)
        )

    # ----------------------------
    # INTENTIONAL DATA DRIFT
    # ----------------------------
    if drift:

        # Income drift (inflation + market change)
        if "Income" in df.columns:
            df["Income"] = (
                df["Income"] * 1.15 +
                np.random.normal(0, 3000, len(df))
            )

        # Savings-related columns
        savings_drift_map = {
            "Potential_Savings_Groceries": (300, 120),
            "Potential_Savings_Utilities": (250, 100),
            "Potential_Savings_Transport": (200, 180),
            "Potential_Savings_Entertainment": (600, 250),
            "Potential_Savings_Education": (400, 200),
            "Potential_Savings_Healthcare": (350, 150),
            "Potential_Savings_Eating_Out": (700, 300),
            "Potential_Savings_Miscellaneous": (500, 220),
        }

        for col, (mean_shift, noise) in savings_drift_map.items():
            if col in df.columns:
                df[col] = df[col] + np.random.normal(
                    loc=mean_shift,
                    scale=noise,
                    size=len(df)
                )

        # Lifestyle / discretionary spending
        if "Miscellaneous" in df.columns:
            df["Miscellaneous"] = df["Miscellaneous"] * 1.1

        # Transport volatility
        if "Transport" in df.columns:
            df["Transport"] = df["Transport"] + np.random.normal(
                0, 500, len(df)
            )

        # Entertainment surge
        if "Entertainment" in df.columns:
            df["Entertainment"] = df["Entertainment"] * 1.2

        # Utilities inflation
        if "Utilities" in df.columns:
            df["Utilities"] = df["Utilities"] * 1.08

        # Recompute derived feature after drift
        if "Income" in df.columns:
            df["log_income"] = df["Income"].apply(
                lambda x: 0 if x <= 0 else math.log(x)
            )

    # ----------------------------
    # Save versioned output
    # ----------------------------
    save_versioned_csv(
        df=df,
        output_dir=PROCESSED_DATA_DIR,
        base_name="features"
    )

    return df


def main():
    # Load previous stable version
    df = pd.read_csv(PROCESSED_DATA_DIR / "features_v3.csv")

    # Generate next version WITH DRIFT
    build_features(df, drift=True)


if __name__ == "__main__":
    main()
