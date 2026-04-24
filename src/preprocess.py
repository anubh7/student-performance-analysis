import pandas as pd
import numpy as np


def load_dataset(filepath="data/student_dataset.csv"):
    """Load dataset from CSV file and display basic info."""
    print("=" * 55)
    print("           STEP 1: LOADING DATASET")
    print("=" * 55)

    df = pd.read_csv(filepath)

    print(f"\n✅ Dataset loaded successfully!")
    print(f"\n📋 First 5 rows:")
    print(df.head().to_string(index=False))
    print(f"\n📐 Shape     : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📊 Columns   : {list(df.columns)}")
    print(f"\n📝 Data Types:\n{df.dtypes.to_string()}")

    return df


def handle_missing_values(df):
    """Identify and fill missing values."""
    print("\n" + "=" * 55)
    print("        STEP 2A: HANDLING MISSING VALUES")
    print("=" * 55)

    print(f"\n🔍 Missing values before cleaning:")
    print(df.isnull().sum().to_string())

    # Fill missing Marks with mean
    marks_mean = df["Marks"].mean()
    df["Marks"] = df["Marks"].fillna(round(marks_mean, 2))
    print(f"\n✅ Filled missing Marks with mean: {marks_mean:.2f}")

    # Fill missing StudyHours with median
    study_median = df["StudyHours"].median()
    df["StudyHours"] = df["StudyHours"].fillna(study_median)
    print(f"✅ Filled missing StudyHours with median: {study_median:.2f}")

    # Fill missing Attendance with median
    att_median = df["Attendance"].median()
    df["Attendance"] = df["Attendance"].fillna(att_median)
    print(f"✅ Filled missing Attendance with median: {att_median:.2f}")

    print(f"\n🔍 Missing values after cleaning:")
    print(df.isnull().sum().to_string())

    return df


def remove_outliers(df):
    """Remove rows where StudyHours > 15 or Marks > 100."""
    print("\n" + "=" * 55)
    print("         STEP 2B: REMOVING OUTLIERS")
    print("=" * 55)

    before = len(df)
    df = df[df["StudyHours"] <= 15]
    df = df[df["Marks"] <= 100]
    after = len(df)

    print(f"\n🗑️  Removed {before - after} outlier row(s).")
    print(f"✅  Remaining records: {after}")

    return df.reset_index(drop=True)


def feature_engineering(df):
    """Create Performance label and EffortScore."""
    print("\n" + "=" * 55)
    print("        STEP 3: FEATURE ENGINEERING")
    print("=" * 55)

    # Performance category
    def categorize(marks):
        if marks >= 80:
            return "Excellent"
        elif marks >= 60:
            return "Good"
        else:
            return "Needs Improvement"

    df["Performance"] = df["Marks"].apply(categorize)

    # EffortScore
    df["EffortScore"] = round(df["StudyHours"] * df["Attendance"], 2)

    print("\n✅ Created 'Performance' column:")
    print(df["Performance"].value_counts().to_string())
    print(f"\n✅ Created 'EffortScore' = StudyHours × Attendance")
    print(f"   Sample EffortScore range: {df['EffortScore'].min():.2f} – {df['EffortScore'].max():.2f}")

    return df