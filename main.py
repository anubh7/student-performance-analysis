import sys
import os

# Allow imports from src/ folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_dataset, handle_missing_values, remove_outliers, feature_engineering
from analysis import (
    basic_statistics,
    top_students,
    low_performers,
    studyhours_vs_marks,
    attendance_vs_marks,
    group_analysis,
    extract_insights,
)


def main():
    print("\n" + "=" * 55)
    print("   🎓 STUDENT PERFORMANCE ANALYSIS SYSTEM 🎓")
    print("=" * 55)

    # ── PREPROCESSING ──────────────────────────────────────
    df = load_dataset("data/student_dataset.csv")
    df = handle_missing_values(df)
    df = remove_outliers(df)
    df = feature_engineering(df)

    # ── ANALYSIS ───────────────────────────────────────────
    basic_statistics(df)
    top_students(df, n=5)
    low_performers(df, threshold=50)
    df = studyhours_vs_marks(df)
    df = attendance_vs_marks(df)
    group_analysis(df)
    extract_insights(df)

    print("\n" + "=" * 55)
    print("        ✅ ANALYSIS COMPLETE")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
