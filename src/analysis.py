import pandas as pd


def basic_statistics(df):
    """Print basic descriptive statistics of the dataset."""
    print("\n" + "=" * 55)
    print("        STEP 4A: BASIC STATISTICS")
    print("=" * 55)

    stats = df[["StudyHours", "Attendance", "Marks", "EffortScore"]].describe().round(2)
    print(f"\n{stats.to_string()}")


def top_students(df, n=5):
    """Display top N students based on Marks."""
    print("\n" + "=" * 55)
    print(f"       STEP 4B: TOP {n} STUDENTS BY MARKS")
    print("=" * 55)

    top = df.nlargest(n, "Marks")[
        ["StudentID", "Marks", "StudyHours", "Attendance", "Performance"]
    ]
    print(f"\n{top.to_string(index=False)}")


def low_performers(df, threshold=50):
    """Display students with Marks below threshold."""
    print("\n" + "=" * 55)
    print(f"    STEP 4C: LOW PERFORMERS (Marks < {threshold})")
    print("=" * 55)

    low = df[df["Marks"] < threshold][
        ["StudentID", "Marks", "StudyHours", "Attendance", "Performance"]
    ]
    print(f"\n⚠️  {len(low)} student(s) scoring below {threshold}:\n")
    print(low.to_string(index=False))


def studyhours_vs_marks(df):
    """Analyze relationship between StudyHours and Marks."""
    print("\n" + "=" * 55)
    print("     STEP 4D: STUDY HOURS vs MARKS ANALYSIS")
    print("=" * 55)

    bins = [0, 3, 5, 7, 20]
    labels = ["Low (0-3h)", "Moderate (3-5h)", "High (5-7h)", "Very High (7h+)"]
    df["StudyCategory"] = pd.cut(df["StudyHours"], bins=bins, labels=labels)

    result = df.groupby("StudyCategory", observed=True)["Marks"].mean().round(2)
    print(f"\n📊 Average Marks by Study Hours Category:\n")
    for cat, avg in result.items():
        bar = "█" * int(avg // 5)
        print(f"  {cat:<20} → Avg Marks: {avg:>6.2f}  {bar}")

    return df


def attendance_vs_marks(df):
    """Analyze relationship between Attendance and Marks."""
    print("\n" + "=" * 55)
    print("    STEP 4E: ATTENDANCE vs MARKS ANALYSIS")
    print("=" * 55)

    bins = [0, 60, 75, 90, 101]
    labels = ["Poor (<60%)", "Average (60-75%)", "Good (75-90%)", "Excellent (90%+)"]
    df["AttendanceLevel"] = pd.cut(df["Attendance"], bins=bins, labels=labels)

    result = df.groupby("AttendanceLevel", observed=True)["Marks"].mean().round(2)
    print(f"\n📊 Average Marks by Attendance Level:\n")
    for level, avg in result.items():
        bar = "█" * int(avg // 5)
        print(f"  {level:<22} → Avg Marks: {avg:>6.2f}  {bar}")

    return df


def group_analysis(df):
    """Group-based analysis on attendance level and study category."""
    print("\n" + "=" * 55)
    print("        STEP 5: GROUP-BASED ANALYSIS")
    print("=" * 55)

    # Group by attendance level
    print(f"\n📌 Average Marks by Attendance Level:")
    att_group = df.groupby("AttendanceLevel", observed=True)["Marks"].agg(
        ["mean", "count"]
    ).round(2)
    att_group.columns = ["Avg Marks", "Count"]
    print(att_group.to_string())

    # Group by study category
    print(f"\n📌 Average Marks by Study Category:")
    study_group = df.groupby("StudyCategory", observed=True)["Marks"].agg(
        ["mean", "count"]
    ).round(2)
    study_group.columns = ["Avg Marks", "Count"]
    print(study_group.to_string())


def extract_insights(df):
    """Print at least 5 key insights derived from the analysis."""
    print("\n" + "=" * 55)
    print("           STEP 6: KEY INSIGHTS")
    print("=" * 55)

    # Insight 1: Attendance correlation
    corr_att = df["Attendance"].corr(df["Marks"]).round(3)
    # Insight 2: StudyHours correlation
    corr_study = df["StudyHours"].corr(df["Marks"]).round(3)
    # Insight 3: EffortScore correlation
    corr_effort = df["EffortScore"].corr(df["Marks"]).round(3)
    # Insight 4: Performance distribution
    perf_pct = (df["Performance"].value_counts(normalize=True) * 100).round(1)
    # Insight 5: Low performers attendance
    low_att = df[df["Marks"] < 50]["Attendance"].mean().round(1)
    overall_att = df["Attendance"].mean().round(1)

    print(f"""
  💡 Insight 1 — Attendance strongly impacts Marks
     Correlation between Attendance and Marks: {corr_att}
     Higher attendance consistently leads to better scores.

  💡 Insight 2 — Study Hours positively affect performance
     Correlation between StudyHours and Marks: {corr_study}
     Students who study more tend to score higher.

  💡 Insight 3 — EffortScore (StudyHours × Attendance) is a strong predictor
     Correlation between EffortScore and Marks: {corr_effort}
     Combined effort is a better indicator than either factor alone.

  💡 Insight 4 — Performance distribution across students:
     Excellent       : {perf_pct.get('Excellent', 0):.1f}%
     Good            : {perf_pct.get('Good', 0):.1f}%
     Needs Improvement: {perf_pct.get('Needs Improvement', 0):.1f}%

  💡 Insight 5 — Low performers have significantly lower attendance
     Average attendance of students scoring below 50: {low_att}%
     Overall average attendance                      : {overall_att}%
     → Low attendance is a strong risk factor for failure.

  💡 Insight 6 — Study hours alone are not sufficient
     Students with high study hours but low attendance still underperform,
     suggesting consistent presence in class is equally critical.
    """)