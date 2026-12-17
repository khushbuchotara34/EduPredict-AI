"""Personalized academic performance prediction and supportive study advisor.

Note on Model Scope & Limitations:
The underlying machine learning pipelines are trained on the UCI Student
Performance dataset collected from two Portuguese secondary schools (grades 0-20).
Predictions are statistical estimates based on historical patterns—not guaranteed
outcomes—and this model has NOT been validated for Indian college students or
different grading systems.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Mapping

import joblib
import pandas as pd

from src.train_model import (
    CATEGORICAL_FEATURES,
    EARLY_NUMERIC_FEATURES,
    MIDTERM_NUMERIC_FEATURES,
    MODELS_DIR,
)

DATASET_LIMITATION_NOTE = (
    "Scope & Limitation: EduPredict AI is trained on historical data from Portuguese "
    "secondary schools (0-20 grading scale). Predictions are data-driven estimates, "
    "not guaranteed final marks, and the model is not validated for Indian college "
    "students or other curricula."
)

# Valid numeric bounds (min, max, default) matching UCI Student Performance schema.
NUMERIC_SPECS: dict[str, tuple[int, int, int]] = {
    "age": (15, 22, 17),
    "Medu": (0, 4, 2),
    "Fedu": (0, 4, 2),
    "traveltime": (1, 4, 1),
    "studytime": (1, 4, 2),
    "failures": (0, 4, 0),
    "famrel": (1, 5, 4),
    "freetime": (1, 5, 3),
    "goout": (1, 5, 3),
    "Dalc": (1, 5, 1),
    "Walc": (1, 5, 1),
    "health": (1, 5, 4),
    "absences": (0, 93, 2),
    "G1": (0, 20, 11),
    "G2": (0, 20, 11),
}

CATEGORICAL_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    "subject": (("Math", "Portuguese"), "Math"),
    "schoolsup": (("yes", "no"), "no"),
    "famsup": (("yes", "no"), "yes"),
    "paid": (("yes", "no"), "no"),
    "activities": (("yes", "no"), "yes"),
    "higher": (("yes", "no"), "yes"),
    "internet": (("yes", "no"), "yes"),
}

STUDYTIME_LABELS = {
    1: "under 2 hours/week",
    2: "2 to 5 hours/week",
    3: "5 to 10 hours/week",
    4: "over 10 hours/week",
}

LEVEL_LABELS = {
    1: "very low",
    2: "low",
    3: "moderate",
    4: "high",
    5: "very high",
}


def sanitize_student_input(
    student_data: Mapping[str, Any] | None,
    mode: Literal["early", "midterm"] = "early",
) -> tuple[dict[str, Any], list[str]]:
    """Validate and safely normalize raw student inputs for a given prediction mode."""
    if mode not in ("early", "midterm"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'early' or 'midterm'.")

    raw = dict(student_data) if student_data is not None else {}
    numeric_cols = (
        EARLY_NUMERIC_FEATURES if mode == "early" else MIDTERM_NUMERIC_FEATURES
    )

    cleaned: dict[str, Any] = {}
    warnings: list[str] = []

    for col in numeric_cols:
        min_val, max_val, default_val = NUMERIC_SPECS[col]
        val = raw.get(col)

        if val is None or (isinstance(val, float) and math.isnan(val)) or val == "":
            cleaned[col] = default_val
            warnings.append(f"Missing '{col}': defaulted to {default_val}.")
            continue

        try:
            num = int(round(float(val)))
        except (TypeError, ValueError):
            cleaned[col] = default_val
            warnings.append(f"Invalid '{col}' value ({val!r}): defaulted to {default_val}.")
            continue

        if num < min_val or num > max_val:
            clamped = max(min_val, min(max_val, num))
            cleaned[col] = clamped
            warnings.append(
                f"Out-of-range '{col}' ({num}): adjusted to {clamped} (valid {min_val}-{max_val})."
            )
        else:
            cleaned[col] = num

    for col in CATEGORICAL_FEATURES:
        allowed, default_val = CATEGORICAL_SPECS[col]
        val = raw.get(col)
        if not isinstance(val, str) or not val.strip():
            cleaned[col] = default_val
            warnings.append(f"Missing '{col}': defaulted to '{default_val}'.")
            continue

        normalized = val.strip()
        # Match case-insensitively against allowed options.
        matched = next((opt for opt in allowed if opt.lower() == normalized.lower()), None)
        if matched is None:
            cleaned[col] = default_val
            warnings.append(
                f"Invalid '{col}' value ({val!r}): defaulted to '{default_val}'."
            )
        else:
            cleaned[col] = matched

    return cleaned, warnings


def classify_performance(predicted_grade: float) -> dict[str, Any]:
    """Convert raw predicted G3 (0-20) into clamped grade, percentage, and category."""
    clamped = round(max(0.0, min(20.0, float(predicted_grade))), 2)
    percentage = round((clamped / 20.0) * 100.0, 1)

    if clamped < 10.0:
        category = "Needs Urgent Support (At Risk)"
        summary = (
            "Your current forecast is below the 10/20 passing mark, which is an early "
            "signal to adjust study routines and ask for extra support now."
        )
        level = "risk"
    elif clamped < 13.0:
        category = "Developing (Passing Track)"
        summary = (
            "You are on track to pass, and small consistent upgrades in weekly study "
            "habits and attendance can lift your final score noticeably."
        )
        level = "developing"
    elif clamped < 16.0:
        category = "Good (Solid Performance)"
        summary = (
            "You are showing solid academic momentum—staying steady and targeting weak "
            "topics can push you into the top tier."
        )
        level = "good"
    else:
        category = "Excellent (High Achiever)"
        summary = (
            "Strong forecast! Keep protecting your study rhythm, rest, and attendance "
            "so you finish the term comfortably at a high level."
        )
        level = "excellent"

    return {
        "grade_out_of_20": clamped,
        "percentage": percentage,
        "category": category,
        "level": level,
        "summary": summary,
    }


def _make_tip(title: str, priority: str, why: str, action: str) -> dict[str, str]:
    """Create a structured, beginner-friendly recommendation item."""
    return {
        "title": title,
        "priority": priority,
        "why": why,
        "action": action,
    }


def _build_early_recommendations(
    cleaned: dict[str, Any],
    grade: float,
) -> list[dict[str, str]]:
    """Generate habit-focused recommendations for Early Prediction (no G1/G2)."""
    tips: list[dict[str, str]] = []
    study_level = cleaned["studytime"]
    absences = cleaned["absences"]
    failures = cleaned["failures"]
    goout = cleaned["goout"]
    alc_max = max(cleaned["Dalc"], cleaned["Walc"])

    if failures > 0:
        tips.append(
            _make_tip(
                title="Rebuild Core Subject Foundations Early",
                priority="High",
                why=(
                    f"You recorded {failures} past class failure(s), which is the strongest "
                    "early predictor in our model."
                ),
                action=(
                    f"Before {cleaned['subject']} moves to harder units, spend 20-30 minutes "
                    "twice a week reviewing prerequisite topics or attending school tutoring."
                ),
            )
        )

    if absences >= 8:
        tips.append(
            _make_tip(
                title="Protect Your Classroom Attendance",
                priority="High",
                why=(
                    f"You currently have {absences} absences, and missed lessons directly "
                    "reduce final grade performance in our data."
                ),
                action=(
                    "Aim to cut missed classes this month, and pair up with a classmate "
                    "to copy notes on the same day if an absence is unavoidable."
                ),
            )
        )

    if study_level <= 2:
        tips.append(
            _make_tip(
                title="Gradually Step Up Weekly Study Time",
                priority="High" if grade < 12.0 else "Medium",
                why=(
                    f"Your study time is level {study_level}/4 ({STUDYTIME_LABELS[study_level]}), "
                    "leaving room to build stronger weekly consistency."
                ),
                action=(
                    "Add two focused 45-minute study blocks per week using active practice "
                    "(solving problems without notes) instead of passive re-reading."
                ),
            )
        )

    if goout >= 4 or alc_max >= 3:
        tips.append(
            _make_tip(
                title="Rebalance Social Time & Focus Days",
                priority="Medium",
                why=(
                    f"Social outings (level {goout}/5 — {LEVEL_LABELS[goout]}) or "
                    f"weekday/weekend alcohol habits (up to {alc_max}/5) can drain study energy."
                ),
                action=(
                    "Keep social plans as a reward after finishing key study goals on "
                    "weekdays so your focus and sleep stay steady."
                ),
            )
        )

    if cleaned["schoolsup"] == "no" and (grade < 11.5 or failures > 0):
        tips.append(
            _make_tip(
                title="Tap Into School Support Resources",
                priority="Medium",
                why=(
                    "You are not currently using extra school educational support while "
                    "facing early academic pressure."
                ),
                action=(
                    "Ask your teacher about after-class help hours, peer study groups, "
                    "or guided practice worksheets early in the term."
                ),
            )
        )

    if cleaned["internet"] == "no":
        tips.append(
            _make_tip(
                title="Set Up Offline & School-Library Study Access",
                priority="Low",
                why="You reported not having home internet access for digital resources.",
                action=(
                    "Download practice sheets during school hours or reserve 1-2 library "
                    "sessions a week for video explanations and past exercises."
                ),
            )
        )

    if not tips:
        tips.append(
            _make_tip(
                title="Keep Your Winning Early-Term Routine",
                priority="Positive",
                why=(
                    f"Your study time ({STUDYTIME_LABELS[study_level]}), low absences "
                    f"({absences}), and zero past failures put you in a great position."
                ),
                action=(
                    "Continue steady weekly revision and challenge yourself with timed "
                    "practice questions before your first period exam (G1)."
                ),
            )
        )

    return tips


def _build_midterm_recommendations(
    cleaned: dict[str, Any],
    grade: float,
) -> list[dict[str, str]]:
    """Generate grade-trajectory and exam-prep advice for Mid-Semester Prediction."""
    tips: list[dict[str, str]] = []
    g1 = cleaned["G1"]
    g2 = cleaned["G2"]
    delta = g2 - g1
    absences = cleaned["absences"]
    study_level = cleaned["studytime"]

    if delta <= -2:
        tips.append(
            _make_tip(
                title="Reverse the Mid-Semester Score Dip",
                priority="High",
                why=(
                    f"Your grade shifted from {g1}/20 in Period 1 (G1) to {g2}/20 in "
                    f"Period 2 (G2), a {abs(delta)}-point drop—and G2 weighs heavily on G3."
                ),
                action=(
                    f"Review your G2 test paper to list the exact {cleaned['subject']} topics "
                    "where you lost marks, and meet your teacher this week to close those gaps."
                ),
            )
        )
    elif delta >= 2:
        tips.append(
            _make_tip(
                title="Build on Your Upward Grade Momentum",
                priority="Positive",
                why=(
                    f"Your score improved from {g1}/20 in G1 to {g2}/20 in G2 (+{delta} points), "
                    "showing that your recent adjustments are working."
                ),
                action=(
                    "Write down what helped you improve in Period 2 and repeat that same "
                    "practice-test strategy ahead of final exams."
                ),
            )
        )

    if g2 < 10:
        tips.append(
            _make_tip(
                title="Focus on High-Weight Passing Topics Now",
                priority="High",
                why=(
                    f"Your Period 2 score ({g2}/20) is below the 10/20 passing mark, "
                    "making targeted recovery urgent before final grading."
                ),
                action=(
                    "Prioritize core, high-frequency exam concepts first, practice past "
                    "papers under timed conditions, and use school support or study partners."
                ),
            )
        )
    elif 10 <= g2 <= 13:
        tips.append(
            _make_tip(
                title="Turn Average Exam Scores into Strong Marks",
                priority="Medium",
                why=(
                    f"With G1={g1}/20 and G2={g2}/20, you are passing steadily, and closing "
                    "a few recurring errors can move you above 14/20."
                ),
                action=(
                    "Keep an 'error log' notebook of mistakes from quizzes and re-solve "
                    "those problems 3 days before each test."
                ),
            )
        )

    if absences >= 6:
        tips.append(
            _make_tip(
                title="Do Not Miss Final-Stretch Classes",
                priority="High",
                why=(
                    f"You have {absences} absences so far, and absences are the second "
                    "largest non-grade driver in our Mid-Semester model."
                ),
                action=(
                    "Attend every remaining review session—teachers often highlight key "
                    "final exam patterns during late-term classes."
                ),
            )
        )

    if study_level <= 2 and grade < 15.0:
        tips.append(
            _make_tip(
                title="Shift Into Exam-Practice Study Mode",
                priority="Medium",
                why=(
                    f"Your weekly study time is {STUDYTIME_LABELS[study_level]} while aiming "
                    f"to improve beyond a {grade:.1f}/20 forecast."
                ),
                action=(
                    "Increase focused practice by 2-3 hours/week during the final stretch, "
                    "splitting sessions into short 40-minute blocks with 10-minute breaks."
                ),
            )
        )

    if not tips:
        tips.append(
            _make_tip(
                title="Maintain Composure & Finish Strong",
                priority="Positive",
                why=(
                    f"Consistent scores (G1={g1}/20, G2={g2}/20) and low absences ({absences}) "
                    "put you firmly on track for an excellent final grade."
                ),
                action=(
                    "Do light, spaced review of past exams and keep sleep steady in the "
                    "final week so you perform at your best."
                ),
            )
        )

    return tips


def load_pipeline_for_mode(
    mode: Literal["early", "midterm"],
    models_dir: Path = MODELS_DIR,
) -> Any:
    """Load the saved Scikit-learn pipeline for the chosen prediction mode."""
    filename = "early_pipeline.pkl" if mode == "early" else "midterm_pipeline.pkl"
    model_path = Path(models_dir) / filename
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved pipeline not found at {model_path}. Run 'python -m src.train_model' first."
        )
    return joblib.load(model_path)


def predict_and_advise(
    student_data: Mapping[str, Any] | None,
    mode: Literal["early", "midterm"] = "early",
    pipeline: Any | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run safe input validation, ML prediction, and personalized study advice."""
    cleaned, input_warnings = sanitize_student_input(student_data, mode=mode)
    active_pipeline = (
        pipeline if pipeline is not None else load_pipeline_for_mode(mode, models_dir)
    )

    feature_cols = (
        EARLY_NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if mode == "early"
        else MIDTERM_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )
    input_df = pd.DataFrame([{col: cleaned[col] for col in feature_cols}])
    raw_pred = float(active_pipeline.predict(input_df)[0])

    performance = classify_performance(raw_pred)
    recommendations = (
        _build_early_recommendations(cleaned, performance["grade_out_of_20"])
        if mode == "early"
        else _build_midterm_recommendations(cleaned, performance["grade_out_of_20"])
    )

    return {
        "mode": mode,
        "cleaned_inputs": cleaned,
        "input_warnings": input_warnings,
        "raw_prediction": round(raw_pred, 2),
        **performance,
        "recommendations": recommendations,
        "disclaimer": DATASET_LIMITATION_NOTE,
    }


def _run_verification_tests() -> None:
    """Verify both saved ML pipelines and advisor behavior across student profiles."""
    early_pipe = load_pipeline_for_mode("early")
    midterm_pipe = load_pipeline_for_mode("midterm")

    profiles = {
        "Weak / At-Risk Student": {
            "subject": "Math",
            "age": 18,
            "Medu": 1,
            "Fedu": 1,
            "traveltime": 3,
            "studytime": 1,
            "failures": 2,
            "schoolsup": "no",
            "famsup": "no",
            "paid": "no",
            "activities": "no",
            "higher": "no",
            "internet": "no",
            "famrel": 3,
            "freetime": 4,
            "goout": 5,
            "Dalc": 3,
            "Walc": 4,
            "health": 3,
            "absences": 18,
            "G1": 7,
            "G2": 6,
        },
        "Average Student": {
            "subject": "Portuguese",
            "age": 17,
            "Medu": 2,
            "Fedu": 2,
            "traveltime": 2,
            "studytime": 2,
            "failures": 0,
            "schoolsup": "no",
            "famsup": "yes",
            "paid": "no",
            "activities": "yes",
            "higher": "yes",
            "internet": "yes",
            "famrel": 4,
            "freetime": 3,
            "goout": 3,
            "Dalc": 1,
            "Walc": 2,
            "health": 4,
            "absences": 6,
            "G1": 13,
            "G2": 11,
        },
        "Excellent Student": {
            "subject": "Math",
            "age": 16,
            "Medu": 4,
            "Fedu": 4,
            "traveltime": 1,
            "studytime": 4,
            "failures": 0,
            "schoolsup": "no",
            "famsup": "yes",
            "paid": "yes",
            "activities": "yes",
            "higher": "yes",
            "internet": "yes",
            "famrel": 5,
            "freetime": 2,
            "goout": 2,
            "Dalc": 1,
            "Walc": 1,
            "health": 5,
            "absences": 0,
            "G1": 17,
            "G2": 18,
        },
        "Missing & Invalid Edge Case": {
            "subject": "Physics",
            "studytime": -5,
            "absences": "not_a_number",
            "G1": 25,
            "G2": None,
        },
    }

    for name, profile in profiles.items():
        print(f"\n================ {name} ================")
        for mode, pipe in [("early", early_pipe), ("midterm", midterm_pipe)]:
            res = predict_and_advise(profile, mode=mode, pipeline=pipe)
            label = "Early (No G1/G2)" if mode == "early" else "Mid-Semester (With G1/G2)"
            print(
                f"[{label}] Predicted: {res['grade_out_of_20']}/20 "
                f"({res['percentage']}%) -> {res['category']}"
            )
            if res["input_warnings"]:
                print(f"  Input Warnings Handled ({len(res['input_warnings'])}): {res['input_warnings'][:3]}...")
            for idx, tip in enumerate(res["recommendations"], start=1):
                print(f"  {idx}. [{tip['priority']}] {tip['title']}")
                print(f"     Why: {tip['why']}")
                print(f"     Action: {tip['action']}")


if __name__ == "__main__":
    _run_verification_tests()
