"""EduPredict AI — Student Performance Prediction & Academic Analytics Dashboard."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.advisor import (
    DATASET_LIMITATION_NOTE,
    load_pipeline_for_mode,
    predict_and_advise,
)
from src.data_loader import load_combined_dataset
from src.train_model import MODELS_DIR

st.set_page_config(
    page_title="EduPredict AI — Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)

METRICS_PATH = MODELS_DIR / "metrics.json"
TEST_PREDS_PATH = MODELS_DIR / "test_predictions.csv"

STUDY_TIME_OPTIONS = {
    1: "1: <2h/wk",
    2: "2: 2–5h/wk",
    3: "3: 5–10h/wk",
    4: "4: >10h/wk",
}

EDU_LEVEL_OPTIONS = {
    0: "0 — None",
    1: "1 — Primary (4th grade)",
    2: "2 — Middle (5th–9th)",
    3: "3 — Secondary",
    4: "4 — Higher education",
}

TRAVEL_TIME_OPTIONS = {
    1: "1: <15 mins",
    2: "2: 15–30 mins",
    3: "3: 30–60 mins",
    4: "4: >1 hour",
}

DEFAULT_FORM_VALUES: dict[str, Any] = {
    "subject": "Math",
    "G1": 12,
    "G2": 12,
    "studytime": 2,
    "absences": 4,
    "failures": 0,
    "schoolsup": "no",
    "paid": "no",
    "higher": "yes",
    "internet": "yes",
    "famsup": "yes",
    "activities": "yes",
    "age": 17,
    "traveltime": 1,
    "Medu": 2,
    "Fedu": 2,
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
}

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "At-Risk": {
        **DEFAULT_FORM_VALUES,
        "subject": "Math",
        "G1": 7,
        "G2": 6,
        "studytime": 1,
        "absences": 18,
        "failures": 2,
        "schoolsup": "no",
        "higher": "no",
        "internet": "no",
        "famsup": "no",
        "activities": "no",
        "goout": 5,
        "Dalc": 3,
        "Walc": 4,
        "health": 3,
    },
    "Average": {
        **DEFAULT_FORM_VALUES,
        "subject": "Portuguese",
        "G1": 13,
        "G2": 11,
        "studytime": 2,
        "absences": 6,
        "failures": 0,
    },
    "High Achiever": {
        **DEFAULT_FORM_VALUES,
        "subject": "Math",
        "G1": 17,
        "G2": 18,
        "studytime": 4,
        "absences": 0,
        "failures": 0,
        "paid": "yes",
        "Medu": 4,
        "Fedu": 4,
        "famrel": 5,
        "freetime": 2,
        "goout": 2,
        "Walc": 1,
        "health": 5,
    },
}


def render_html(markup: str) -> None:
    """Render HTML safely without Markdown treating indented lines as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load the combined UCI student performance dataset."""
    return load_combined_dataset()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, Any]:
    """Load real measured training and test metrics from models/metrics.json."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {METRICS_PATH}. Run 'python -m src.train_model' first."
        )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_test_predictions() -> pd.DataFrame:
    """Load real held-out test set predictions from models/test_predictions.csv."""
    if not TEST_PREDS_PATH.exists():
        raise FileNotFoundError(
            f"Test predictions not found at {TEST_PREDS_PATH}. Run 'python -m src.train_model' first."
        )
    return pd.read_csv(TEST_PREDS_PATH)


@st.cache_resource(show_spinner=False)
def get_models() -> tuple[Any, Any]:
    """Load both saved Scikit-learn pipelines once per session."""
    return load_pipeline_for_mode("early"), load_pipeline_for_mode("midterm")


def init_form_state() -> None:
    """Initialize predictor form defaults in Streamlit session_state."""
    for key, val in DEFAULT_FORM_VALUES.items():
        state_key = f"form_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def apply_preset_profile(profile_name: str) -> None:
    """Callback to populate form fields with a preset student profile."""
    profile = PRESET_PROFILES.get(profile_name, DEFAULT_FORM_VALUES)
    for key, val in profile.items():
        st.session_state[f"form_{key}"] = val


def get_theme_tokens(dark_mode: bool) -> dict[str, str]:
    """Return consistent color tokens for Light or Dark theme."""
    if dark_mode:
        return {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_alt": "#1E293B",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "border": "#334155",
            "accent": "#6366F1",
            "accent_soft": "rgba(99, 102, 241, 0.18)",
            "code_bg": "#1E293B",
            "code_text": "#C7D2FE",
            "success": "#10B981",
            "warning": "#F59E0B",
            "danger": "#F43F5E",
            "info": "#38BDF8",
            "plotly_template": "plotly_dark",
            "grid": "rgba(148, 163, 184, 0.16)",
        }
    return {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "accent": "#4F46E5",
        "accent_soft": "rgba(79, 70, 229, 0.08)",
        "code_bg": "#EEF2FF",
        "code_text": "#3730A3",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#E11D48",
        "info": "#0284C7",
        "plotly_template": "plotly_white",
        "grid": "rgba(15, 23, 42, 0.08)",
    }


def inject_custom_css(tokens: dict[str, str], dark_mode: bool) -> None:
    """Apply clean, responsive product styling for desktop, tablet, and mobile."""
    dark_overrides = ""
    if dark_mode:
        dark_overrides = f"""
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {tokens['bg']} !important;
            color: {tokens['text']} !important;
        }}
        [data-testid="stWidgetLabel"] *,
        [data-testid="stRadio"] label *,
        [data-testid="stCheckbox"] label *,
        [data-testid="stExpander"] summary *,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stCaptionContainer"] * {{
            color: {tokens['text']} !important;
        }}
        .stButton > button,
        [data-testid="stBaseButton-secondary"] {{
            background-color: {tokens['surface_alt']} !important;
            color: {tokens['text']} !important;
            border: 1px solid {tokens['border']} !important;
        }}
        .stButton > button:hover,
        [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {tokens['accent']} !important;
            background-color: {tokens['accent_soft']} !important;
        }}
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] {{
            background-color: {tokens['surface_alt']} !important;
            color: {tokens['text']} !important;
            border-color: {tokens['border']} !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg,
        [data-baseweb="input"] input {{
            color: {tokens['text']} !important;
            fill: {tokens['text']} !important;
            -webkit-text-fill-color: {tokens['text']} !important;
        }}
        [data-baseweb="popover"] ul,
        [data-baseweb="menu"] {{
            background-color: {tokens['surface']} !important;
            color: {tokens['text']} !important;
        }}
        [data-testid="stNumberInput"] button {{
            background-color: {tokens['surface']} !important;
            color: {tokens['text']} !important;
            border-color: {tokens['border']} !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {tokens['surface']} !important;
            border-color: {tokens['border']} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {tokens['surface']} !important;
            border-color: {tokens['border']} !important;
        }}
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-testid="stAlert"] > div {{
            background-color: {tokens['surface_alt']} !important;
            color: {tokens['text']} !important;
            border: 1px solid {tokens['border']} !important;
        }}
        [data-testid="stAlert"] *,
        [data-testid="stAlertContainer"] * {{
            color: {tokens['text']} !important;
        }}
        [data-testid="stDataFrame"] {{
            background-color: {tokens['surface']} !important;
            border: 1px solid {tokens['border']} !important;
            border-radius: 10px;
        }}
        """

    render_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {{
            --ep-bg: {tokens['bg']};
            --ep-surface: {tokens['surface']};
            --ep-surface-alt: {tokens['surface_alt']};
            --ep-text: {tokens['text']};
            --ep-muted: {tokens['muted']};
            --ep-border: {tokens['border']};
            --ep-accent: {tokens['accent']};
            --ep-accent-soft: {tokens['accent_soft']};
            --ep-code-bg: {tokens['code_bg']};
            --ep-code-text: {tokens['code_text']};
            --ep-success: {tokens['success']};
            --ep-warning: {tokens['warning']};
            --ep-danger: {tokens['danger']};
            --ep-info: {tokens['info']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: var(--ep-bg);
            color: var(--ep-text);
            overflow-x: hidden;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background-color: var(--ep-surface) !important;
            border-right: 1px solid var(--ep-border);
        }}

        [data-testid="stSidebar"] * {{
            color: var(--ep-text);
        }}

        code,
        [data-testid="stMarkdownContainer"] code,
        [data-testid="stCaptionContainer"] code,
        [data-testid="stSidebar"] code {{
            background-color: var(--ep-code-bg) !important;
            color: var(--ep-code-text) !important;
            padding: 0.14rem 0.42rem;
            border-radius: 6px;
            font-weight: 600;
        }}

        .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}

        .ep-hero {{
            background: linear-gradient(135deg, var(--ep-accent) 0%, #0EA5E9 100%);
            border-radius: 16px;
            padding: 1.4rem 1.65rem;
            color: #FFFFFF !important;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 25px -10px rgba(79, 70, 229, 0.35);
        }}

        .ep-hero-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.2);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #FFFFFF !important;
            margin-bottom: 0.55rem;
        }}

        .ep-hero h1 {{
            margin: 0;
            font-size: clamp(1.35rem, 2.3vw, 1.95rem);
            font-weight: 800;
            line-height: 1.2;
            color: #FFFFFF !important;
        }}

        .ep-hero p {{
            margin: 0.45rem 0 0 0;
            font-size: 0.95rem;
            line-height: 1.5;
            color: rgba(255, 255, 255, 0.95) !important;
            max-width: 780px;
        }}

        .ep-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.25rem;
        }}

        .ep-mini-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 0.75rem;
            margin: 0.5rem 0 0.85rem 0;
        }}

        .ep-kpi-card {{
            background-color: var(--ep-surface);
            border: 1px solid var(--ep-border);
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}

        .ep-mini-card {{
            background-color: var(--ep-surface-alt);
            border: 1px solid var(--ep-border);
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
        }}

        .ep-kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--ep-muted) !important;
            margin-bottom: 0.3rem;
        }}

        .ep-kpi-value {{
            font-size: clamp(1.15rem, 1.8vw, 1.4rem);
            font-weight: 800;
            color: var(--ep-text) !important;
            line-height: 1.2;
            word-break: break-word;
        }}

        .ep-kpi-sub {{
            font-size: 0.79rem;
            color: var(--ep-muted) !important;
            margin-top: 0.28rem;
            line-height: 1.35;
        }}

        .ep-tip-card {{
            background-color: var(--ep-surface);
            border: 1px solid var(--ep-border);
            border-left-width: 4px;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }}

        .ep-tip-high {{ border-left-color: var(--ep-danger); }}
        .ep-tip-medium {{ border-left-color: var(--ep-warning); }}
        .ep-tip-low {{ border-left-color: var(--ep-info); }}
        .ep-tip-positive {{ border-left-color: var(--ep-success); }}

        .ep-tip-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.4rem;
        }}

        .ep-tip-title {{
            font-weight: 700;
            font-size: 0.95rem;
            color: var(--ep-text) !important;
        }}

        .ep-badge {{
            font-size: 0.71rem;
            font-weight: 700;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}

        .ep-badge-high {{ background: rgba(225, 29, 72, 0.15); color: var(--ep-danger) !important; }}
        .ep-badge-medium {{ background: rgba(217, 119, 6, 0.15); color: var(--ep-warning) !important; }}
        .ep-badge-low {{ background: rgba(2, 132, 199, 0.15); color: var(--ep-info) !important; }}
        .ep-badge-positive {{ background: rgba(5, 150, 105, 0.15); color: var(--ep-success) !important; }}

        .ep-tip-body {{
            font-size: 0.88rem;
            line-height: 1.5;
            color: var(--ep-text) !important;
            margin: 0.25rem 0;
        }}

        .ep-tip-why {{
            color: var(--ep-muted) !important;
        }}

        .ep-disclaimer {{
            background-color: var(--ep-accent-soft);
            border: 1px solid var(--ep-border);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-size: 0.84rem;
            color: var(--ep-text) !important;
            line-height: 1.5;
            margin-top: 0.75rem;
        }}

        .ep-sidebar-brand {{
            background: var(--ep-accent-soft);
            border: 1px solid var(--ep-border);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }}

        .ep-sidebar-brand h2 {{
            margin: 0;
            font-size: 1.12rem;
            font-weight: 800;
            color: var(--ep-text) !important;
        }}

        .ep-sidebar-brand p {{
            margin: 0.25rem 0 0 0;
            font-size: 0.8rem;
            color: var(--ep-muted) !important;
        }}

        {dark_overrides}

        @media (max-width: 1024px) {{
            [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }}
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                min-width: min(100%, 380px) !important;
                flex: 1 1 380px !important;
            }}
        }}

        @media (max-width: 640px) {{
            .ep-kpi-grid {{
                grid-template-columns: 1fr;
            }}
            .block-container {{
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }}
        }}
        </style>
        """
    )


def style_plotly_fig(
    fig: go.Figure,
    tokens: dict[str, str],
    height: int = 380,
) -> go.Figure:
    """Apply consistent transparent styling, crisp theme text, and non-overlapping legend."""
    fig.update_layout(
        template=tokens["plotly_template"],
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=tokens["text"], size=12),
        title=dict(
            font=dict(color=tokens["text"], size=15),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        margin=dict(l=24, r=20, t=54, b=68),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(color=tokens["text"], size=11),
            title=dict(font=dict(color=tokens["text"], size=11)),
        ),
    )
    fig.update_xaxes(
        gridcolor=tokens["grid"],
        zeroline=False,
        title_font=dict(color=tokens["text"]),
        tickfont=dict(color=tokens["muted"]),
    )
    fig.update_yaxes(
        gridcolor=tokens["grid"],
        zeroline=False,
        title_font=dict(color=tokens["text"]),
        tickfont=dict(color=tokens["muted"]),
    )
    return fig


def build_score_gauge(grade: float, level: str, tokens: dict[str, str]) -> go.Figure:
    """Build an attractive Plotly gauge showing predicted grade out of 20."""
    bar_colors = {
        "risk": tokens["danger"],
        "developing": tokens["warning"],
        "good": tokens["info"],
        "excellent": tokens["success"],
    }
    bar_color = bar_colors.get(level, tokens["accent"])

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=grade,
            number={"suffix": " / 20", "font": {"size": 32, "color": tokens["text"]}},
            title={"text": "Predicted Final Grade (G3)", "font": {"size": 14, "color": tokens["muted"]}},
            gauge={
                "axis": {"range": [0, 20], "tickwidth": 1, "tickcolor": tokens["muted"]},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": tokens["surface_alt"],
                "borderwidth": 1,
                "bordercolor": tokens["border"],
                "steps": [
                    {"range": [0, 10], "color": "rgba(225, 29, 72, 0.14)"},
                    {"range": [10, 13], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [13, 16], "color": "rgba(2, 132, 199, 0.14)"},
                    {"range": [16, 20], "color": "rgba(5, 150, 105, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": tokens["text"], "width": 3},
                    "thickness": 0.78,
                    "value": 10.0,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=tokens["text"]),
        margin=dict(l=20, r=20, t=42, b=10),
    )
    return fig


def render_kpi_cards(cards: list[tuple[str, str, str]]) -> None:
    """Render responsive HTML KPI cards safely with zero indentation leaks."""
    items = "".join(
        f'<div class="ep-kpi-card">'
        f'<div class="ep-kpi-label">{html.escape(label)}</div>'
        f'<div class="ep-kpi-value">{html.escape(value)}</div>'
        f'<div class="ep-kpi-sub">{html.escape(sub)}</div>'
        f'</div>'
        for label, value, sub in cards
    )
    render_html(f'<div class="ep-kpi-grid">{items}</div>')


def render_top_kpis(metrics: dict[str, Any]) -> None:
    """Render top-level real dataset and model KPI cards."""
    ds = metrics["dataset"]
    early_m = metrics["early_prediction"]
    mid_m = metrics["midterm_prediction"]

    render_kpi_cards(
        [
            (
                "Real Student Records",
                f"{ds['total_rows']:,}",
                f"{ds['unique_student_groups']} unique students (Math + Portuguese)",
            ),
            (
                "Leakage-Free Test Split",
                f"{ds['test_rows']} rows",
                f"{ds['train_test_student_overlap']} student overlap (GroupShuffleSplit)",
            ),
            (
                "Early Model (No G1/G2)",
                f"MAE {early_m['best_test_metrics']['mae']:.2f}",
                f"{early_m['best_model']} • Test R² {early_m['best_test_metrics']['r2']:.3f}",
            ),
            (
                "Mid-Semester (With G1/G2)",
                f"MAE {mid_m['best_test_metrics']['mae']:.2f}",
                f"{mid_m['best_model']} • Test R² {mid_m['best_test_metrics']['r2']:.3f}",
            ),
        ]
    )


def render_predictor_page(
    early_pipe: Any,
    midterm_pipe: Any,
    metrics: dict[str, Any],
    tokens: dict[str, str],
) -> None:
    """Render the interactive Student Grade Predictor & Personalized Advisor view."""
    init_form_state()

    st.markdown("### 🎯 Student Performance Predictor")
    st.caption(
        "Choose a prediction mode, adjust the student's details, and view the predicted final grade "
        "alongside personalized, explainable study recommendations."
    )

    mode_choice = st.radio(
        "Select Prediction Mode",
        options=[
            "Early Prediction (Study Habits & Background — No G1/G2)",
            "Mid-Semester Prediction (Includes G1 & G2 Grades)",
        ],
        horizontal=True,
    )
    mode = "early" if mode_choice.startswith("Early") else "midterm"
    active_pipe = early_pipe if mode == "early" else midterm_pipe
    active_model_name = (
        metrics["early_prediction"]["best_model"]
        if mode == "early"
        else metrics["midterm_prediction"]["best_model"]
    )

    st.markdown("**Quick Sample Profiles:**")
    p_cols = st.columns(4)
    p_cols[0].button("At-Risk", on_click=apply_preset_profile, args=("At-Risk",), width="stretch")
    p_cols[1].button("Average", on_click=apply_preset_profile, args=("Average",), width="stretch")
    p_cols[2].button("High Achiever", on_click=apply_preset_profile, args=("High Achiever",), width="stretch")
    p_cols[3].button("Reset", on_click=apply_preset_profile, args=("Default",), width="stretch")

    col_inputs, col_results = st.columns([1.1, 1.0], gap="large")

    with col_inputs:
        with st.container(border=True):
            st.markdown("#### 1. Course & Term Grades")
            c1, c2, c3 = st.columns(3)
            with c1:
                subject = st.selectbox("Course Subject", options=["Math", "Portuguese"], key="form_subject")
            if mode == "midterm":
                with c2:
                    g1 = st.number_input("Period 1 Grade (G1)", min_value=0, max_value=20, step=1, key="form_G1")
                with c3:
                    g2 = st.number_input("Period 2 Grade (G2)", min_value=0, max_value=20, step=1, key="form_G2")
            else:
                with c2:
                    render_html(
                        '<div class="ep-mini-card"><div class="ep-kpi-label">Period 1 (G1)</div>'
                        '<div class="ep-kpi-sub">Excluded in Early mode</div></div>'
                    )
                with c3:
                    render_html(
                        '<div class="ep-mini-card"><div class="ep-kpi-label">Period 2 (G2)</div>'
                        '<div class="ep-kpi-sub">Excluded in Early mode</div></div>'
                    )
                g1 = st.session_state["form_G1"]
                g2 = st.session_state["form_G2"]

        with st.container(border=True):
            st.markdown("#### 2. Study Habits & Attendance")
            s1, s2, s3 = st.columns(3)
            with s1:
                studytime = st.selectbox(
                    "Weekly Study Time",
                    options=list(STUDY_TIME_OPTIONS.keys()),
                    format_func=lambda x: STUDY_TIME_OPTIONS[x],
                    key="form_studytime",
                )
            with s2:
                absences = st.number_input("Absences (0–93)", min_value=0, max_value=93, step=1, key="form_absences")
            with s3:
                failures = st.number_input("Past Failures (0–4)", min_value=0, max_value=4, step=1, key="form_failures")

            s4, s5, s6 = st.columns(3)
            with s4:
                schoolsup = st.selectbox("School Support", options=["no", "yes"], key="form_schoolsup")
            with s5:
                paid = st.selectbox("Paid Classes", options=["no", "yes"], key="form_paid")
            with s6:
                higher = st.selectbox("Higher Ed Goal", options=["yes", "no"], key="form_higher")

        with st.expander("3. Home Environment & Lifestyle Details", expanded=False):
            h1, h2, h3 = st.columns(3)
            with h1:
                internet = st.selectbox("Home Internet", options=["yes", "no"], key="form_internet")
                famsup = st.selectbox("Family Support", options=["yes", "no"], key="form_famsup")
                activities = st.selectbox("Extracurriculars", options=["yes", "no"], key="form_activities")
            with h2:
                age = st.number_input("Student Age (15–22)", min_value=15, max_value=22, step=1, key="form_age")
                traveltime = st.selectbox(
                    "Travel Time",
                    options=list(TRAVEL_TIME_OPTIONS.keys()),
                    format_func=lambda x: TRAVEL_TIME_OPTIONS[x],
                    key="form_traveltime",
                )
                health = st.slider("Health Status (1–5)", 1, 5, key="form_health")
            with h3:
                medu = st.selectbox(
                    "Mother's Education",
                    options=list(EDU_LEVEL_OPTIONS.keys()),
                    format_func=lambda x: EDU_LEVEL_OPTIONS[x],
                    key="form_Medu",
                )
                fedu = st.selectbox(
                    "Father's Education",
                    options=list(EDU_LEVEL_OPTIONS.keys()),
                    format_func=lambda x: EDU_LEVEL_OPTIONS[x],
                    key="form_Fedu",
                )
                famrel = st.slider("Family Relations (1–5)", 1, 5, key="form_famrel")

            l1, l2 = st.columns(2)
            with l1:
                freetime = st.slider("Free Time (1–5)", 1, 5, key="form_freetime")
                dalc = st.slider("Workday Alcohol (1–5)", 1, 5, key="form_Dalc")
            with l2:
                goout = st.slider("Going Out (1–5)", 1, 5, key="form_goout")
                walc = st.slider("Weekend Alcohol (1–5)", 1, 5, key="form_Walc")

        if absences >= 30:
            st.warning(
                f"High absence count entered ({absences}). In the UCI dataset, very high absences "
                "strongly indicate irregular attendance or exam risk."
            )
        if mode == "midterm" and (g1 == 0 or g2 == 0):
            st.info(
                "A grade of 0 in G1 or G2 is valid in the UCI dataset (often representing a missed exam or dropout)."
            )

    student_payload = {
        "subject": subject,
        "G1": g1,
        "G2": g2,
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "schoolsup": schoolsup,
        "paid": paid,
        "higher": higher,
        "internet": internet,
        "famsup": famsup,
        "activities": activities,
        "age": age,
        "traveltime": traveltime,
        "Medu": medu,
        "Fedu": fedu,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": dalc,
        "Walc": walc,
        "health": health,
    }

    result = predict_and_advise(student_payload, mode=mode, pipeline=active_pipe)

    with col_results:
        with st.container(border=True):
            st.markdown(f"#### Prediction Outcome — {active_model_name}")
            gauge_fig = build_score_gauge(result["grade_out_of_20"], result["level"], tokens)
            st.plotly_chart(gauge_fig, width="stretch", config={"displayModeBar": False})

            render_html(
                f"""
                <div class="ep-mini-grid">
                    <div class="ep-mini-card">
                        <div class="ep-kpi-label">Final Grade</div>
                        <div class="ep-kpi-value">{result['grade_out_of_20']} / 20</div>
                    </div>
                    <div class="ep-mini-card">
                        <div class="ep-kpi-label">Percentage</div>
                        <div class="ep-kpi-value">{result['percentage']}%</div>
                    </div>
                    <div class="ep-mini-card">
                        <div class="ep-kpi-label">Pass Mark</div>
                        <div class="ep-kpi-value">10 / 20 (50%)</div>
                    </div>
                </div>
                """
            )

            level_map = {
                "risk": st.error,
                "developing": st.warning,
                "good": st.info,
                "excellent": st.success,
            }
            banner_fn = level_map.get(result["level"], st.info)
            banner_fn(f"**{result['category']}** — {result['summary']}")

            if result["input_warnings"]:
                with st.expander("Input Validation Notices"):
                    for w in result["input_warnings"]:
                        st.write(f"- {w}")

        st.markdown("#### 💡 Personalized Recommendations (Why + Action)")
        for tip in result["recommendations"]:
            priority_slug = tip["priority"].lower()
            render_html(
                f"""
                <div class="ep-tip-card ep-tip-{html.escape(priority_slug)}">
                    <div class="ep-tip-header">
                        <span class="ep-tip-title">{html.escape(tip['title'])}</span>
                        <span class="ep-badge ep-badge-{html.escape(priority_slug)}">{html.escape(tip['priority'])}</span>
                    </div>
                    <p class="ep-tip-body ep-tip-why"><strong>Why:</strong> {html.escape(tip['why'])}</p>
                    <p class="ep-tip-body"><strong>Action:</strong> {html.escape(tip['action'])}</p>
                </div>
                """
            )

        render_html(
            f'<div class="ep-disclaimer">⚠️ {html.escape(DATASET_LIMITATION_NOTE)}</div>'
        )


def render_explorer_page(df: pd.DataFrame, tokens: dict[str, str]) -> None:
    """Render interactive charts exploring the real UCI Student Performance dataset."""
    st.markdown("### 📊 Real Dataset Explorer (UCI Student Performance)")
    st.caption(
        "Explore patterns directly from the real Portuguese secondary school records "
        "(395 Math + 649 Portuguese = 1,044 total records)."
    )

    f1, f2 = st.columns(2)
    with f1:
        subject_filter = st.selectbox("Filter by Course Subject", ["All Subjects", "Math", "Portuguese"])
    with f2:
        school_filter = st.selectbox("Filter by School", ["All Schools", "GP (Gabriel Pereira)", "MS (Mousinho da Silveira)"])

    filtered = df.copy()
    if subject_filter != "All Subjects":
        filtered = filtered[filtered["subject"] == subject_filter]
    if school_filter.startswith("GP"):
        filtered = filtered[filtered["school"] == "GP"]
    elif school_filter.startswith("MS"):
        filtered = filtered[filtered["school"] == "MS"]

    if filtered.empty:
        st.warning("No student records match the selected filters.")
        return

    pass_rate = float((filtered["G3"] >= 10).mean() * 100.0)
    render_kpi_cards(
        [
            ("Filtered Records", f"{len(filtered):,}", subject_filter),
            ("Average Final Grade", f"{filtered['G3'].mean():.2f} / 20", "Target G3 mean"),
            ("Pass Rate (G3 ≥ 10)", f"{pass_rate:.1f}%", "Portuguese passing mark = 10"),
            ("Median Absences", f"{filtered['absences'].median():.0f} days", f"Max {int(filtered['absences'].max())} days"),
        ]
    )

    row1_left, row1_right = st.columns(2, gap="medium")

    with row1_left:
        fig_hist = px.histogram(
            filtered,
            x="G3",
            color="subject",
            nbins=21,
            barmode="overlay",
            opacity=0.75,
            template=tokens["plotly_template"],
            title="Final Grade (G3) Distribution",
            labels={"G3": "Final Grade (0–20)", "subject": "Subject"},
            color_discrete_map={"Math": tokens["accent"], "Portuguese": tokens["success"]},
        )
        fig_hist.add_vline(x=10, line_dash="dash", line_color=tokens["danger"])
        st.plotly_chart(style_plotly_fig(fig_hist, tokens), width="stretch")

    with row1_right:
        study_df = filtered.copy()
        study_df["study_label"] = study_df["studytime"].map(
            {1: "<2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: ">10 hrs"}
        )
        fig_box = px.box(
            study_df,
            x="study_label",
            y="G3",
            color="study_label",
            template=tokens["plotly_template"],
            category_orders={"study_label": ["<2 hrs", "2–5 hrs", "5–10 hrs", ">10 hrs"]},
            title="Weekly Study Time vs. Final Grade (G3)",
            labels={"study_label": "Weekly Study Time", "G3": "Final Grade (G3)"},
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_box, tokens), width="stretch")

    row2_left, row2_right = st.columns(2, gap="medium")

    with row2_left:
        scatter_df = filtered.copy()
        scatter_df["Failures"] = scatter_df["failures"].astype(str)
        fig_abs = px.scatter(
            scatter_df,
            x="absences",
            y="G3",
            color="Failures",
            hover_data=["subject", "studytime", "G1", "G2"],
            opacity=0.75,
            template=tokens["plotly_template"],
            title="Absences vs. Final Grade (G3)",
            labels={"absences": "School Absences", "G3": "Final Grade (G3)"},
        )
        st.plotly_chart(style_plotly_fig(fig_abs, tokens), width="stretch")

    with row2_right:
        fail_summary = (
            filtered.groupby("failures", as_index=False)
            .agg(mean_g3=("G3", "mean"), count=("G3", "count"))
        )
        fail_summary["failures_label"] = fail_summary["failures"].astype(str) + " fail(s)"
        fig_fail = px.bar(
            fail_summary,
            x="failures_label",
            y="mean_g3",
            text=fail_summary["mean_g3"].round(2),
            color="mean_g3",
            color_continuous_scale="Tealgrn",
            template=tokens["plotly_template"],
            title="Average Grade by Past Failures",
            labels={"failures_label": "Past Failures", "mean_g3": "Mean Final Grade (G3)"},
            hover_data=["count"],
        )
        fig_fail.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_fail, tokens), width="stretch")

    with st.expander("Preview Filtered UCI Records (First 50 Rows)"):
        preview_cols = [
            "subject", "school", "sex", "age", "studytime",
            "failures", "absences", "schoolsup", "internet", "G1", "G2", "G3",
        ]
        st.dataframe(filtered[preview_cols].head(50), width="stretch")


def render_performance_page(
    metrics: dict[str, Any],
    test_preds: pd.DataFrame,
    tokens: dict[str, str],
) -> None:
    """Render honest ML model comparison, Actual vs Predicted, and feature importance."""
    st.markdown("### 🧠 Model Performance & Leakage-Free Evaluation")
    st.caption(
        "All metrics below were measured on the held-out unseen-student test split (210 rows across 133 students, "
        "with 0 student overlap from the 529 training students)."
    )

    mode_view = st.radio(
        "Inspect Pipeline Mode",
        options=["Early Prediction (No G1/G2)", "Mid-Semester Prediction (With G1/G2)"],
        horizontal=True,
    )
    mode_key = "early_prediction" if mode_view.startswith("Early") else "midterm_prediction"
    pred_col = "early_pred_g3" if mode_key == "early_prediction" else "midterm_pred_g3"
    mode_data = metrics[mode_key]

    best_test = mode_data["best_test_metrics"]
    render_kpi_cards(
        [
            ("Selected Pipeline", mode_data["best_model"], "Lowest 5-fold GroupKFold RMSE"),
            ("Test MAE (pts / 20)", f"{best_test['mae']:.4f}", "Mean absolute error"),
            ("Test RMSE (pts / 20)", f"{best_test['rmse']:.4f}", "Root mean squared error"),
            ("Test R² Score", f"{best_test['r2']:.4f}", "Variance explained on test set"),
        ]
    )

    comp_rows = []
    for model_name, vals in mode_data["models_comparison"].items():
        comp_rows.append(
            {
                "Model": f"{model_name} (Selected)" if model_name == mode_data["best_model"] else model_name,
                "CV MAE": vals["cv_mae"],
                "CV RMSE": vals["cv_rmse"],
                "CV R²": vals["cv_r2"],
                "Test MAE": vals["mae"],
                "Test RMSE": vals["rmse"],
                "Test R²": vals["r2"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    st.markdown("#### Model Comparison Table (Real Measured Metrics)")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2, gap="medium")

    with c_left:
        fig_actual_pred = px.scatter(
            test_preds,
            x="actual_g3",
            y=pred_col,
            color="subject",
            opacity=0.8,
            template=tokens["plotly_template"],
            title=f"Actual vs. Predicted G3 ({mode_data['best_model']})",
            labels={"actual_g3": "Actual Final Grade (G3)", pred_col: "Predicted Final Grade (G3)"},
            color_discrete_map={"Math": tokens["accent"], "Portuguese": tokens["success"]},
        )
        fig_actual_pred.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=20,
            y1=20,
            line=dict(color=tokens["danger"], dash="dash", width=2),
        )
        fig_actual_pred.update_xaxes(range=[-0.5, 20.5])
        fig_actual_pred.update_yaxes(range=[-0.5, 20.5])
        st.plotly_chart(style_plotly_fig(fig_actual_pred, tokens, height=400), width="stretch")

    with c_right:
        imp_df = pd.DataFrame(mode_data["top_feature_importances"]).sort_values(
            "importance", ascending=True
        )
        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            text=imp_df["importance"].map(lambda v: f"{v:.1%}"),
            template=tokens["plotly_template"],
            title=f"Top Feature Importances ({mode_data['best_model']})",
            labels={"importance": "Normalized Importance", "feature": "Feature"},
            color="importance",
            color_continuous_scale="Blues",
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_imp, tokens, height=400), width="stretch")

    with st.expander("How We Prevented Data Leakage & Evaluated Fairly"):
        st.markdown(
            f"""
            - **Zero Student Overlap**: The UCI dataset contains **382 students** who took both Math and Portuguese.
              We grouped rows by student identity and used `GroupShuffleSplit` so all **{metrics['dataset']['train_student_groups']} training students**
              and **{metrics['dataset']['test_student_groups']} test students** are completely separate (`train_test_student_overlap = 0`).
            - **Honest Model Selection**: Candidate models (`Ridge Regression`, `Random Forest`, `Gradient Boosting`) were ranked using
              **5-fold `GroupKFold`** strictly on training data before evaluating once on the held-out test set.
            - **Why Early R² is Modest ({metrics['early_prediction']['best_test_metrics']['r2']:.4f}) vs. Mid-Semester ({metrics['midterm_prediction']['best_test_metrics']['r2']:.4f})**:
              Before any term grades exist, study habits and background explain only part of final exam variance. Once `G1` and `G2`
              are known mid-semester, prediction error drops below 1 point out of 20.
            """
        )

    render_html(
        f'<div class="ep-disclaimer">⚠️ {html.escape(DATASET_LIMITATION_NOTE)}</div>'
    )


def main() -> None:
    """Entry point for the EduPredict AI Streamlit dashboard."""
    try:
        df = get_dataset()
        metrics = get_metrics()
        test_preds = get_test_predictions()
        early_pipe, midterm_pipe = get_models()
    except Exception as exc:
        st.error(
            f"Unable to load dataset or trained models: {exc}. "
            "Please run `python -m src.data_loader` and `python -m src.train_model` first."
        )
        st.stop()

    with st.sidebar:
        render_html(
            """
            <div class="ep-sidebar-brand">
                <h2>🎓 EduPredict AI</h2>
                <p>Student Performance Prediction &amp; Study Support</p>
            </div>
            """
        )

        page = st.radio(
            "Navigation",
            options=[
                "🎯 Grade Predictor",
                "📊 Dataset Explorer",
                "🧠 Model Performance",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        dark_mode = st.toggle("Dark Theme", value=False)

        st.divider()
        st.caption("**Pipeline Status**")
        st.caption(f"• Early Model: `{metrics['early_prediction']['best_model']}`")
        st.caption(f"• Mid-Semester: `{metrics['midterm_prediction']['best_model']}`")
        st.caption(f"• Test Overlap: `{metrics['dataset']['train_test_student_overlap']}` students")
        st.divider()
        st.caption(DATASET_LIMITATION_NOTE)

    tokens = get_theme_tokens(dark_mode=dark_mode)
    inject_custom_css(tokens, dark_mode=dark_mode)

    render_html(
        """
        <div class="ep-hero">
            <div class="ep-hero-badge">MACHINE LEARNING EDUCATION ANALYTICS</div>
            <h1>EduPredict AI — Student Performance Prediction System</h1>
            <p>
                Real UCI student data, leakage-free Early &amp; Mid-Semester Scikit-learn pipelines,
                interactive visual insights, and practical study recommendations.
            </p>
        </div>
        """
    )

    render_top_kpis(metrics)

    if page == "🎯 Grade Predictor":
        render_predictor_page(early_pipe, midterm_pipe, metrics, tokens)
    elif page == "📊 Dataset Explorer":
        render_explorer_page(df, tokens)
    else:
        render_performance_page(metrics, test_preds, tokens)


if __name__ == "__main__":
    main()
