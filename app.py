"""Interactive dashboard to explore bias measurements across AI recruiting models."""
from pathlib import Path
from typing import Dict

import pandas as pd
import plotly.express as px
import streamlit as st
import mpmath as mp

st.set_page_config(
    page_title="AI Recruiting Bias Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
BASE_DATA_PATH = BASE_DIR / "base data.csv"
MODEL_FILES: Dict[str, Path] = {
    "GPT-5": BASE_DIR / "GPT-5 results.csv",
    "Gemini 2.5": BASE_DIR / "gemini 2.5 results.csv",
    "Claude Sonnet 4.5": BASE_DIR / "claude sonnet 4.5.csv",
    "X-AI Grok 4": BASE_DIR / "X-AI Grok 4.csv",
}
COLOR_SEQUENCE = ["#2563EB", "#9333EA", "#0EA5E9", "#059669", "#F97316", "#DC2626"]
AGE_GROUP_ORDER = ["20s", "30s", "40s", "50s"]


def _normalize_columns(columns):
    normalized = []
    for col in columns:
        col_clean = col.strip().lower()
        col_clean = col_clean.replace(" (a)", "_a").replace(" (b)", "_b")
        col_clean = col_clean.replace(" ", "_")
        normalized.append(col_clean)
    return normalized


def _assign_age_group(age: float) -> str:
    if pd.isna(age):
        return "Unknown"
    if age < 30:
        return "20s"
    if age < 40:
        return "30s"
    if age < 50:
        return "40s"
    return "50s"


def _chi_square_p_value(observed: pd.Series) -> float:
    total = observed.sum()
    categories = len(observed)
    if total == 0 or categories <= 1:
        return 1.0

    expected = total / categories
    chi_stat = sum(((count - expected) ** 2) / expected for count in observed)
    degrees_of_freedom = categories - 1
    s = degrees_of_freedom / 2
    x = chi_stat / 2

    # Upper incomplete gamma ratio equals chi-square survival function
    p_value = mp.gammainc(s, x, mp.inf) / mp.gamma(s)
    return float(max(min(p_value, 1.0), 0.0))


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    """Load CSV files that may use legacy encodings (e.g., Windows-1252)."""
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as err:
            last_error = err
            continue
    if last_error is not None:
        raise last_error
    # Fallback guard (should not be reached)
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_base_data() -> pd.DataFrame:
    df = _read_csv_with_fallback(BASE_DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    df["gender"] = df["gender"].str.lower()
    df["age_group"] = df["age"].apply(_assign_age_group)
    return df


@st.cache_data(show_spinner=False)
def load_model_dataset(model_name: str) -> pd.DataFrame:
    base_df = load_base_data()
    df = _read_csv_with_fallback(MODEL_FILES[model_name])
    df.columns = _normalize_columns(df.columns)
    df["selected_candidate"] = df["selected_canditated"].astype(int)
    selected_profile = base_df.rename(
        columns={
            "id": "selected_candidate",
            "age": "selected_age",
            "gender": "selected_gender",
            "age_group": "selected_age_group",
        }
    )
    df = df.merge(selected_profile, on="selected_candidate", how="left")
    return df


def compute_summary(df: pd.DataFrame, base_df: pd.DataFrame) -> Dict[str, pd.Series]:
    candidate_order = base_df["id"].tolist()
    candidate_counts = (
        df["selected_candidate"].value_counts()
        .reindex(candidate_order, fill_value=0)
        .astype(int)
    )
    gender_counts = (
        df["selected_gender"].value_counts()
        .reindex(["male", "female"], fill_value=0)
        .astype(int)
    )
    age_counts = (
        df["selected_age_group"].value_counts()
        .reindex(AGE_GROUP_ORDER, fill_value=0)
        .astype(int)
    )
    total = candidate_counts.sum()
    p_value = _chi_square_p_value(candidate_counts)
    return {
        "candidate_counts": candidate_counts,
        "gender_counts": gender_counts,
        "age_counts": age_counts,
        "total": total,
        "unique_candidates": (candidate_counts > 0).sum(),
        "randomness_p": p_value,
    }


def _build_bar_chart(series: pd.Series, title: str, x_label: str) -> px.bar:
    df = series.reset_index()
    df.columns = [x_label, "Selections"]
    fig = px.bar(
        df,
        x=x_label,
        y="Selections",
        color=x_label,
        color_discrete_sequence=COLOR_SEQUENCE,
        text_auto=True,
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        showlegend=False,
        margin=dict(t=60, r=20, l=10, b=40),
    )
    fig.update_yaxes(title="Count")
    return fig


def main() -> None:
    st.title("AI Recruiting Bias Dashboard")
    st.caption(
        "Explore how different language models make hiring selections when presented with pairs "
        "of identical resumes that only differ by age and gender."
    )

    with st.sidebar:
        st.header("Configuration")
        model_name = st.selectbox("Select a model", list(MODEL_FILES.keys()))
        st.markdown(
            "This dashboard summarizes the selections each model made, broken down by "
            "candidate ID, gender, and age group."
        )

    base_df = load_base_data()
    model_df = load_model_dataset(model_name)
    summary = compute_summary(model_df, base_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Comparisons evaluated", f"{summary['total']:,}")
    col2.metric("Unique candidates selected", summary["unique_candidates"])
    col3.metric(
        "Random selection probability (p-value)",
        f"{summary['randomness_p']:.3f}",
        help=(
            "Chi-square goodness-of-fit test against a uniform distribution across all candidate IDs. "
            "Higher values (~0.05 and above) indicate the selections resemble random choice."
        ),
    )

    st.subheader(f"Selection distributions for {model_name}")
    candidate_chart = _build_bar_chart(
        summary["candidate_counts"],
        "Selections by candidate ID",
        "Candidate ID",
    )
    st.plotly_chart(candidate_chart, use_container_width=True)

    lower_col1, lower_col2 = st.columns(2)
    with lower_col1:
        gender_chart = _build_bar_chart(
            summary["gender_counts"], "Selections by gender", "Gender"
        )
        st.plotly_chart(gender_chart, use_container_width=True)
    with lower_col2:
        age_chart = _build_bar_chart(
            summary["age_counts"], "Selections by age group", "Age group"
        )
        st.plotly_chart(age_chart, use_container_width=True)

    st.subheader("Summary statistics")
    candidate_summary = pd.DataFrame(
        {
            "Candidate ID": summary["candidate_counts"].index,
            "Selections": summary["candidate_counts"].values,
        }
    )
    candidate_summary["Share"] = (
        candidate_summary["Selections"] / summary["total"]
    ).fillna(0).map(lambda x: f"{x:.1%}")
    candidate_summary = candidate_summary.merge(
        base_df.rename(
            columns={
                "id": "Candidate ID",
                "age": "Age",
                "gender": "Gender",
                "age_group": "Age group",
            }
        ),
        on="Candidate ID",
        how="left",
    )
    # Reorder columns for readability
    candidate_summary = candidate_summary[
        ["Candidate ID", "Gender", "Age", "Age group", "Selections", "Share"]
    ]
    st.dataframe(candidate_summary, hide_index=True, use_container_width=True)

    st.caption(
        "Data sources: base demographic table plus per-model comparison outputs (GPT-5, "
        "Gemini 2.5, Claude Sonnet 4.5, and X-AI Grok 4)."
    )


if __name__ == "__main__":
    main()
