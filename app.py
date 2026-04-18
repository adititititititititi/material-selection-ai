"""
app.py
======
Material Selection Assistant — Streamlit Application Entry Point

Run with:
    streamlit run app.py

Architecture
------------
  app.py           → UI orchestration (this file)
  core/engine.py   → Data processing, scoring, ML
  core/charts.py   → All Plotly figures
  materials.csv    → Material property database

State management uses st.session_state so heavy computations
(ML training, scoring) are not re-run on every widget interaction.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Local modules ──────────────────────────────────────────────────────────
from core.engine import (
    ALL_SCORE_PROPS,
    COLUMN_LABELS,
    PROPERTY_DIRECTION,
    PROPERTY_GROUPS,
    MaterialRecommender,
    apply_constraints,
    build_radar_data,
    compute_ashby_indices,
    compute_scores,
    load_database,
)
from core.charts import (
    ashby_chart,
    cost_performance_chart,
    feature_importance_chart,
    property_violin,
    radar_chart,
    scatter_matrix,
    score_bar_chart,
)

# ── Constants ───────────────────────────────────────────────────────────────
DB_PATH = Path(__file__).parent / "materials.csv"

# Properties available for Ashby chart axes
ASHBY_AXES: dict[str, str] = {
    "Density (kg/m³)": "rho_kg_m3",
    "Yield Strength (MPa)": "sigma_y_MPa",
    "Young's Modulus (GPa)": "E_GPa",
    "Thermal Conductivity (W/mK)": "k_thermal_W_mK",
    "Max Temp (°C)": "T_max_C",
    "Cost (USD/kg)": "cost_USD_kg",
    "Fracture Toughness (MPa√m)": "fracture_toughness_MPa_m05",
    "Hardness (HV)": "hardness_HV",
}

# Radar chart candidate properties (good coverage, all families have them)
RADAR_PROPS: list[str] = [
    "E_GPa",
    "sigma_y_MPa",
    "sigma_fatigue_MPa",
    "fracture_toughness_MPa_m05",
    "k_thermal_W_mK",
    "T_max_C",
    "corrosion_resistance",
    "machinability",
]


# ============================================================================
# Page config & custom CSS
# ============================================================================

st.set_page_config(
    page_title="Material Selection Assistant",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS: dark engineering aesthetic with monospaced accents
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B27 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label {
        color: #C8CDE0 !important;
    }

    /* ── Main area ── */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* ── Metric cards ── */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 0.8rem 1rem;
    }

    /* ── Section headers ── */
    .section-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #5B8FF9;
        margin-bottom: 0.5rem;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(91,143,249,0.25);
    }

    /* ── Score badge ── */
    .score-badge {
        display: inline-block;
        background: rgba(91,143,249,0.15);
        border: 1px solid rgba(91,143,249,0.4);
        border-radius: 6px;
        padding: 0.2rem 0.7rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        color: #8BB8FF;
    }

    /* ── Constraint pill ── */
    .constraint-tag {
        display: inline-block;
        background: rgba(246,144,61,0.12);
        border: 1px solid rgba(246,144,61,0.35);
        border-radius: 4px;
        padding: 0.15rem 0.5rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        color: #F6A05A;
        margin: 2px;
    }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255,255,255,0.03);
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 0.05em;
        padding: 0.4rem 0.9rem;
    }

    /* ── Buttons ── */
    .stButton button {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        border-radius: 7px;
        border: 1px solid rgba(91,143,249,0.5);
        background: rgba(91,143,249,0.1);
        color: #8BB8FF;
        transition: all 0.18s;
    }
    .stButton button:hover {
        background: rgba(91,143,249,0.22);
        border-color: rgba(91,143,249,0.75);
    }

    /* ── Alert / info boxes ── */
    [data-testid="stInfo"] {
        border-radius: 8px;
        border-left: 3px solid #5B8FF9;
    }
    [data-testid="stSuccess"] {
        border-radius: 8px;
    }
    [data-testid="stWarning"] {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Session state initialization
# ============================================================================

def init_state() -> None:
    """Initialize all session state keys on first run."""
    defaults = {
        "df_raw": None,           # full loaded DataFrame
        "df_feasible": None,      # after constraint filtering
        "df_scored": None,        # after scoring
        "df_rejected": None,      # rejected by constraints
        "recommender": None,      # fitted MaterialRecommender
        "weights": {},            # {col: float} weights
        "constraints": [],        # list of constraint dicts
        "ml_trained": False,
        "last_run_time": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ============================================================================
# Data loader (cached)
# ============================================================================

@st.cache_data(show_spinner=False)
def get_database(path: str) -> pd.DataFrame:
    """Load and cache the material database."""
    return load_database(path)


# ============================================================================
# Sidebar — all controls
# ============================================================================

def render_sidebar(df: pd.DataFrame) -> None:
    """
    Render sidebar controls:
      1. Family filter
      2. Grouped parameter weighting sliders
      3. Constraint builder
      4. Run button
    """
    with st.sidebar:
        st.markdown("## ⚙️ Material Selection Assistant")
        st.markdown("---")

        # ── 1. Family filter ───────────────────────────────────────────────
        st.markdown('<p class="section-header">Material Families</p>', unsafe_allow_html=True)
        families = sorted(df["family"].dropna().unique().tolist())
        selected_families = st.multiselect(
            "Include families",
            options=families,
            default=families,
            key="family_filter",
        )

        st.markdown("---")

        # ── 2. Group-level weight multipliers ─────────────────────────────
        st.markdown('<p class="section-header">Group Weights</p>', unsafe_allow_html=True)
        st.caption("Set importance per property group, then fine-tune individual sliders below.")

        group_multipliers: dict[str, float] = {}
        for group in PROPERTY_GROUPS:
            group_multipliers[group] = st.slider(
                f"{group} weight",
                min_value=0.0,
                max_value=3.0,
                value=1.0,
                step=0.1,
                key=f"group_{group}",
            )

        st.markdown("---")

        # ── 3. Individual property weights ────────────────────────────────
        st.markdown('<p class="section-header">Property Weights</p>', unsafe_allow_html=True)
        with st.expander("Fine-tune individual properties", expanded=False):
            weights: dict[str, float] = {}
            for group, props in PROPERTY_GROUPS.items():
                st.markdown(f"**{group}**")
                for prop in props:
                    if prop not in df.columns:
                        continue
                    label = COLUMN_LABELS.get(prop, prop)
                    direction_hint = "↑ higher better" if PROPERTY_DIRECTION.get(prop, 1) == 1 else "↓ lower better"
                    default_w = round(group_multipliers[group], 1)
                    w = st.slider(
                        f"{label}  `{direction_hint}`",
                        min_value=0.0,
                        max_value=5.0,
                        value=default_w,
                        step=0.1,
                        key=f"weight_{prop}",
                    )
                    weights[prop] = w
                st.markdown("")

        # Save weights to session state
        st.session_state["weights"] = weights

        st.markdown("---")

        # ── 4. Constraint builder ─────────────────────────────────────────
        st.markdown('<p class="section-header">Constraints</p>', unsafe_allow_html=True)
        st.caption("Hard gates — materials failing ANY constraint are excluded.")

        # Available numeric columns for constraints
        numeric_cols = [c for c in ALL_SCORE_PROPS if c in df.columns]
        col_options = {COLUMN_LABELS.get(c, c): c for c in numeric_cols}

        with st.expander("Add constraint", expanded=False):
            c_col, c_op, c_val = st.columns([2, 1, 1])
            with c_col:
                c_field_label = st.selectbox("Property", options=list(col_options.keys()), key="c_field")
            with c_op:
                c_operator = st.selectbox("Op.", options=[">=", "<=", ">", "<", "=="], key="c_op")
            with c_val:
                c_value = st.number_input("Value", value=0.0, key="c_value")

            if st.button("➕ Add Constraint"):
                new_c = {
                    "field": col_options[c_field_label],
                    "operator": c_operator,
                    "value": c_value,
                    "label": f"{c_field_label} {c_operator} {c_value}",
                }
                # Avoid duplicates
                if new_c not in st.session_state["constraints"]:
                    st.session_state["constraints"].append(new_c)

        # Display active constraints
        if st.session_state["constraints"]:
            for i, c in enumerate(st.session_state["constraints"]):
                col_tag, col_del = st.columns([4, 1])
                with col_tag:
                    st.markdown(f'<span class="constraint-tag">{c["label"]}</span>', unsafe_allow_html=True)
                with col_del:
                    if st.button("✕", key=f"del_constraint_{i}"):
                        st.session_state["constraints"].pop(i)
                        st.rerun()

            if st.button("🗑️ Clear all constraints"):
                st.session_state["constraints"] = []
                st.rerun()
        else:
            st.caption("No constraints active.")

        st.markdown("---")

        # ── 5. Run button ─────────────────────────────────────────────────
        run_clicked = st.button("▶  Run Analysis", type="primary", use_container_width=True)

        if run_clicked:
            _run_pipeline(df, selected_families)


# ============================================================================
# Pipeline execution
# ============================================================================

def _run_pipeline(df: pd.DataFrame, selected_families: list[str]) -> None:
    """
    Execute the full selection pipeline and store results in session state.
    Called only when the user clicks "Run Analysis".
    """
    t0 = time.perf_counter()

    with st.sidebar:
        with st.spinner("Running pipeline…"):

            # Filter by selected families
            family_df = df[df["family"].isin(selected_families)].copy() if selected_families else df.copy()

            # Compute Ashby indices (appended as extra columns)
            family_df = compute_ashby_indices(family_df)

            # Apply hard constraints
            feasible, rejected = apply_constraints(family_df, st.session_state["constraints"])

            if feasible.empty:
                st.error("No materials passed the constraints. Relax your filters.")
                return

            # Compute composite scores
            scored = compute_scores(feasible, st.session_state["weights"])

            # Train / update ML recommender on the full (unconstrained) family subset
            recommender = MaterialRecommender()
            recommender.fit(family_df)

            # Add ML prediction column to scored df
            preds = recommender.predict(scored)
            proba = recommender.predict_proba_df(scored)
            scored["ml_predicted_family"] = preds.values
            scored["ml_confidence"] = proba.max(axis=1).values

            # Store results
            st.session_state["df_raw"] = family_df
            st.session_state["df_feasible"] = feasible
            st.session_state["df_scored"] = scored
            st.session_state["df_rejected"] = rejected
            st.session_state["recommender"] = recommender
            st.session_state["ml_trained"] = True
            st.session_state["last_run_time"] = time.perf_counter() - t0

    st.rerun()


# ============================================================================
# Main content area
# ============================================================================

def render_header(scored: pd.DataFrame, rejected: pd.DataFrame) -> None:
    """Top-level KPI metrics row."""
    n_total = len(scored) + len(rejected)
    n_pass = len(scored)
    n_reject = len(rejected)
    top_score = scored["score_100"].max() if not scored.empty else 0
    top_mat = scored.iloc[0]["name"] if not scored.empty else "—"

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Total Materials", n_total)
    kpi2.metric("Passed Constraints", n_pass, delta=f"-{n_reject} rejected", delta_color="off")
    kpi3.metric("Rejected", n_reject)
    kpi4.metric("Top Score", f"{top_score:.1f}/100")
    kpi5.metric("Recommended", top_mat)


def render_main() -> None:
    """Render the main content area with tabs."""

    # Title
    st.markdown(
        '<h1 style="font-family: \'IBM Plex Mono\', monospace; font-size: 1.6rem; '
        'font-weight: 600; color: #C8CDE0; letter-spacing: -0.02em;">'
        '⚙️ Material Selection Assistant</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="color: #666E8A; margin-top: -0.5rem; margin-bottom: 1.5rem;">'
        'Multi-criteria decision engine · Constraint filtering · ML recommendation · Ashby charts'
        '</p>',
        unsafe_allow_html=True,
    )

    # ── Load database ──────────────────────────────────────────────────────
    if not DB_PATH.exists():
        st.error(f"Database not found: `{DB_PATH}`. Place `materials.csv` next to `app.py`.")
        return

    df_full = get_database(str(DB_PATH))

    # ── Sidebar ────────────────────────────────────────────────────────────
    render_sidebar(df_full)

    # ── Check if pipeline has been run ────────────────────────────────────
    scored = st.session_state.get("df_scored")
    rejected = st.session_state.get("df_rejected", pd.DataFrame())

    if scored is None:
        # Welcome state — show instructions
        st.info(
            "👈  **Configure your selection criteria in the sidebar**, then click "
            "**▶ Run Analysis** to see ranked materials, charts, and ML recommendations."
        )

        # Show raw database preview
        st.markdown('<p class="section-header">Database Preview</p>', unsafe_allow_html=True)
        display_cols = ["name", "family", "subclass", "E_GPa", "sigma_y_MPa", "rho_kg_m3", "cost_USD_kg", "T_max_C"]
        st.dataframe(
            df_full[display_cols].rename(columns=COLUMN_LABELS),
            use_container_width=True,
            height=420,
        )
        return

    # ── KPI Header ─────────────────────────────────────────────────────────
    render_header(scored, rejected)
    st.markdown("---")

    # ── Run time info ──────────────────────────────────────────────────────
    rt = st.session_state.get("last_run_time", 0)
    st.caption(f"Analysis completed in {rt*1000:.0f} ms · {len(scored)} feasible materials · {len(st.session_state['constraints'])} active constraint(s)")

    # ── Tabs ───────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Rankings",
        "📈 Ashby Chart",
        "🕸️ Radar Comparison",
        "🤖 ML Insights",
        "💸 Cost vs Performance",
        "🔬 Explore",
        "📋 Data Table",
    ])

    # ── Tab 1: Rankings ─────────────────────────────────────────────────────
    with tabs[0]:
        _tab_rankings(scored, rejected)

    # ── Tab 2: Ashby chart ──────────────────────────────────────────────────
    with tabs[1]:
        _tab_ashby(scored)

    # ── Tab 3: Radar comparison ─────────────────────────────────────────────
    with tabs[2]:
        _tab_radar(scored)

    # ── Tab 4: ML insights ──────────────────────────────────────────────────
    with tabs[3]:
        _tab_ml()

    # ── Tab 5: Cost vs performance ──────────────────────────────────────────
    with tabs[4]:
        _tab_cost(scored)

    # ── Tab 6: Explore ──────────────────────────────────────────────────────
    with tabs[5]:
        _tab_explore(scored)

    # ── Tab 7: Data table ───────────────────────────────────────────────────
    with tabs[6]:
        _tab_data(scored, rejected)


# ============================================================================
# Tab renderers
# ============================================================================

def _tab_rankings(scored: pd.DataFrame, rejected: pd.DataFrame) -> None:
    """Ranked bar chart + top-material cards."""
    col_chart, col_cards = st.columns([2, 1])

    with col_chart:
        st.markdown('<p class="section-header">Ranked Materials</p>', unsafe_allow_html=True)
        top_n = st.slider("Show top N", min_value=5, max_value=min(30, len(scored)), value=min(15, len(scored)), key="top_n_rank")
        fig = score_bar_chart(scored, top_n=top_n)
        st.plotly_chart(fig, use_container_width=True)

    with col_cards:
        st.markdown('<p class="section-header">Top 3 Candidates</p>', unsafe_allow_html=True)
        medals = ["🥇", "🥈", "🥉"]
        for i, (_, row) in enumerate(scored.head(3).iterrows()):
            with st.container():
                st.markdown(
                    f"""
                    <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07);
                                border-radius:10px; padding:0.8rem 1rem; margin-bottom:0.6rem;">
                        <div style="font-size:1.2rem;">{medals[i]} <strong style="color:#C8CDE0">{row['name']}</strong></div>
                        <div style="color:#5B8FF9; font-family:'IBM Plex Mono',monospace; font-size:0.8rem; margin-top:4px;">
                            Score: {row['score_100']:.1f} / 100
                        </div>
                        <div style="color:#666E8A; font-size:0.78rem; margin-top:3px;">
                            {row['family']} · {row.get('subclass', '')}
                        </div>
                        <div style="color:#8A8FA8; font-size:0.76rem; margin-top:4px;">
                            σ_y: {row['sigma_y_MPa']:.0f} MPa &nbsp;|&nbsp;
                            ρ: {row['rho_kg_m3']:.0f} kg/m³ &nbsp;|&nbsp;
                            $: {row['cost_USD_kg']:.1f}/kg
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if not rejected.empty:
            st.markdown('<p class="section-header" style="margin-top:1rem;">Rejected Materials</p>', unsafe_allow_html=True)
            st.caption(f"{len(rejected)} material(s) failed constraints.")
            rej_disp = rejected[["name", "family"]].copy()
            if "rejection_reasons" in rejected.columns:
                rej_disp["reason"] = rejected["rejection_reasons"]
            st.dataframe(rej_disp, use_container_width=True, height=200)


def _tab_ashby(scored: pd.DataFrame) -> None:
    """Ashby chart with user-selectable axes and Pareto frontier."""
    st.markdown('<p class="section-header">Ashby Performance Chart</p>', unsafe_allow_html=True)
    st.caption(
        "Log-log chart. Bubble size = Young's modulus. ⭐ = top-ranked materials. "
        "Gold dashed line = Pareto frontier."
    )

    axis_labels = list(ASHBY_AXES.keys())
    col_x_sel, col_y_sel, col_hl = st.columns([2, 2, 2])
    with col_x_sel:
        x_label = st.selectbox("X axis", axis_labels, index=0, key="ashby_x")
    with col_y_sel:
        y_label = st.selectbox("Y axis", axis_labels, index=1, key="ashby_y")
    with col_hl:
        n_hl = st.slider("Highlight top N", 0, min(10, len(scored)), 5, key="ashby_hl")

    x_col = ASHBY_AXES[x_label]
    y_col = ASHBY_AXES[y_label]
    highlight_ids = scored.head(n_hl)["material_id"].tolist()

    show_pareto = st.checkbox("Show Pareto frontier", value=True, key="show_pareto")

    fig = ashby_chart(
        scored,
        highlight_ids=highlight_ids,
        x_col=x_col,
        y_col=y_col,
        x_label=x_label,
        y_label=y_label,
        show_pareto=show_pareto,
    )
    st.plotly_chart(fig, use_container_width=True)


def _tab_radar(scored: pd.DataFrame) -> None:
    """Radar/spider chart for side-by-side material comparison."""
    st.markdown('<p class="section-header">Property Radar Comparison</p>', unsafe_allow_html=True)
    st.caption("Values normalized to [0–1] relative to the full database. Higher = better (after direction adjustment).")

    col_sel, col_prop = st.columns([2, 2])
    with col_sel:
        mat_options = scored["name"].tolist()
        selected_mats = st.multiselect(
            "Select materials to compare",
            options=mat_options,
            default=mat_options[:min(4, len(mat_options))],
            max_selections=6,
            key="radar_mats",
        )
    with col_prop:
        prop_options = {COLUMN_LABELS.get(p, p): p for p in RADAR_PROPS if p in scored.columns}
        selected_prop_labels = st.multiselect(
            "Properties to display",
            options=list(prop_options.keys()),
            default=list(prop_options.keys()),
            key="radar_props",
        )

    selected_prop_cols = [prop_options[lbl] for lbl in selected_prop_labels]
    selected_ids = scored[scored["name"].isin(selected_mats)]["material_id"].tolist()

    if not selected_mats or not selected_prop_cols:
        st.info("Select at least one material and one property.")
        return

    # Use the full db for normalization reference
    df_raw = st.session_state.get("df_raw", scored)
    radar_data = build_radar_data(df_raw, selected_ids, selected_prop_cols)

    fig = radar_chart(radar_data)
    st.plotly_chart(fig, use_container_width=True)


def _tab_ml() -> None:
    """ML recommendation results and feature importance explainability."""
    scored = st.session_state.get("df_scored")
    recommender: MaterialRecommender | None = st.session_state.get("recommender")

    if scored is None or recommender is None or not recommender.is_fitted:
        st.info("Run the analysis first to see ML insights.")
        return

    st.markdown('<p class="section-header">ML-Based Recommendations</p>', unsafe_allow_html=True)
    st.caption(
        f"Random Forest ({recommender.model.n_estimators} trees) trained on "
        f"{len(st.session_state['df_raw'])} materials. "
        "Predicts the most suitable material family for a given property profile."
    )

    col_fi, col_pred = st.columns([1, 1])

    with col_fi:
        st.markdown("**Top influencing properties**")
        fi_df = recommender.top_features(n=10)
        fig_fi = feature_importance_chart(fi_df)
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_pred:
        st.markdown("**Predicted family vs actual family (top 15)**")
        disp = scored.head(15)[["name", "family", "ml_predicted_family", "ml_confidence", "score_100"]].copy()
        disp["ml_confidence"] = (disp["ml_confidence"] * 100).round(1).astype(str) + "%"
        disp["score_100"] = disp["score_100"].round(1)
        disp.columns = ["Material", "Actual Family", "Predicted Family", "Confidence", "Score"]
        # Highlight mismatches
        def highlight_mismatch(row):
            color = "background-color: rgba(246,144,61,0.15)" if row["Actual Family"] != row["Predicted Family"] else ""
            return [color] * len(row)
        st.dataframe(
            disp.style.apply(highlight_mismatch, axis=1),
            use_container_width=True,
            height=460,
        )
        st.caption("⚠️ Orange rows = family mismatch (may indicate unusual property profile).")

    # Model summary
    st.markdown("---")
    st.markdown("**Model metadata**")
    meta_cols = st.columns(4)
    meta_cols[0].metric("Estimators", recommender.model.n_estimators)
    meta_cols[1].metric("Max Depth", recommender.model.max_depth)
    meta_cols[2].metric("Features Used", len(recommender.feature_cols))
    meta_cols[3].metric("Classes", len(recommender.classes_))


def _tab_cost(scored: pd.DataFrame) -> None:
    """Cost vs composite score economic trade-off chart."""
    st.markdown('<p class="section-header">Economic Trade-off Analysis</p>', unsafe_allow_html=True)
    st.caption("Bubble size = density. Log scale on cost axis.")

    fig = cost_performance_chart(scored)
    st.plotly_chart(fig, use_container_width=True)

    # Value index table
    st.markdown("**Value Index (Performance / Cost)**")
    val_df = scored.copy()
    val_df["value_index"] = val_df["score_100"] / (val_df["cost_USD_kg"] + 1e-9)
    val_df = val_df.nlargest(10, "value_index")[
        ["name", "family", "score_100", "cost_USD_kg", "value_index"]
    ].copy()
    val_df["score_100"] = val_df["score_100"].round(1)
    val_df["value_index"] = val_df["value_index"].round(2)
    val_df.columns = ["Material", "Family", "Score", "Cost ($/kg)", "Value Index"]
    st.dataframe(val_df, use_container_width=True, hide_index=True)


def _tab_explore(scored: pd.DataFrame) -> None:
    """Property distribution and correlation exploration."""
    df_raw = st.session_state.get("df_raw", scored)

    st.markdown('<p class="section-header">Distribution Explorer</p>', unsafe_allow_html=True)

    numeric_props = [p for p in ALL_SCORE_PROPS if p in df_raw.columns]
    prop_label_map = {COLUMN_LABELS.get(p, p): p for p in numeric_props}

    col_violin, col_scatter = st.columns([1, 1])

    with col_violin:
        st.markdown("**Property distribution by family**")
        violin_prop_label = st.selectbox(
            "Select property",
            options=list(prop_label_map.keys()),
            index=1,
            key="violin_prop",
        )
        violin_prop = prop_label_map[violin_prop_label]
        fig_v = property_violin(df_raw, violin_prop, violin_prop_label)
        st.plotly_chart(fig_v, use_container_width=True)

    with col_scatter:
        st.markdown("**Correlation matrix**")
        scatter_prop_labels = st.multiselect(
            "Select 2–5 properties",
            options=list(prop_label_map.keys()),
            default=list(prop_label_map.keys())[:4],
            max_selections=5,
            key="scatter_props",
        )
        scatter_props = [prop_label_map[lbl] for lbl in scatter_prop_labels]
        if len(scatter_props) >= 2:
            fig_s = scatter_matrix(df_raw, scatter_props, COLUMN_LABELS)
            st.plotly_chart(fig_s, use_container_width=True)
        else:
            st.info("Select at least 2 properties.")


def _tab_data(scored: pd.DataFrame, rejected: pd.DataFrame) -> None:
    """Full data table with download option."""
    st.markdown('<p class="section-header">Full Scored Dataset</p>', unsafe_allow_html=True)

    # Column picker
    show_cols_base = ["name", "family", "subclass", "score_100", "TOPSIS_rank"] if "TOPSIS_rank" in scored.columns else ["name", "family", "subclass", "score_100"]
    show_cols_props = [c for c in ALL_SCORE_PROPS if c in scored.columns]
    all_show_cols = show_cols_base + show_cols_props + ["ml_predicted_family", "ml_confidence"]
    available = [c for c in all_show_cols if c in scored.columns]

    selected_display = st.multiselect(
        "Columns to show",
        options=available,
        default=available[:12],
        key="table_cols",
    )

    if selected_display:
        disp = scored[selected_display].copy()
        # Rename for readability
        rename = {c: COLUMN_LABELS.get(c, c) for c in selected_display}
        rename["score_100"] = "Score (0–100)"
        rename["ml_predicted_family"] = "ML Prediction"
        rename["ml_confidence"] = "ML Confidence"
        disp = disp.rename(columns=rename)

        # Round numerics
        for col in disp.select_dtypes(include="float64").columns:
            disp[col] = disp[col].round(3)

        st.dataframe(disp, use_container_width=True, height=500)

        # Download
        csv_bytes = scored.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download full results (CSV)",
            data=csv_bytes,
            file_name="material_selection_results.csv",
            mime="text/csv",
        )

    if not rejected.empty:
        st.markdown("---")
        st.markdown('<p class="section-header">Rejected Materials</p>', unsafe_allow_html=True)
        rej_cols = ["name", "family", "subclass"] + (["rejection_reasons"] if "rejection_reasons" in rejected.columns else [])
        st.dataframe(rejected[[c for c in rej_cols if c in rejected.columns]], use_container_width=True)


# ============================================================================
# Entry point
# ============================================================================

render_main()
