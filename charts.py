"""
core/charts.py
==============
All Plotly figure builders for the Material Selection Assistant.
Each function returns a go.Figure — no Streamlit calls here.

Design philosophy: dark industrial theme with accent colors per material family.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------

FAMILY_COLORS: dict[str, str] = {
    "Metal":     "#5B8FF9",
    "Polymer":   "#5AD8A6",
    "Ceramic":   "#F6903D",
    "Composite": "#E86452",
    "Natural":   "#CDDC39",
    "Unknown":   "#9E9E9E",
}

PLOT_BG = "rgba(18, 22, 36, 0.0)"   # transparent — inherits Streamlit bg
PAPER_BG = "rgba(0, 0, 0, 0.0)"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
TICK_COLOR = "#8A8FA8"
TEXT_COLOR = "#C8CDE0"

BASE_LAYOUT = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=PLOT_BG,
    font=dict(family="IBM Plex Mono, monospace", color=TEXT_COLOR, size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    legend=dict(
        bgcolor="rgba(255,255,255,0.04)",
        bordercolor="rgba(255,255,255,0.12)",
        borderwidth=1,
    ),
)

AXIS_STYLE = dict(
    gridcolor=GRID_COLOR,
    linecolor="rgba(255,255,255,0.15)",
    tickcolor=TICK_COLOR,
    tickfont=dict(color=TICK_COLOR),
    zerolinecolor="rgba(255,255,255,0.15)",
)


def _family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, FAMILY_COLORS["Unknown"])


# ---------------------------------------------------------------------------
# 1. Score bar chart — top-N materials ranked
# ---------------------------------------------------------------------------

def score_bar_chart(scored_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """
    Horizontal bar chart of the top-N materials by composite score.
    Bars are colored by material family.
    """
    top = scored_df.head(top_n).copy()
    top = top.sort_values("score_100")  # ascending so best is at top

    colors = [_family_color(f) for f in top["family"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=top["score_100"],
        y=top["name"],
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=0.5),
        ),
        text=[f"{v:.1f}" for v in top["score_100"]],
        textposition="outside",
        textfont=dict(size=11, color=TEXT_COLOR),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Score: %{x:.2f}<br>"
            "<extra></extra>"
        ),
    ))

    # Add family legend traces (invisible bars, for legend only)
    for fam, col in FAMILY_COLORS.items():
        if fam in top["family"].values:
            fig.add_trace(go.Bar(
                x=[None], y=[None],
                name=fam,
                marker_color=col,
                showlegend=True,
            ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Material Performance Ranking", font=dict(size=15, color=TEXT_COLOR)),
        xaxis=dict(title="Composite Score (0–100)", range=[0, 110], **AXIS_STYLE),
        yaxis=dict(title="", **AXIS_STYLE),
        barmode="overlay",
        showlegend=True,
        height=max(350, top_n * 30),
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Ashby chart — strength vs density (log-log)
# ---------------------------------------------------------------------------

def ashby_chart(
    df: pd.DataFrame,
    highlight_ids: list[str] | None = None,
    x_col: str = "rho_kg_m3",
    y_col: str = "sigma_y_MPa",
    x_label: str = "Density (kg/m³)",
    y_label: str = "Yield Strength (MPa)",
    show_pareto: bool = True,
) -> go.Figure:
    """
    Classic Ashby bubble chart on log-log axes.
    Bubble size encodes Young's modulus; color encodes family.
    Pareto frontier is highlighted with a dashed line.
    """
    if df.empty:
        return go.Figure()

    plot_df = df.copy()
    plot_df = plot_df.dropna(subset=[x_col, y_col])

    # Normalize bubble size (E_GPa)
    e_vals = plot_df["E_GPa"].clip(lower=0.1).values
    bubble_size = 6 + 18 * (np.log1p(e_vals) / np.log1p(e_vals.max()))

    fig = go.Figure()

    # Plot each family as a separate trace for clean legend
    for fam, color in FAMILY_COLORS.items():
        mask = plot_df["family"] == fam
        if not mask.any():
            continue
        sub = plot_df[mask]
        is_highlight = (
            sub["material_id"].isin(highlight_ids) if highlight_ids else pd.Series(False, index=sub.index)
        )

        fig.add_trace(go.Scatter(
            x=sub[x_col],
            y=sub[y_col],
            mode="markers+text",
            name=fam,
            marker=dict(
                size=bubble_size[mask.values],
                color=color,
                opacity=0.85,
                line=dict(
                    color=["#FFFFFF" if h else "rgba(255,255,255,0.2)" for h in is_highlight],
                    width=[2.5 if h else 0.5 for h in is_highlight],
                ),
                symbol=["star" if h else "circle" for h in is_highlight],
            ),
            text=[row["name"] if row["material_id"] in (highlight_ids or []) else ""
                  for _, row in sub.iterrows()],
            textposition="top center",
            textfont=dict(size=10, color="#FFFFFF"),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"{x_label}: %{{x:.0f}}<br>"
                f"{y_label}: %{{y:.0f}}<br>"
                "E: %{customdata[1]:.1f} GPa<br>"
                "<extra>%{name}</extra>"
            ),
            customdata=np.stack([sub["name"].values, sub["E_GPa"].values], axis=1),
        ))

    # Pareto frontier line
    if show_pareto and len(plot_df) > 2:
        from core.engine import pareto_front
        pf = pareto_front(plot_df, x_col, y_col, dir_x="minimize", dir_y="maximize")
        if not pf.empty:
            pf = pf.sort_values(x_col)
            fig.add_trace(go.Scatter(
                x=pf[x_col],
                y=pf[y_col],
                mode="lines",
                name="Pareto frontier",
                line=dict(color="#FFD700", width=1.5, dash="dot"),
                hoverinfo="skip",
            ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text=f"Ashby Chart — {y_label} vs {x_label}",
            font=dict(size=15, color=TEXT_COLOR),
        ),
        xaxis=dict(
            title=x_label,
            type="log",
            **AXIS_STYLE,
        ),
        yaxis=dict(
            title=y_label,
            type="log",
            **AXIS_STYLE,
        ),
        height=520,
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Radar / spider chart — property comparison
# ---------------------------------------------------------------------------

def radar_chart(radar_data: dict[str, dict[str, float]]) -> go.Figure:
    """
    Spider/radar chart comparing multiple materials across selected properties.

    Parameters
    ----------
    radar_data : {material_name: {property_label: normalized_value (0–1)}}
    """
    if not radar_data:
        return go.Figure()

    # Collect all property labels in consistent order
    all_props = list(next(iter(radar_data.values())).keys())

    palette = ["#5B8FF9", "#5AD8A6", "#F6903D", "#E86452", "#CDDC39", "#C77DFF"]

    fig = go.Figure()
    for i, (mat_name, prop_vals) in enumerate(radar_data.items()):
        vals = [prop_vals.get(p, 0.0) for p in all_props]
        # Close the polygon
        vals_closed = vals + [vals[0]]
        props_closed = all_props + [all_props[0]]
        color = palette[i % len(palette)]

        fig.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=props_closed,
            fill="toself",
            name=mat_name,
            line=dict(color=color, width=2),
            fillcolor=color.replace(")", ", 0.12)").replace("rgb", "rgba") if color.startswith("rgb") else color + "1E",
            opacity=0.9,
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Radar Comparison", font=dict(size=15, color=TEXT_COLOR)),
        polar=dict(
            bgcolor="rgba(255,255,255,0.02)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickcolor=TICK_COLOR,
                tickfont=dict(color=TICK_COLOR, size=10),
                gridcolor=GRID_COLOR,
                linecolor="rgba(255,255,255,0.1)",
            ),
            angularaxis=dict(
                tickfont=dict(color=TEXT_COLOR, size=10),
                linecolor="rgba(255,255,255,0.15)",
                gridcolor=GRID_COLOR,
            ),
        ),
        height=480,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.04)",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Feature importance bar chart (ML explainability)
# ---------------------------------------------------------------------------

def feature_importance_chart(fi_df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart of top feature importances from the Random Forest.
    fi_df must have columns: label, importance_pct
    """
    fi = fi_df.sort_values("importance_pct")

    # Color gradient: low importance = muted, high = bright
    max_imp = fi["importance_pct"].max()
    colors = [
        f"rgba(91, 143, 249, {0.35 + 0.65 * (v / max_imp):.2f})"
        for v in fi["importance_pct"]
    ]

    fig = go.Figure(go.Bar(
        x=fi["importance_pct"],
        y=fi["label"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in fi["importance_pct"]],
        textposition="outside",
        textfont=dict(color=TEXT_COLOR, size=11),
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Top Influencing Properties (RF Feature Importance)", font=dict(size=15, color=TEXT_COLOR)),
        xaxis=dict(title="Importance (%)", **AXIS_STYLE),
        yaxis=dict(title="", **AXIS_STYLE),
        height=380,
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Property distribution violin chart
# ---------------------------------------------------------------------------

def property_violin(df: pd.DataFrame, prop: str, prop_label: str) -> go.Figure:
    """
    Violin + box plot showing the distribution of a property across families.
    """
    fig = go.Figure()
    for fam, color in FAMILY_COLORS.items():
        sub = df[df["family"] == fam][prop].dropna()
        if sub.empty:
            continue
        fig.add_trace(go.Violin(
            y=sub,
            name=fam,
            line_color=color,
            fillcolor=color + "33",
            box_visible=True,
            meanline_visible=True,
            points="outliers",
            pointpos=-0.3,
            hovertemplate=f"<b>{fam}</b><br>{prop_label}: %{{y:.2f}}<extra></extra>",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Distribution of {prop_label} by Family", font=dict(size=15, color=TEXT_COLOR)),
        yaxis=dict(title=prop_label, **AXIS_STYLE),
        xaxis=dict(**AXIS_STYLE),
        violinmode="group",
        height=420,
    )
    return fig


# ---------------------------------------------------------------------------
# 6. Scatter matrix (pair plot) for selected properties
# ---------------------------------------------------------------------------

def scatter_matrix(df: pd.DataFrame, props: list[str], prop_labels: dict[str, str]) -> go.Figure:
    """
    Plotly Express scatter matrix for exploring property correlations.
    Color-coded by material family.
    """
    available = [p for p in props if p in df.columns]
    if len(available) < 2:
        return go.Figure()

    labels = {p: prop_labels.get(p, p) for p in available}
    fig = px.scatter_matrix(
        df,
        dimensions=available,
        color="family",
        color_discrete_map=FAMILY_COLORS,
        labels=labels,
        hover_name="name",
        opacity=0.8,
    )
    fig.update_traces(
        diagonal_visible=False,
        marker=dict(size=5, line=dict(width=0.3, color="rgba(255,255,255,0.3)")),
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Property Correlation Matrix", font=dict(size=15, color=TEXT_COLOR)),
        height=600,
    )
    return fig


# ---------------------------------------------------------------------------
# 7. Cost vs Performance bubble chart
# ---------------------------------------------------------------------------

def cost_performance_chart(scored_df: pd.DataFrame) -> go.Figure:
    """
    Cost (x) vs composite score (y) scatter — bubble size = density.
    Useful for economic trade-off analysis.
    """
    if scored_df.empty or "score_100" not in scored_df.columns:
        return go.Figure()

    df = scored_df.dropna(subset=["cost_USD_kg", "score_100"]).copy()
    bubble = 6 + 18 * (df["rho_kg_m3"] / df["rho_kg_m3"].max())

    fig = go.Figure()
    for fam, color in FAMILY_COLORS.items():
        mask = df["family"] == fam
        if not mask.any():
            continue
        sub = df[mask]
        fig.add_trace(go.Scatter(
            x=sub["cost_USD_kg"],
            y=sub["score_100"],
            mode="markers",
            name=fam,
            marker=dict(
                size=bubble[mask],
                color=color,
                opacity=0.80,
                line=dict(color="rgba(255,255,255,0.2)", width=0.5),
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Cost: $%{x:.2f}/kg<br>"
                "Score: %{y:.1f}<br>"
                "Density: %{customdata[1]:.0f} kg/m³<br>"
                "<extra>%{name}</extra>"
            ),
            customdata=np.stack([sub["name"].values, sub["rho_kg_m3"].values], axis=1),
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Cost vs Performance (bubble size = density)", font=dict(size=15, color=TEXT_COLOR)),
        xaxis=dict(title="Cost (USD/kg)", type="log", **AXIS_STYLE),
        yaxis=dict(title="Composite Score (0–100)", **AXIS_STYLE),
        height=480,
    )
    return fig
