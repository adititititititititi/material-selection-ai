"""
core/engine.py
==============
Material Selection Engine — data processing, constraint filtering,
multi-criteria scoring, and ML-based recommendation.

All functions are pure (no Streamlit imports) so they can be
unit-tested independently of the UI layer.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Property groups: maps UI group name → list of CSV column names
# ---------------------------------------------------------------------------
PROPERTY_GROUPS: dict[str, list[str]] = {
    "Mechanical": [
        "E_GPa",
        "sigma_y_MPa",
        "sigma_uts_MPa",
        "sigma_fatigue_MPa",
        "fracture_toughness_MPa_m05",
        "hardness_HV",
    ],
    "Physical": [
        "rho_kg_m3",
        "CTE_1e-6_K",
        "k_thermal_W_mK",
        "Cp_J_kgK",
        "T_max_C",
    ],
    "Economic": [
        "cost_USD_kg",
        "availability_score",
        "recyclability_score",
    ],
    "Process": [
        "corrosion_resistance",
        "machinability",
        "elongation_pct",
    ],
}

# Human-readable column labels for display
COLUMN_LABELS: dict[str, str] = {
    "E_GPa": "Young's Modulus (GPa)",
    "G_GPa": "Shear Modulus (GPa)",
    "sigma_y_MPa": "Yield Strength (MPa)",
    "sigma_uts_MPa": "Ultimate Tensile Strength (MPa)",
    "sigma_fatigue_MPa": "Fatigue Strength (MPa)",
    "fracture_toughness_MPa_m05": "Fracture Toughness (MPa√m)",
    "hardness_HV": "Hardness (HV)",
    "rho_kg_m3": "Density (kg/m³)",
    "CTE_1e-6_K": "Thermal Expansion (×10⁻⁶/K)",
    "k_thermal_W_mK": "Thermal Conductivity (W/mK)",
    "Cp_J_kgK": "Specific Heat (J/kgK)",
    "T_max_C": "Max Service Temp (°C)",
    "cost_USD_kg": "Cost (USD/kg)",
    "availability_score": "Availability (1–5)",
    "recyclability_score": "Recyclability (1–5)",
    "corrosion_resistance": "Corrosion Resistance (1–5)",
    "machinability": "Machinability (1–5)",
    "elongation_pct": "Elongation (%)",
    "poisson_ratio": "Poisson's Ratio",
}

# Direction of each property: +1 = higher is better, -1 = lower is better
PROPERTY_DIRECTION: dict[str, int] = {
    "E_GPa": 1,
    "sigma_y_MPa": 1,
    "sigma_uts_MPa": 1,
    "sigma_fatigue_MPa": 1,
    "fracture_toughness_MPa_m05": 1,
    "hardness_HV": 1,
    "rho_kg_m3": -1,          # lower density = better (usually)
    "CTE_1e-6_K": -1,         # lower thermal expansion = better (usually)
    "k_thermal_W_mK": 1,
    "Cp_J_kgK": 1,
    "T_max_C": 1,
    "cost_USD_kg": -1,         # lower cost = better
    "availability_score": 1,
    "recyclability_score": 1,
    "corrosion_resistance": 1,
    "machinability": 1,
    "elongation_pct": 1,
}

# Flat list of all scoreable properties (all groups combined)
ALL_SCORE_PROPS: list[str] = [p for props in PROPERTY_GROUPS.values() for p in props]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_database(path: str) -> pd.DataFrame:
    """
    Load the materials CSV, coerce numeric columns, and handle missing values.
    Returns a cleaned DataFrame indexed by material_id.
    """
    df = pd.read_csv(path)

    # Coerce all numeric columns (non-destructive for string columns)
    numeric_cols = [c for c in df.columns if c not in ("material_id", "name", "family", "subclass", "application_tags")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill numeric NaNs with column median (avoids breaking filters/scoring)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Constraint filtering
# ---------------------------------------------------------------------------

def apply_constraints(
    df: pd.DataFrame,
    constraints: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hard-gate filter: each constraint must be satisfied.
    A material failing any single constraint is rejected.

    Parameters
    ----------
    df          : full materials DataFrame
    constraints : list of dicts with keys:
                    field    – column name
                    operator – one of ">=", "<=", ">", "<", "=="
                    value    – numeric threshold

    Returns
    -------
    (feasible_df, rejected_df)
    """
    if not constraints:
        return df.copy(), pd.DataFrame(columns=df.columns)

    mask = pd.Series(True, index=df.index)
    op_map = {
        ">=": lambda s, v: s >= v,
        "<=": lambda s, v: s <= v,
        ">":  lambda s, v: s >  v,
        "<":  lambda s, v: s <  v,
        "==": lambda s, v: s == v,
    }

    for c in constraints:
        field, op, value = c["field"], c["operator"], c["value"]
        if field not in df.columns:
            continue
        fn = op_map.get(op)
        if fn is None:
            continue
        mask &= fn(df[field], value)

    return df[mask].copy().reset_index(drop=True), df[~mask].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Multi-criteria weighted scoring (MCDM — normalized weighted sum)
# ---------------------------------------------------------------------------

def compute_scores(
    df: pd.DataFrame,
    weights: dict[str, float],
) -> pd.DataFrame:
    """
    Compute a composite performance score for each material.

    Algorithm
    ---------
    1. For each scored property, normalize to [0, 1] using Min-Max scaling.
    2. If the property direction is -1 (lower = better), invert: 1 - normalized.
    3. Multiply by weight; sum across all properties.
    4. Normalize the final score to [0, 100] for readability.

    Parameters
    ----------
    df      : feasible materials DataFrame
    weights : {column_name: weight_float} — only properties with weight > 0 are scored.

    Returns
    -------
    df with added columns: score_raw, score_100
    """
    if df.empty:
        df["score_raw"] = []
        df["score_100"] = []
        return df

    result = df.copy()

    # Keep only properties that are present in df and have non-zero weight
    active = {col: w for col, w in weights.items() if col in df.columns and w > 0}
    if not active:
        result["score_raw"] = 0.0
        result["score_100"] = 0.0
        return result

    total_weight = sum(active.values())
    score = np.zeros(len(result))

    scaler = MinMaxScaler()

    for col, w in active.items():
        col_vals = result[col].values.reshape(-1, 1).astype(float)

        # If all values are identical, normalized = 0.5 (no discrimination)
        col_range = col_vals.max() - col_vals.min()
        if col_range < 1e-12:
            normalized = np.full(len(col_vals), 0.5)
        else:
            normalized = scaler.fit_transform(col_vals).ravel()

        # Invert if lower is better
        if PROPERTY_DIRECTION.get(col, 1) == -1:
            normalized = 1.0 - normalized

        score += normalized * (w / total_weight)

    result["score_raw"] = score
    # Map to 0–100 range
    s_min, s_max = score.min(), score.max()
    if s_max - s_min < 1e-12:
        result["score_100"] = 50.0
    else:
        result["score_100"] = ((score - s_min) / (s_max - s_min)) * 100

    return result.sort_values("score_100", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ashby performance indices
# ---------------------------------------------------------------------------

def compute_ashby_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute standard Ashby performance indices and append as new columns.
    Safely handles division by zero with a small epsilon guard.
    """
    eps = 1e-10
    out = df.copy()

    # M1: Stiffness-limited beam — minimize mass → E^(1/2) / ρ
    out["ashby_stiffness_beam"] = (out["E_GPa"] ** 0.5) / (out["rho_kg_m3"] + eps)

    # M2: Strength-limited beam — minimize mass → σ_y^(2/3) / ρ
    out["ashby_strength_beam"] = (out["sigma_y_MPa"] ** (2 / 3)) / (out["rho_kg_m3"] + eps)

    # M3: Specific stiffness (E / ρ)
    out["specific_stiffness"] = out["E_GPa"] / (out["rho_kg_m3"] + eps)

    # M4: Specific strength (σ_y / ρ)
    out["specific_strength"] = out["sigma_y_MPa"] / (out["rho_kg_m3"] + eps)

    return out


# ---------------------------------------------------------------------------
# ML recommendation (Random Forest)
# ---------------------------------------------------------------------------

class MaterialRecommender:
    """
    Random Forest classifier that predicts the best application category
    for a material, then uses feature importance to explain which properties
    drive the recommendation.

    The model is trained on-the-fly whenever the user clicks "Train & Recommend"
    to avoid stale predictions when the dataset changes.
    """

    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = MinMaxScaler()
        self.feature_cols: list[str] = []
        self.is_fitted: bool = False
        self.classes_: list[str] = []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        """Select, scale, and return the feature matrix."""
        X = df[self.feature_cols].values.astype(float)
        return self.scaler.transform(X)

    @staticmethod
    def _extract_family(df: pd.DataFrame) -> pd.Series:
        """Use 'family' column as the classification label."""
        return df["family"].fillna("Unknown")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "MaterialRecommender":
        """
        Train the Random Forest on the full dataset.
        Features: all numeric properties in ALL_SCORE_PROPS that exist in df.
        Label: material family (Metal, Polymer, Ceramic, Composite, Natural).
        """
        self.feature_cols = [c for c in ALL_SCORE_PROPS if c in df.columns]
        X_raw = df[self.feature_cols].values.astype(float)
        y = self._extract_family(df).values

        # Scale features to [0, 1] for the Random Forest
        self.scaler.fit(X_raw)
        X = self.scaler.transform(X_raw)

        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame of class probabilities for each material.
        Rows = materials, columns = family classes.
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predicting.")
        X = self._build_features(df)
        proba = self.model.predict_proba(X)
        return pd.DataFrame(proba, columns=self.classes_, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Return predicted family label for each material."""
        proba_df = self.predict_proba_df(df)
        return proba_df.idxmax(axis=1)

    # ------------------------------------------------------------------
    # Explainability
    # ------------------------------------------------------------------

    def feature_importances(self) -> pd.Series:
        """
        Return impurity-based feature importances (fast, always available
        after fit without additional computation).
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        return (
            pd.Series(self.model.feature_importances_, index=self.feature_cols)
            .sort_values(ascending=False)
        )

    def top_features(self, n: int = 8) -> pd.DataFrame:
        """Return top-n features with human-readable labels and importance scores."""
        fi = self.feature_importances().head(n).reset_index()
        fi.columns = ["property", "importance"]
        fi["label"] = fi["property"].map(COLUMN_LABELS).fillna(fi["property"])
        fi["importance_pct"] = (fi["importance"] / fi["importance"].sum() * 100).round(1)
        return fi


# ---------------------------------------------------------------------------
# Pareto frontier (bi-objective)
# ---------------------------------------------------------------------------

def pareto_front(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    dir_x: str = "maximize",
    dir_y: str = "maximize",
) -> pd.DataFrame:
    """
    Identify Pareto-optimal materials for two objectives.

    A material A dominates B if:
      - A is at least as good on both objectives, and
      - strictly better on at least one.

    Parameters
    ----------
    dir_x / dir_y : "maximize" or "minimize"

    Returns
    -------
    Subset of df containing only Pareto-optimal rows.
    """
    sub = df[[col_x, col_y, "name", "material_id", "family"]].dropna().copy()

    vx = sub[col_x].values.copy()
    vy = sub[col_y].values.copy()

    # Flip sign for minimization objectives so "higher is always better"
    if dir_x == "minimize":
        vx = -vx
    if dir_y == "minimize":
        vy = -vy

    n = len(sub)
    on_front = np.ones(n, dtype=bool)

    for i in range(n):
        if not on_front[i]:
            continue
        # Check whether any other point dominates point i
        dominated = (
            (vx >= vx[i]) & (vy >= vy[i]) & ((vx > vx[i]) | (vy > vy[i]))
        )
        dominated[i] = False  # exclude self
        if dominated.any():
            on_front[i] = False

    return sub[on_front].copy()


# ---------------------------------------------------------------------------
# Radar / spider chart data builder
# ---------------------------------------------------------------------------

def build_radar_data(
    df: pd.DataFrame,
    material_ids: list[str],
    properties: list[str],
) -> dict[str, dict[str, float]]:
    """
    For each selected material, return normalized (0–1) values for the
    chosen properties, suitable for a radar/spider chart.

    Normalization is relative to the full database range so all materials
    are judged on the same scale.
    """
    if df.empty or not material_ids or not properties:
        return {}

    props = [p for p in properties if p in df.columns]
    scaler = MinMaxScaler()
    normed = scaler.fit_transform(df[props].values.astype(float))
    normed_df = pd.DataFrame(normed, columns=props, index=df.index)

    # Map material_id → row index for fast lookup
    id_to_idx = df.reset_index().set_index("material_id")["index"] if "index" in df.reset_index().columns else None
    id_map = {row["material_id"]: idx for idx, row in df.iterrows()}

    result: dict[str, dict[str, float]] = {}
    for mid in material_ids:
        if mid not in id_map:
            continue
        idx = id_map[mid]
        name = df.loc[idx, "name"]
        result[name] = {
            COLUMN_LABELS.get(p, p): float(normed_df.loc[idx, p])
            for p in props
        }

    return result
