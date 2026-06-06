"""
NIFTY Implied Volatility Surface Reconstruction
================================================
Pipeline:
  1. Load dataset.csv
  2. Reconstruct missing IVs via log-moneyness + PCHIP interpolation
  3. Apply variance-weighted post-reconstruction denoising (spike removal only)
  4. Apply PCA-based global smile regularization (soft low-rank projection)
  5. Save filled_dataset.csv
  6. Generate submission.csv

Philosophy:
  - Cross-sectional smile geometry is the dominant signal
  - Denoising is purely cosmetic: remove tiny isolated reconstruction artifacts
  - Observed values are NEVER modified
  - Smoothing is intentionally weak and local
  - Correction strength is now modulated by local temporal variance:
      * stable neighbourhood  → small sigma → apply stronger correction
      * volatile neighbourhood → large sigma → apply weaker correction
  - PCA acts as a soft global regularization layer ONLY:
      * projects reconstructed smiles onto a realistic low-dimensional manifold
      * never touches originally observed market IV values
      * blended with the Phase-1 result via PCA_BLEND_ALPHA to stay gentle
"""

import re
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

DATASET_PATH      = "dataset.csv"
FILLED_PATH       = "filled_dataset.csv"
SUBMISSION_PATH   = "submission.csv"
SEPARATOR         = "||"

# Denoising knobs (unchanged from original)
TEMPORAL_WINDOW   = 3      # rolling window for light temporal smoothing
SPIKE_THRESHOLD   = 0.15   # if a reconstructed point deviates > this fraction from
                           # its local neighbourhood median, it is treated as a spike
MAX_CORRECTION    = 0.05   # cap: max absolute IV change from smoothing (safety valve)
MIN_IV            = 0.001  # floor: reconstructed IV won't go below this

# Variance-weighting sensitivity constant (unchanged)
VARIANCE_WEIGHT_C = 10     # tune this; sensible range: 5–20

# ── PCA global regularization knobs ──────────────────────────────────────────
#
# PCA_N_COMPONENTS
#   Number of principal components to retain.
#   Suggested range: 3–6.
#   More components → closer to original reconstruction (less regularization).
#   Fewer components → stronger smoothing toward the global manifold.
#
# PCA_BLEND_ALPHA
#   How much of the PCA-regularized surface to blend into the Phase-1 result.
#   Range: [0.0, 1.0]
#     0.0 → no PCA effect at all (pure Phase-1 output)
#     1.0 → full replacement with PCA-projected surface
#   Recommended: 0.2–0.4 (gentle regularization; local reconstruction dominates)
#
# PCA_STANDARDIZE
#   Whether to z-score columns before PCA (True recommended: different strikes
#   can have very different IV levels, and standardization prevents high-IV
#   columns from dominating the principal components).
#
PCA_N_COMPONENTS  = 5      # tune: 3 / 4 / 5 / 6
PCA_BLEND_ALPHA   = 0.3    # tune: 0.0 (off) → 1.0 (full); recommended 0.2–0.4
PCA_STANDARDIZE   = True   # standardize columns before PCA (recommended)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Load dataset preserving original column order."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows × {len(df.columns)} columns from {path}")
    return df


def parse_option_columns(df: pd.DataFrame):
    """
    Return a dict:  col_name -> {"strike": float, "type": "CE"|"PE"}
    Strips underlying_price and datetime from the set.
    """
    meta = {}
    pattern = re.compile(r"(\d{4,6})(CE|PE)$")
    for col in df.columns:
        m = pattern.search(col)
        if m:
            meta[col] = {"strike": float(m.group(1)), "type": m.group(2)}
    return meta


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — PCHIP RECONSTRUCTION (cross-sectional, per timestamp)
# ──────────────────────────────────────────────────────────────────────────────

def reconstruct_row(
    row: pd.Series,
    spot: float,
    ce_cols: list,
    pe_cols: list,
    strikes: dict,
) -> pd.Series:
    """
    Reconstruct missing IVs for a single timestamp.
    Uses log-moneyness (log(K/S)) as the x-axis for PCHIP.
    CE and PE smiles are reconstructed independently.
    """
    row = row.copy()

    for cols in [ce_cols, pe_cols]:
        if len(cols) < 2:
            continue

        # Build arrays of (log_moneyness, iv) for observed values
        x_obs, y_obs = [], []
        for col in cols:
            iv = row[col]
            K  = strikes[col]
            lm = np.log(K / spot)
            if pd.notna(iv) and iv > 0:
                x_obs.append(lm)
                y_obs.append(iv)

        if len(x_obs) < 2:
            # Not enough points — skip this leg
            continue

        # Sort by log-moneyness
        order   = np.argsort(x_obs)
        x_obs   = np.array(x_obs)[order]
        y_obs   = np.array(y_obs)[order]

        # Fit PCHIP on observed points
        pchip = PchipInterpolator(x_obs, y_obs, extrapolate=True)

        # Fill missing values
        for col in cols:
            if pd.isna(row[col]):
                K      = strikes[col]
                lm     = np.log(K / spot)
                iv_hat = float(pchip(lm))
                row[col] = max(iv_hat, MIN_IV)   # enforce floor

    return row


def reconstruct_all(df: pd.DataFrame, option_meta: dict) -> pd.DataFrame:
    """Apply PCHIP reconstruction to every row in the dataframe."""
    filled = df.copy()

    ce_cols = sorted(
        [c for c, m in option_meta.items() if m["type"] == "CE"],
        key=lambda c: option_meta[c]["strike"],
    )
    pe_cols = sorted(
        [c for c, m in option_meta.items() if m["type"] == "PE"],
        key=lambda c: option_meta[c]["strike"],
    )
    strikes = {c: option_meta[c]["strike"] for c in option_meta}

    for i, row in filled.iterrows():
        spot = row["underlying_price"]
        if pd.isna(spot) or spot <= 0:
            continue
        filled.loc[i] = reconstruct_row(row, spot, ce_cols, pe_cols, strikes)

    n_missing_before = df[list(option_meta.keys())].isna().sum().sum()
    n_missing_after  = filled[list(option_meta.keys())].isna().sum().sum()
    print(f"Reconstruction: {n_missing_before} missing → {n_missing_after} remaining")
    return filled


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — VARIANCE-WEIGHTED POST-RECONSTRUCTION DENOISING
# ──────────────────────────────────────────────────────────────────────────────

def build_was_missing_mask(original: pd.DataFrame, option_cols: list) -> pd.DataFrame:
    """Boolean mask: True where the original data had NaN (= reconstructed point)."""
    return original[option_cols].isna()


def detect_spikes(
    filled: pd.DataFrame,
    was_missing: pd.DataFrame,
    option_cols: list,
    window: int = TEMPORAL_WINDOW,
    threshold: float = SPIKE_THRESHOLD,
) -> pd.DataFrame:
    """
    For each reconstructed point, compute its deviation from a rolling median
    of its column neighbours. Flag as spike if relative deviation > threshold.

    Returns a boolean DataFrame (same shape as was_missing) where True means
    the point was identified as a spike.

    NOTE: This function is identical to the original — spike detection logic
    is unchanged. Only the correction magnitude in apply_light_denoising is
    being refined.
    """
    spike_mask = pd.DataFrame(False, index=filled.index, columns=option_cols)

    for col in option_cols:
        series = filled[col].copy()

        # Rolling median over TEMPORAL_WINDOW rows (temporal neighbourhood)
        local_med = series.rolling(window=window, center=True, min_periods=1).median()

        # Relative deviation  |iv - median| / median
        rel_dev = (series - local_med).abs() / local_med.clip(lower=1e-6)

        # A spike is: reconstructed AND relatively far from local median
        is_spike = was_missing[col] & (rel_dev > threshold)
        spike_mask[col] = is_spike

    n_spikes = spike_mask.values.sum()
    print(f"Spike detection: {n_spikes} suspicious reconstructed points flagged")
    return spike_mask


def compute_variance_weights(
    series: pd.Series,
    window: int,
    c: float,
) -> pd.Series:
    """
    Compute a per-row confidence weight that reduces correction strength
    when the local temporal neighbourhood is volatile.

    Formula:
        sigma_local = rolling std(window, center=True)
        w = 1 / (1 + c * sigma_local)

    Properties:
        - sigma ≈ 0  (stable)   → w ≈ 1.0  (apply full correction)
        - sigma > 0  (volatile) → w < 1.0  (attenuate correction)
        - w is always in (0, 1] regardless of sigma magnitude
        - c tunes how quickly w decays as sigma grows

    Parameters
    ----------
    series : pd.Series
        The IV time series for one strike/option column.
    window : int
        Rolling window size (same as used for median computation).
    c : float
        Sensitivity constant (VARIANCE_WEIGHT_C). Larger → more attenuation
        in volatile neighbourhoods. Recommended range: 5–20.

    Returns
    -------
    pd.Series
        Per-row weights in (0, 1], same index as series.
    """
    sigma_local = series.rolling(window=window, center=True, min_periods=1).std(ddof=1)
    sigma_local = sigma_local.fillna(0.0)
    weights = 1.0 / (1.0 + c * sigma_local)
    return weights


def apply_light_denoising(
    filled: pd.DataFrame,
    original: pd.DataFrame,
    option_cols: list,
    window: int      = TEMPORAL_WINDOW,
    threshold: float = SPIKE_THRESHOLD,
    max_corr: float  = MAX_CORRECTION,
    variance_c: float = VARIANCE_WEIGHT_C,
) -> tuple:
    """
    Variance-weighted denoising strategy (refinement of the original):

    Original logic
    ──────────────
      1. Build mask of reconstructed values.
      2. Detect spikes via local median deviation.
      3. Replace spike with: orig_val + clipped(target_val - orig_val)
      4. NEVER touch originally observed values.

    New addition (Step 3 only)
    ──────────────────────────
      Before applying the correction, multiply the raw delta by a
      confidence weight derived from local temporal variance:

          w           = 1 / (1 + variance_c * sigma_local)
          delta_adj   = w * (target_val - orig_val)
          new_val     = orig_val + clip(delta_adj, -max_corr, +max_corr)

      This makes denoising context-aware:
        * Stable neighbourhood  → sigma ≈ 0 → w ≈ 1 → strong correction
        * Volatile neighbourhood → sigma > 0 → w < 1 → weaker correction

    All other safety rails are fully preserved:
        - MAX_CORRECTION cap (applied AFTER variance weighting)
        - MIN_IV floor
        - Spike threshold logic (detect_spikes is unchanged)
        - Rolling median target (unchanged)
        - Observed values are never modified (verified at the end)
    """
    smoothed    = filled.copy()
    was_missing = build_was_missing_mask(original, option_cols)
    spike_mask  = detect_spikes(filled, was_missing, option_cols, window, threshold)

    deltas    = []
    weights_log = []

    for col in option_cols:
        series    = filled[col].copy()
        local_med = series.rolling(window=window, center=True, min_periods=1).median()
        col_weights = compute_variance_weights(series, window, variance_c)

        spikes = spike_mask[col]
        for idx in filled.index[spikes]:
            orig_val   = filled.loc[idx, col]
            target_val = local_med.loc[idx]

            raw_delta  = target_val - orig_val
            w           = float(col_weights.loc[idx])
            adj_delta   = w * raw_delta

            if abs(adj_delta) > max_corr:
                adj_delta = np.sign(adj_delta) * max_corr

            new_val = max(orig_val + adj_delta, MIN_IV)
            smoothed.loc[idx, col] = new_val

            deltas.append(abs(adj_delta))
            weights_log.append(w)

    # Safety check: observed values must be COMPLETELY unchanged
    observed_mask = ~was_missing
    for col in option_cols:
        obs_orig     = original.loc[observed_mask[col], col]
        obs_smoothed = smoothed.loc[observed_mask[col], col]
        if not np.allclose(obs_orig.dropna(), obs_smoothed[obs_orig.notna()], atol=1e-10):
            raise RuntimeError(f"Observed values altered in column {col}! Aborting.")

    diag = {
        "n_smoothed"      : len(deltas),
        "mean_correction" : float(np.mean(deltas))         if deltas else 0.0,
        "max_correction"  : float(np.max(deltas))          if deltas else 0.0,
        "p95_correction"  : float(np.percentile(deltas, 95)) if deltas else 0.0,
        "mean_weight"     : float(np.mean(weights_log))    if weights_log else 1.0,
        "min_weight"      : float(np.min(weights_log))     if weights_log else 1.0,
        "variance_c_used" : variance_c,
    }

    print("\n── Denoising diagnostics ──────────────────────────────────────")
    print(f"  Reconstructed points smoothed  : {diag['n_smoothed']}")
    print(f"  Mean |adjusted correction|     : {diag['mean_correction']:.6f}")
    print(f"  Max  |adjusted correction|     : {diag['max_correction']:.6f}")
    print(f"  95th-pct |adjusted correction| : {diag['p95_correction']:.6f}")
    print(f"  Mean variance weight (w)       : {diag['mean_weight']:.4f}  "
          f"[1.0 = no attenuation]")
    print(f"  Min variance weight (w)        : {diag['min_weight']:.4f}  "
          f"[lower = more volatile neighbourhood]")
    print(f"  Variance sensitivity c         : {diag['variance_c_used']}")
    print("────────────────────────────────────────────────────────────────\n")

    return smoothed, diag


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — PCA GLOBAL SMILE REGULARIZATION
# ──────────────────────────────────────────────────────────────────────────────

def apply_pca_regularization(
    filled: pd.DataFrame,
    original: pd.DataFrame,
    option_cols: list,
    n_components: int   = PCA_N_COMPONENTS,
    blend_alpha: float  = PCA_BLEND_ALPHA,
    standardize: bool   = PCA_STANDARDIZE,
) -> pd.DataFrame:
    """
    Soft PCA-based global smile regularization.

    Intuition
    ---------
    Real volatility smiles are not arbitrary: they lie near a low-dimensional
    manifold spanned by a handful of common deformation modes (level, skew,
    curvature, regime shifts).  After local PCHIP + denoising, some
    reconstructed values may still violate this global structure.

    This stage:
      1. Builds the (T × N) IV surface matrix from the Phase-1 result.
      2. Optionally standardizes columns (so high-IV strikes don't dominate PCA).
      3. Fits PCA and retains only the top `n_components` principal components.
      4. Projects the surface onto that low-rank manifold (PCA smooth surface).
      5. Blends: regularized = (1 - alpha) * phase1 + alpha * pca_smooth
         where alpha = blend_alpha ∈ [0, 1].
      6. Writes the blended values back — but ONLY for originally missing cells.
         Observed market IV values are never modified.

    Parameters
    ----------
    filled       : DataFrame after Phase-1 (PCHIP + denoising)
    original     : Original DataFrame with NaNs (used for observed-value guard)
    option_cols  : List of option IV column names
    n_components : Number of PCA components to retain (3–6 recommended)
    blend_alpha  : Blend weight for PCA surface (0 = off, 1 = full PCA)
    standardize  : Whether to z-score columns before PCA

    Returns
    -------
    DataFrame with PCA regularization applied to reconstructed cells only.
    """
    if blend_alpha <= 0.0:
        print("  PCA regularization skipped (blend_alpha = 0).")
        return filled.copy()

    result = filled.copy()

    # ── Build surface matrix (rows = timestamps, cols = option IVs) ──────────
    surface = filled[option_cols].values.astype(float)   # shape (T, N)
    T, N    = surface.shape

    # Guard: need more rows than components
    effective_k = min(n_components, T, N)
    if effective_k < 1:
        print("  PCA regularization skipped (insufficient data).")
        return result

    # ── Optional column standardization ──────────────────────────────────────
    # Standardize so that PCA captures cross-strike co-movement structure
    # rather than scale differences.
    if standardize:
        scaler  = StandardScaler()
        surface_scaled = scaler.fit_transform(surface)
    else:
        scaler         = None
        surface_scaled = surface.copy()

    # ── Fit PCA and project onto low-rank manifold ───────────────────────────
    pca = PCA(n_components=effective_k, random_state=42)
    scores           = pca.fit_transform(surface_scaled)          # (T, k)
    surface_pca_scaled = pca.inverse_transform(scores)            # (T, N), low-rank

    # Undo standardization
    if standardize:
        surface_pca = scaler.inverse_transform(surface_pca_scaled)
    else:
        surface_pca = surface_pca_scaled

    # Enforce IV floor
    surface_pca = np.maximum(surface_pca, MIN_IV)

    # ── Blend: regularized = (1-alpha)*phase1 + alpha*pca_smooth ─────────────
    surface_blended = (1.0 - blend_alpha) * surface + blend_alpha * surface_pca

    # Enforce floor again after blending
    surface_blended = np.maximum(surface_blended, MIN_IV)

    # ── Write back ONLY to originally missing cells ───────────────────────────
    was_missing = original[option_cols].isna().values   # (T, N) bool

    for j, col in enumerate(option_cols):
        for i in filled.index:
            row_pos = filled.index.get_loc(i)
            if was_missing[row_pos, j]:
                result.at[i, col] = surface_blended[row_pos, j]

    # ── Safety check: observed values must be COMPLETELY unchanged ────────────
    was_missing_df = original[option_cols].isna()
    observed_mask  = ~was_missing_df
    for col in option_cols:
        obs_orig   = original.loc[observed_mask[col], col]
        obs_result = result.loc[observed_mask[col], col]
        if not np.allclose(obs_orig.dropna(), obs_result[obs_orig.notna()], atol=1e-10):
            raise RuntimeError(
                f"PCA stage altered observed values in column {col}! Aborting."
            )

    # ── Diagnostics ──────────────────────────────────────────────────────────
    # Mean absolute shift introduced by PCA regularization (on reconstructed cells only)
    shifts = []
    for j, col in enumerate(option_cols):
        for i in filled.index:
            row_pos = filled.index.get_loc(i)
            if was_missing[row_pos, j]:
                delta = abs(result.at[i, col] - filled.at[i, col])
                shifts.append(delta)

    explained = pca.explained_variance_ratio_
    print(f"  PCA components retained        : {effective_k}")
    print(f"  Variance explained (cumulative): "
          f"{100 * explained.sum():.1f}%  "
          f"({', '.join(f'{100*v:.1f}%' for v in explained)})")
    print(f"  Blend alpha                    : {blend_alpha}")
    print(f"  Reconstructed cells adjusted   : {len(shifts)}")
    if shifts:
        print(f"  Mean |PCA shift|               : {np.mean(shifts):.6f}")
        print(f"  Max  |PCA shift|               : {np.max(shifts):.6f}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — GENERATE submission.csv
# ──────────────────────────────────────────────────────────────────────────────

def generate_solution(
    original: pd.DataFrame,
    filled: pd.DataFrame,
    output_path: str = SUBMISSION_PATH,
):
    """
    Replicates the submission-converter logic:
    Only the originally missing entries are emitted, as (id, value) pairs.
    id = f"{datetime}{SEPARATOR}{column}"
    """
    feature_cols = [c for c in original.columns if c != "datetime"]

    rows = []
    for col in feature_cols:
        was_missing = original[col].isna()
        for idx in original.index[was_missing]:
            dt  = original.loc[idx, "datetime"]
            uid = f"{dt}{SEPARATOR}{col}"
            val = filled.loc[idx, col]
            rows.append({"id": uid, "value": val})

    solution = pd.DataFrame(rows, columns=["id", "value"])
    solution = solution.sort_values("id").reset_index(drop=True)
    solution.to_csv(output_path, index=False)
    print(f"✅ Submission saved → {output_path}  ({len(solution)} rows)")
    return solution


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("NIFTY IV Surface Reconstruction + Variance-Weighted Denoising")
    print("                 + PCA Global Regularization")
    print("=" * 65)

    # ── 1. Load ──────────────────────────────────────────────────
    original    = load_data(DATASET_PATH)
    option_meta = parse_option_columns(original)
    option_cols = list(option_meta.keys())
    print(f"Option columns detected: {len(option_cols)}  "
          f"({sum(1 for m in option_meta.values() if m['type']=='CE')} CE, "
          f"{sum(1 for m in option_meta.values() if m['type']=='PE')} PE)")

    # ── 2. PCHIP reconstruction ───────────────────────────────────
    print("\n── STEP 2: PCHIP Reconstruction ─────────────────────────────")
    filled_pre = reconstruct_all(original, option_meta)

    # ── 3. Variance-weighted denoising ───────────────────────────
    print("\n── STEP 3: Variance-Weighted Post-Reconstruction Denoising ──")
    filled_post, diag = apply_light_denoising(
        filled_pre, original, option_cols,
        window=TEMPORAL_WINDOW,
        threshold=SPIKE_THRESHOLD,
        max_corr=MAX_CORRECTION,
        variance_c=VARIANCE_WEIGHT_C,
    )

    # ── 4. PCA global smile regularization ───────────────────────
    print("\n── STEP 4: PCA Global Smile Regularization ──────────────────")
    filled_final = apply_pca_regularization(
        filled_post, original, option_cols,
        n_components=PCA_N_COMPONENTS,
        blend_alpha=PCA_BLEND_ALPHA,
        standardize=PCA_STANDARDIZE,
    )
    print("────────────────────────────────────────────────────────────────\n")

    # ── 5. Save filled dataset ────────────────────────────────────
    filled_final.to_csv(FILLED_PATH, index=False)
    print(f"✅ Filled dataset saved → {FILLED_PATH}")

    # ── 6. Generate submission ────────────────────────────────────
    print("\n── STEP 6: Generating Submission ────────────────────────────")
    generate_solution(original, filled_final, SUBMISSION_PATH)

    print("\n" + "=" * 65)
    print("Pipeline complete.")
    print(f"  filled_dataset.csv  → {FILLED_PATH}")
    print(f"  submission.csv      → {SUBMISSION_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()