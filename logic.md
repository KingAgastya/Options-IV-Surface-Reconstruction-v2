# Implied Volatility Surface Reconstruction Methodology

## Overview

This project reconstructs missing implied volatility (IV) values in an options dataset using a three-stage pipeline:

1. Log-moneyness based smile reconstruction using PCHIP interpolation
2. Variance-weighted temporal denoising
3. PCA-based smile regularization

The pipeline operates exclusively on missing values and preserves all observed market IV values.

---

# Stage 1: Smile Reconstruction

For each timestamp:

1. Option strikes are converted into log-moneyness coordinates.

```text
x = log(K / S)
```

where:

* K = strike price
* S = underlying price

2. Call and put option columns are processed independently.

3. Observed points are represented as:

```text
(log_moneyness, implied_volatility)
```

4. A PCHIP interpolator is fitted to the observed smile.

5. Missing IV values are reconstructed by evaluating the interpolator at the required log-moneyness locations.

Output:

```text
Partially observed smile
        ↓
PCHIP interpolation
        ↓
Complete smile
```

---

# Stage 2: Variance-Weighted Temporal Denoising

This stage operates only on reconstructed values.

## Spike Detection

For each option column:

1. A rolling median is computed.

2. Relative deviation is calculated:

```text
Relative Deviation
=
|IV - Median| / Median
```

3. Reconstructed points exceeding the configured threshold are marked as spikes.

---

## Variance Weight Computation

For each option column:

1. A rolling standard deviation is computed.

```text
sigma_local
```

2. A variance weight is calculated:

```text
w = 1 / (1 + c * sigma_local)
```

where:

* c = variance sensitivity parameter

---

## Correction

For each detected spike:

```text
raw_correction
=
target_value - current_value
```

```text
adjusted_correction
=
w * raw_correction
```

The adjusted correction is clipped using the configured maximum correction limit before being applied.

Output:

```text
Reconstructed smile
        ↓
Spike correction
        ↓
Temporally denoised smile
```

---

# Stage 3: PCA Regularization

After denoising, all reconstructed smiles are assembled into a surface matrix.

```text
Rows    = timestamps
Columns = option IV columns
```

---

## Standardization

Each column is optionally standardized before PCA.

```text
z = (x - mean) / std
```

---

## PCA Projection

PCA is fitted on the reconstructed surface.

Each smile is represented as:

```text
Smile
≈
a1 * phi1
+
a2 * phi2
+
a3 * phi3
+ ...
```

where:

* phi_i = principal components
* a_i = component coefficients

The number of retained components is controlled by:

```text
PCA_N_COMPONENTS
```

---

## Surface Reconstruction

The PCA representation is converted back into the original feature space.

```text
PCA Scores
        ↓
Inverse Transform
        ↓
PCA-Reconstructed Surface
```

---

## Blending

The PCA surface is blended with the denoised surface.

```text
Final Surface
=
(1 - alpha) * Denoised_Surface
+
alpha * PCA_Surface
```

where:

```text
0 <= alpha <= 1
```

and alpha is controlled by:

```text
PCA_BLEND_ALPHA
```

---

# Preservation of Observed Values

The pipeline modifies only entries that were originally missing.

Observed market IV values remain unchanged throughout:

* smile reconstruction
* temporal denoising
* PCA regularization

Multiple safety checks verify this property before output generation.

---

# Complete Pipeline

```text
Original Dataset
        │
        ▼
Log-Moneyness Transformation
        │
        ▼
PCHIP Smile Reconstruction
        │
        ▼
Variance-Weighted Temporal Denoising
        │
        ▼
PCA Regularization
        │
        ▼
Final Reconstructed Surface
```

---

# Key Configuration Parameters

```
TEMPORAL_WINDOW
```

Rolling window used during temporal denoising.

```
SPIKE_THRESHOLD
```

Threshold used for spike detection.

```
MAX_CORRECTION
```

Maximum allowed denoising correction.

```
VARIANCE_WEIGHT_C
```

Controls variance-weight attenuation.

```
PCA_N_COMPONENTS
```

Number of retained PCA components.

```
PCA_BLEND_ALPHA
```

Blend weight between denoised and PCA-reconstructed surfaces.

```
MIN_IV
```

Minimum allowed implied volatility value.
