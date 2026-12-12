# Cartoon Cloud Density Generation

Also called: Procedural Cloud Shape

## Overview
Cartoon Cloud Density Generation is a procedural method for generating stylized, cartoon-style cloud densities by combining independent multi-octave noise sets with geometric envelopes and vertical profiles [S1, unofficial]. It solves the problem of creating volumetric clouds that exhibit a distinct "blocky" or stylized aesthetic consistent with voxel-based or low-poly game art, while maintaining continuous density fields to avoid rendering artifacts [S1, unofficial]. It differs from its sibling [Perlin-Worley Noise for Cloud Density](7139-perlin-worley-noise-for-cloud-density.md) by explicitly separating macro structure, body puffs, edge details, and flow into independent noise lattices, and by applying a final quantization step to create discrete cartoon shading levels [S1, unofficial].

## How it works
**Inputs:**
- `x, y, z`: Normalized 3D coordinates in the cloud volume domain [S1, unofficial].
- `type_id`: Integer identifier for cloud type (1–9), determining vertical profile and geometric base [S1, unofficial].
- `variation`: Seed or parameter controlling shape variation, such as center offset and lobe positions [S1, unofficial].
- `strength`: Scalar multiplier for final density, typically in $[0.0, 2.0]$ [S1, unofficial].
- `disturbance`: Scalar for flow noise intensity, typically in $[0.0, 2.0]$ [S1, unofficial].
- `detail`: Scalar for edge noise intensity, typically in $[0.0, 2.0]$ [S1, unofficial].
- `resolution`: Grid resolution, restricted to 64, 128, or 256 [S1, unofficial].

**Outputs:**
- `density`: 3D array of float values in $[0.0, 1.0]$ [S1, unofficial].

**Data Structures:**
- `_CartoonNoiseSet`: Contains four tuples of lattice points: `macro_lattices`, `body_lattices`, `edge_lattices`, `flow_lattices` [S1, unofficial].
- `VolumeResult`: Contains `density` (float array) and `disturbance` (float array) [S1, unofficial].

**Helper Functions:**
- `_fractal_value_noise(lattices, scale)`: Computes fractal Brownian motion (fBm) using value noise with specified lattice frequencies [G].
- `_smoothstep(edge0, edge1, x)`: Standard smoothstep interpolation [G].
- `_soft_union(F1, F2, ...)`: Soft union of density fields, defined by the method [S1, unofficial].
- `_lobe_cluster(x, y, z, variation)`: Computes lobe-based cluster density, defined by the method [S1, unofficial].
- `_wisp_cluster(x, y, z, variation)`: Computes wisp-based cluster density [G].
- `_broad_footprint(x, y, variation)`: Computes 2D footprint for cloud base [G].
- `_cumulus_base(...)`: Computes base shape for cumulus clouds [G].

**Steps:**
1. Generate noise sets with specific frequency bands: `macro_lattices` (1, 2, 3), `body_lattices` (2, 3, 5), `edge_lattices` (3, 5, 7), and `flow_lattices` (2, 3, 5, 8) [S1, unofficial].
2. Compute noise fields using detail multipliers: `macro = _fractal_value_noise(macro_lattices, detail * 0.10)`, `body = _fractal_value_noise(body_lattices, detail * 0.30)`, `edge = _fractal_value_noise(edge_lattices, detail * 0.55)`, and `flow = _fractal_value_noise(flow_lattices, disturbance * 0.25)` [S1, unofficial].
3. Compute base shapes via smoothstep thresholds: `broad = _smoothstep((macro - 0.27) / 0.52)`, `puffs = _smoothstep((0.56 * macro + 0.44 * body - 0.37) / 0.38)`, and `rim = _smoothstep((edge - 0.33) / 0.48)` [S1, unofficial].
4. Compute fluffy composite: `fluffy = np.clip(0.62 * puffs + 0.23 * broad + 0.15 * rim, 0.0, 1.0)` [S1, unofficial].
5. Compute vertical profiles as Gaussians: `thin = np.exp(-((z + 0.04) / 0.13) ** 2)`, `middle = np.exp(-((z + 0.10) / 0.30) ** 2)`, and `low = np.exp(-((z + 0.28) / 0.23) ** 2)` [S1, unofficial].
6. Compute footprint: `footprint = _broad_footprint(x, y, variation)` if not a finite boundary, else an array of ones [S1, unofficial].
7. Compute clusters: `cluster = _lobe_cluster(x, y, z, variation)` and `wisps = _wisp_cluster(x, y, z, variation)` [S1, unofficial].
8. Combine based on `type_id` (1–9). For Type 1 (Cirrus): `density = thin * wisps * _smoothstep((0.72 * body + 0.28 * edge - 0.56) / 0.30)` [S1, unofficial]. For Type 9 (Cumulus): `base = _cumulus_base(...)`, `surface = _smoothstep((0.58 * fluffy + 0.42 * broad - 0.20) / 0.70)`, `density = _soft_union(cluster * (0.22 + 0.78 * fluffy), 0.68 * base * (0.30 + 0.70 * surface))` [S1, unofficial]. For cumulonimbus (else branch): `anvil = footprint * np.exp(-((z - 0.48) / 0.16) ** 2)`, `density = _soft_union(cluster, 0.82 * anvil) * (0.40 + 0.60 * fluffy)` [S1, unofficial].
9. Final shaping: `shaped = _smoothstep((density - 0.07) / 0.62)`, `stepped = np.floor(np.clip(shaped, 0.0, 1.0) * 4.0 + 0.20) / 4.0`, `return np.clip((0.12 * stepped + 0.88 * shaped) * strength * (0.94 + 0.06 * detail * rim), 0.0, 1.0)` [S1, unofficial].

**Formulas:**
- **Soft Union:** $S(F_1, F_2, ...) = \text{clip}(1 - \text{exp}(-1.12 \times \text{clip}(\text{sum}(F_i), 0, 1)), 0, 1)$ [S1, unofficial]. Implementation: `np.clip(1.0 - np.exp(-total * 1.12), 0.0, 1.0)` where `total` is the sum of clipped fields [S1, unofficial].
- **Lobe Cluster:** $L = \text{clip}(1 - \text{exp}(-1.18 \times \text{sum}(w_i \times \text{exp}(-\text{dist}_i^2))), 0, 1)$ [S1, unofficial]. Implementation: `np.clip(1.0 - np.exp(-field_sum * 1.18), 0.0, 1.0)` [S1, unofficial].

**Parameters:**
- Detail multiplier for macro noise: 0.10 [S1, unofficial].
- Detail multiplier for body noise: 0.30 [S1, unofficial].
- Detail multiplier for edge noise: 0.55 [S1, unofficial].
- Detail multiplier for flow noise: 0.25 * disturbance [S1, unofficial].
- Strength: $[0.0, 2.0]$ [S1, unofficial].
- Disturbance: $[0.0, 2.0]$ [S1, unofficial].
- Detail: $[0.0, 2.0]$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Concentric shell artifacts in volume rendering are avoided by keeping the texture body continuous density, allowing quantization only in the final stage [S1, unofficial].
- Resolution must be 64, 128, or 256 [S1, unofficial].
- Cloud type ID must be valid (1–9) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def soft_union(fields):
    total = np.clip(np.sum(fields, axis=0), 0.0, 1.0)
    return np.clip(1.0 - np.exp(-total * 1.12), 0.0, 1.0)

def lobe_cluster(x, y, z, variation):
    # Computes sum of weighted Gaussian lobes based on variation parameters
    # Implementation follows L = clip(1 - exp(-1.18 * sum(w_i * exp(-dist_i^2))), 0, 1)
    return np.clip(1.0 - np.exp(-1.18 * variation.lobe_field_sum), 0.0, 1.0)

def cartoon_cloud_density(x, y, z, type_id, variation, strength, disturbance, detail):
    # 1. Generate noise sets (frequencies handled internally by noise function)
    # 2. Compute noise fields
    macro = _fractal_value_noise(variation.macro_lattices, detail * 0.10)
    body = _fractal_value_noise(variation.body_lattices, detail * 0.30)
    edge = _fractal_value_noise(variation.edge_lattices, detail * 0.55)
    flow = _fractal_value_noise(variation.flow_lattices, disturbance * 0.25)

    # 3. Compute base shapes
    broad = smoothstep((macro - 0.27) / 0.52)
    puffs = smoothstep((0.56 * macro + 0.44 * body - 0.37) / 0.38)
    rim = smoothstep((edge - 0.33) / 0.48)

    # 4. Compute fluffy composite
    fluffy = np.clip(0.62 * puffs + 0.23 * broad + 0.15 * rim, 0.0, 1.0)

    # 5. Compute vertical profiles
    thin = np.exp(-((z + 0.04) / 0.13) ** 2)
    middle = np.exp(-((z + 0.10) / 0.30) ** 2)
    low = np.exp(-((z + 0.28) / 0.23) ** 2)

    # 6. Compute footprint
    footprint = _broad_footprint(x, y, variation) if not variation.is_finite_boundary else np.ones_like(x)

    # 7. Compute clusters
    cluster = lobe_cluster(x, y, z, variation)
    wisps = _wisp_cluster(x, y, z, variation)

    # 8. Combine based on type_id
    if type_id == 1:
        density = thin * wisps * smoothstep((0.72 * body + 0.28 * edge - 0.56) / 0.30)
    elif type_id == 9:
        base = _cumulus_base(x, y, z, variation)
        surface = smoothstep((0.58 * fluffy + 0.42 * broad - 0.20) / 0.70)
        density = soft_union([cluster * (0.22 + 0.78 * fluffy), 0.68 * base * (0.30 + 0.70 * surface)])
    else:
        anvil = footprint * np.exp(-((z - 0.48) / 0.16) ** 2)
        density = soft_union([cluster, 0.82 * anvil]) * (0.40 + 0.60 * fluffy)

    # 9. Final shaping
    shaped = smoothstep((density - 0.07) / 0.62)
    stepped = np.floor(np.clip(shaped, 0.0, 1.0) * 4.0 + 0.20) / 4.0
    return np.clip((0.12 * stepped + 0.88 * shaped) * strength * (0.94 + 0.06 * detail * rim), 0.0, 1.0)
```

## Subtopics

### [Blocky Volumetric Clouds](12303-blocky-volumetric-clouds.md)
Blocky Volumetric Clouds is a procedural rendering technique that generates cartoon-style cloud densities by sampling a 2D texture at the cloud layer's Y-coordinate, creating a distinct "blocky" appearance compared to noise-based realistic clouds. It solves the problem of rendering volumetric clouds in a style consistent with voxel-based games while providing simplified lighting calculations. It differs from its sibling [Cartoon Cloud Density Generation](8309-cartoon-cloud-density-generation.md) by relying on a static 2D density map rather than multi-octave noise functions for the base structure.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels $N$, as each voxel requires evaluation of multiple noise functions and arithmetic operations [S1, unofficial].
- **Memory Complexity:** Linear with respect to $N$ for storing the density field, while noise lattices are stored separately and are small relative to $N$ [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with resolution (64³, 128³, 256³), where higher resolutions require more noise evaluations but maintain the same algorithmic structure [S1, unofficial].
- **Strengths:** Produces stylized, cartoon-like clouds with distinct features (puffs, rims, wisps), maintains continuous density to avoid rendering artifacts, and uses a modular design that allows easy adjustment of cloud types [S1, unofficial].
- **Limitations:** Requires careful tuning of parameters for different cloud types, and the quantization step may introduce aliasing if not handled properly in the renderer [S1, unofficial].
- **When to use:** Stylized games, voxel-based games, and cartoon-style visual effects [S1, unofficial].
- **When not to use:** Photorealistic cloud rendering, where more complex physical models are required [S1, unofficial].

## Background
The method is implemented in the open-source project Noise-Cloud by mingtu149411 [S1, unofficial]. It is designed for procedural generation of cloud volumes in computer graphics, specifically targeting stylized aesthetics, and builds on the principles of [Noise-based Density Generation](16925-noise-based-density-generation.md) and [Procedural Noise Functions](1799-procedural-noise-functions.md) [S1, unofficial].

## Sources
[S1] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
