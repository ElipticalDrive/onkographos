# Relightable 3D Gaussian

Also called: Relightable 3D Gaussian Splatting

## Overview
Relightable 3D Gaussian is a rendering method that extends 3D Gaussian Splatting by assigning per-Gaussian BRDF parameters (albedo, roughness, normal) and precomputed visibility for shadows [S1, unofficial]. It differs from standard 3D Gaussian Splatting by enabling dynamic relighting, setting it apart from siblings like [3D Gaussian Splatting with BRDF Embedding](1174-3d-gaussian-splatting-with-brdf-embedding.md) and [Inverse Rendering with Gaussians (GS-IR / GIR)](6153-inverse-rendering-with-gaussians-gs-ir-gir.md) [S1, unofficial].

## How it works
**Inputs:** Not given in the sources [S1, unofficial].
**Outputs:** Not given in the sources [S1, unofficial].
**Data Structures:** Each Gaussian $i$ stores base attributes (position, covariance, opacity, color) and method-specific attributes: per-Gaussian BRDF parameters (albedo $\mathbf{k}_d$, roughness $\rho$, normal $\mathbf{n}$) and a precomputed visibility factor $v_i$ for shadows [S1, unofficial].
**Steps:**
1. **Parameter Assignment:** During training or preprocessing, assign albedo $\mathbf{k}_d$, roughness $\rho$, and normal $\mathbf{n}$ to each Gaussian, and compute precomputed visibility $v_i$ to account for self-occlusion and shadows [S1, unofficial].
2. **Rendering:** For each pixel, splat the Gaussians in screen space [G]. Compute the BRDF contribution using the assigned parameters and current lighting, then modulate the contribution by the visibility factor $v_i$ to apply shadows [S1, unofficial].
3. **Compositing:** Accumulate the modulated contributions of all Gaussians, respecting opacity and depth order, to produce the final pixel color [G].
**Formulas:** Not given in the sources [S1, unofficial].
**Parameters:** Albedo $\mathbf{k}_d$, roughness $\rho$, normal $\mathbf{n}$, and visibility $v_i$ [S1, unofficial].
**Edge Cases:** Not given in the sources [S1, unofficial].

## Subtopics

### R3DG
R3DG is a variant that combines BRDF parameters with ambient occlusion baked per Gaussian [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources [S1, unofficial].
**Memory Complexity:** Increased memory usage due to storage of BRDF parameters and visibility factors per Gaussian [S1, unofficial].
**Performance:** Specific measured performance data is not given in the sources [S1, unofficial].
**Strengths:** Enables dynamic relighting and physically-based materials [S1, unofficial].
**Limitations:** Requires additional training or preprocessing for BRDF and visibility parameters [S1, unofficial].
**When to Use:** When dynamic lighting and physically-based materials are required [S1, unofficial].
**When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Relightable 3D Gaussian was introduced by Gao et al. in ECCV'24 [S1, unofficial]. It builds on 3D Gaussian Splatting to address the need for dynamic lighting and material representation [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
