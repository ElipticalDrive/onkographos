# Sparse-Controlled 3D Gaussian Splatting

Also called: SC-GS, Sparse-Controlled

## Overview
Sparse-Controlled 3D Gaussian Splatting (SC-GS) is a dynamic scene representation method that utilizes a small set of user-provided or learned sparse control points to drive the deformation of dense 3D Gaussians [S1, unofficial][S2, unofficial][S3]. Unlike methods that apply per-Gaussian deformation networks, SC-GS propagates edits across time via a learned deformation prior, resulting in a compact and editable representation [S1, unofficial][S2, unofficial]. It is distinguished by its ability to enable large deformations, soft body simulation, and local manipulation through sparse control points linked to time-varying 6 DoF transformations [S3]. The method builds on [Gaussian Splatting Deformation](22469-gaussian-splatting-deformation.md).

## How it works
SC-GS learns a set of sparse control points in canonical space alongside the dense 3D Gaussian parameters [S3]. The deformation of each Gaussian is determined by its proximity to these control points, which are associated with time-varying 6 DoF transformations [S3].

**Inputs and Outputs:**
- **Inputs:** Sparse control points (positions and initial 6 DoF transformations), dense canonical Gaussian parameters (position $\mu$, rotation $q$, scale $s$, opacity $\sigma$, color $c$), and a timestamp $t$ [S3].
- **Outputs:** Deformed Gaussian parameters $(\mu_t, q_t, s_t)$ for rendering at time $t$ [S3].

**Data Structures:**
1. **Sparse Control Points:** A set of $K$ points [S2, unofficial][S3]. Each point $k$ has a canonical position $\mathbf{c}_k$ and a transformation parameter vector $\mathbf{p}_k$ (representing 6 DoF) [S3].
2. **Dense Gaussians:** $N$ Gaussians with canonical parameters $\mu, q, s, \sigma, c$ [S3].
3. **Deformation MLP:** An MLP that takes spatial location and time as input to predict transformation parameters or offsets [S3].

**Algorithm Steps:**
1. **Initialize:** Learn canonical Gaussian parameters and sparse control points jointly [S3].
2. **Compute Influence:** For each Gaussian $i$ at position $\mu_i$, compute its influence weights from the $K$ control points based on spatial distance [S2, unofficial][S3].
3. **Predict Transformations:** For each control point $k$, predict its time-varying 6 DoF transformation at time $t$ using an MLP conditioned on the control point's canonical location and time $t$ [S3].
4. **Interpolate Motion:** Locally interpolate the 6 DoF transformations from the control points to generate the motion for each Gaussian [S3]. This involves combining the predicted transformations weighted by the influence weights [S2, unofficial][S3].
5. **Apply Deformation:** Apply the interpolated transformation to the canonical Gaussian parameters to obtain deformed parameters $(\mu_t, q_t, s_t)$ [S3].
6. **Render:** Render the deformed Gaussians using standard 3D Gaussian Splatting rasterization [S3].

**Formulas:**
Let $\mathbf{T}_k(t)$ be the 6 DoF transformation of control point $k$ at time $t$, predicted by an MLP $f_{MLP}(\mathbf{c}_k, t)$ [S3].
The transformation for Gaussian $i$, $\mathbf{T}_i(t)$, is interpolated from $\mathbf{T}_k(t)$ based on weights $w_{ik}$ [S2, unofficial][S3]:
$$ \mathbf{T}_i(t) = \sum_{k=1}^{K} w_{ik} \mathbf{T}_k(t) $$
where $w_{ik}$ are influence weights derived from the distance between $\mu_i$ and $\mathbf{c}_k$ [S2, unofficial][S3].
The deformed parameters are obtained by applying $\mathbf{T}_i(t)$ to the canonical parameters [S3].

**Parameters:**
- Number of control points $K$: Small, user-provided or learned [S1, unofficial][S2, unofficial].
- MLP architecture: Predicts 6 DoF parameters from location and time [S3].

**Edge Cases and Pitfalls:**
- Faces challenges with intense movements and detailed surface deformation [S4, unofficial].
- Large-scale deformation may be difficult if control points are insufficient [S4, unofficial].

## Subtopics

### SC4D
SC4D migrates the idea of sparse control points from SC-GS to model deformation and appearance more efficiently [S4, unofficial]. It adapts the sparse control point mechanism to handle both geometric deformation and appearance changes, potentially offering improved efficiency or quality in dynamic scene modeling compared to the original SC-GS formulation [S4, unofficial].

## Operating characteristics
- **Strengths:** Compact representation due to sparse control points; enables local manipulation and large deformations; editable [S1, unofficial][S2, unofficial][S3].
- **Limitations:** Struggles with intense movements and detailed surface deformation [S4, unofficial].
- **When to use:** When scene dynamics are driven by identifiable sparse features or when user editing of dynamic scenes is required [S1, unofficial][S3].
- **When not to use:** For scenes with highly complex, dense, or intense non-rigid deformations where control points cannot adequately capture the motion [S4, unofficial].

## Background
SC-GS was introduced as a method to allow sparse user-provided control points to edit dynamic scenes, propagating edits across time via a learned deformation prior [S1, unofficial]. It is part of the broader effort to make 3D Gaussian Splatting dynamic and editable, moving beyond per-Gaussian deformation networks [S2, unofficial][S3]. The method jointly learns 3D Gaussian parameters and sparse control points in canonical space, along with an MLP for dynamic novel view synthesis [S3]. It employs an adaptive strategy to handle motion complexity and an ARAP (As-Rigid-As-Possible) loss to maintain local rigidity [S3].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
