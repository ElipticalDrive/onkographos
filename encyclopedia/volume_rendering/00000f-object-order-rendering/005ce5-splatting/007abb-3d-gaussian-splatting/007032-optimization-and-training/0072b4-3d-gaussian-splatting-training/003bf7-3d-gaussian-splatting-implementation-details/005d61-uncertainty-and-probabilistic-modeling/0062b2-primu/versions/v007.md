# PRIMU

Also called: Primitive-based Representations of Uncertainty

## Overview
PRIMU is a post-hoc uncertainty estimation (UE) framework for 3D Gaussian Splatting (3DGS) that constructs primitive-level representations of error and visibility/coverage from training views to estimate uncertainties for novel views [S1]. It differs from existing methods such as Jiang et al. [11] and Wilson et al. [42] by operating entirely as post-processing without requiring GS retraining, and by extracting 13 optionally direction-dependent features instead of relying on a single uncertainty measure [S1]. It builds on standard 3DGS rendering [17968-variational-bayes-gaussian-splatting.md] and relates to sibling methods like FisherRF [15865-fisherrf.md] and Variational Bayes Gaussian Splatting [17968-variational-bayes-gaussian-splatting.md].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A trained 3DGS model (Gaussian primitives with parameters $\mu, \Sigma, g, c$), a set of training views with known poses, and optionally a small set of holdout views with ground truth for regression training [S1].
*   **Outputs:** Pixel-wise uncertainty maps for novel views (color and depth), or active view selection (AVS) candidates [S1].

**Data Structures:**
*   **Gaussian Primitives:** Each primitive $k$ has a 3D mean $\mu_k$, a 3x3 covariance matrix $\Sigma_k$ (or quaternion/scale representation), a scalar opacity factor $g$, and view-dependent color coefficients $c_k$ (encoded via spherical harmonics) [S1].
*   **Primitive Features:** A vector of 13 features per primitive, optionally direction-dependent [S1]. Key features include: Field-of-View (FoV) count $F(k)$, Training-view coverage $V(k)$, and Rendering error $E(k)$ [S1]. The remaining 10 features are not given in the sources.

**Numbered Steps:**

1.  **Project Training Errors and Coverage:**
    For each training view $v \in \Omega$ (where $\Omega$ is the set of training views):
    a. Render the scene using the trained 3DGS model to obtain predicted color $C_v(\bar{x})$ and depth $D_v(\bar{x})$ for each pixel $\bar{x}$ [S1].
    b. Compute per-pixel reconstruction error $e_{\bar{x}}$ (e.g., $\ell_1$ error for color or depth) against ground truth [S1].
    c. For each Gaussian primitive $k$ visible in view $v$ (i.e., $\bar{x} \in v^{(k)}$ where opacity $\alpha_k(\bar{x}) > \text{threshold}$):
       i. Calculate the contribution factor: $w_{k, \bar{x}} = \alpha_k(\bar{x}) T_k(\bar{x})$, where $T_k(\bar{x}) = \prod_{j=1}^{k-1} (1 - \alpha_j(\bar{x}))$ is the accumulated transparency [S1].
       ii. Aggregate contributions for primitive $k$ in view $v$ using an aggregation function $\text{agg} \in \{\text{max}, \text{sum}, \text{mean}\}$:
           $$ \text{Agg}_{v}(k) = \text{agg}_{\bar{x} \in v^{(k)}} (w_{k, \bar{x}}) $$
           [S1]

2.  **Construct Primitive-Level Representations:**
    For each primitive $k$:
    a. **FoV Count:** $F(k) = |\Omega_k|$, where $\Omega_k$ is the set of training views where primitive $k$ is visible [S1].
    b. **Coverage:** $V(k) = \max_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} (\alpha_k(\bar{x}) T_k(\bar{x}))$ [S1]. This captures the maximum aggregated contribution across all training views [S1].
    c. **Error:** $E(k) = \text{mean}_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} (e_{\bar{x}} \alpha_k(\bar{x}) T_k(\bar{x}))$ [S1]. This captures the mean error-weighted contribution across views [S1].

3.  **Render Uncertainty Feature Maps:**
    For a novel viewpoint:
    a. Project all Gaussian primitives onto the image plane using standard 3DGS splatting [S1].
    b. For each pixel $\bar{x}$, render the primitive-level features (e.g., $F(k), V(k), E(k)$) as separate channels [S1]. This produces "uncertainty feature maps" where each pixel contains the aggregated features of the contributing primitives [S1].
    c. The rendering of a feature map $M$ at pixel $\bar{x}$ is computed similarly to color:
       $$ M(\bar{x}) = \sum_{k=1}^{K} \alpha_k(\bar{x}) T_k(\bar{x}) \cdot \text{feature}_k $$
       where $\text{feature}_k$ is the value of the specific feature for primitive $k$ [S1].

4.  **Aggregate via Regression:**
    a. If holdout data is available, train a gradient boosting regression model on the rendered uncertainty feature maps (from holdout views) to predict the true pixel-wise error (color or depth) [S1].
    b. For novel views, render the uncertainty feature maps and pass them through the trained regression model to obtain the final uncertainty estimate [S1].
    c. If no regression is used, the uncertainty feature maps can be used directly for Active View Selection (AVS) by prioritizing viewpoints with high uncertainty indicators [S1].

**Formulas:**
*   **Opacity:** $\alpha(\bar{x}) = g \Phi(\bar{x}; \bar{\mu}, \bar{\Sigma})$, where $\Phi$ is the 2D Gaussian density, $\bar{\mu}$ is the mean, and $\bar{\Sigma}$ is the covariance [S1].
*   **Color:** $C(\bar{x}) = \sum_{k=1}^{K} \alpha_k(\bar{x}) T_k(\bar{x}) c_k(\vec{d})$, where $c_k(\vec{d})$ is the view-dependent color [S1].
*   **FoV Count:** $F(k) = |\Omega_k|$ [S1].
*   **Coverage:** $V(k) = \max_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} (\alpha_k(\bar{x}) T_k(\bar{x}))$ [S1].
*   **Error:** $E(k) = \text{mean}_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} (e_{\bar{x}} \alpha_k(\bar{x}) T_k(\bar{x}))$ [S1].

**Parameters:**
*   Number of Gaussian-primitive features: 13 [S1]
*   Regression model: Gradient boosting [S1]
*   Aggregation functions: max, sum, or mean [S1]
*   Opacity threshold for visibility: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Geometry Misalignment:** Gaussian splats may misalign with scene geometry even when rendered appearance is correct, leading to depth error between true geometry and splat distribution [S1]. This misalignment directly impacts the accuracy of depth uncertainty estimates [S1].
*   **Undefined Depth Error:** Regions with undefined depth error (e.g., background) should be handled, potentially represented as light gray or excluded from regression [S1].
*   **Generalization:** The regression models show generalization capabilities to unseen scenes, enabling UE without additional holdout data [S1].

## Operating characteristics
*   **Time Complexity:** Post-hoc processing. Rendering feature maps scales linearly with the number of primitives and pixels. Regression inference is a lightweight step [S1].
*   **Memory Complexity:** Requires storing 13 feature values per primitive. No additional model parameters for the UE itself (except the lightweight regression model) [S1].
*   **Strengths:** No retraining required; interpretable features; strong correlation with true errors, especially for depth and foreground objects; generalizes to unseen scenes [S1].
*   **Limitations:** Relies on the quality of the initial 3DGS reconstruction; may not capture all sources of uncertainty (e.g., model misspecification); requires holdout data for optimal regression performance (though not strictly necessary for AVS) [S1].
*   **When to Use:** Safety-critical domains (robotics, medical imaging); Active View Selection; when retraining is not feasible [S1].
*   **When Not to Use:** Not given in the sources.

## Background
PRIMU was introduced by Stehr et al. in 2025 (preprint) as a post-hoc uncertainty estimation framework for Gaussian Splatting [S1]. It addresses the challenge of reliable uncertainty quantification in 3DGS, which is critical for deploying GS in robotics and medicine [S1]. Existing methods often estimate per-primitive uncertainty during training using Fisher information or learned distributions, whereas PRIMU operates entirely as post-processing [S1].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26
