# RS-Recon
Also called: Ray-Distance Volume Rendering for Neural Scene Reconstruction
## Overview
RS-Recon is a neural scene reconstruction method that replaces the standard Signed Distance Function (SDF) with a Signed Ray Distance Function (SRDF) to model volume density [S1]. It solves the problem of noise and inaccuracies in multi-object indoor scenes where global SDFs suffer from fluctuations due to neighboring surfaces not on the camera ray [S1]. Unlike SDF-based siblings, RS-Recon measures the shortest distance to the surface along the specific camera ray, eliminating interference from surrounding geometry [S1]. It additionally employs a self-supervised visibility task to improve geometric accuracy without requiring multi-view geometry computations [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view RGB images of an indoor scene and corresponding camera poses [S1].
*   **Output:** Rendered RGB images and an implicit 3D geometry representation [S1].

**Data Structures:**
The method uses three distinct Multi-Layer Perceptrons (MLPs) [S1]:
1.  **Geometry MLP ($f_g$):**
    *   **Input:** Encoded position $\mathbf{x}$ (optionally combined with grid features) [S1].
    *   **Output:** SDF value $s(\mathbf{x})$ and geometry features $\mathbf{F}_g$ [S1].
2.  **SRDF MLP ($f_s$):**
    *   **Input:** Encoded position $\mathbf{x}$ and camera ray direction $\mathbf{d}$ [S1].
    *   **Output:** Signed Ray Distance value $r(\mathbf{x}, \mathbf{d})$ and visibility probability $v(\mathbf{x}, \mathbf{d})$ [S1].
3.  **Color MLP ($f_c$):**
    *   **Input:** Geometry features $\mathbf{F}_g$ and viewing direction $\mathbf{d}$ [S1].
    *   **Output:** Color $\mathbf{c}$ [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each pixel, cast a camera ray and sample points $\mathbf{x}_i$ along it [G].
2.  **SRDF Prediction:** Query $f_s(\mathbf{x}_i, \mathbf{d})$ to obtain the SRDF value $r_i$ and visibility probability $v_i$ [S1].
3.  **Density Conversion:** Transform $r_i$ into a ray-conditioned volume density $\sigma_i$ concentrated near the zero-level set [S1]. [G] A standard implementation uses a differentiable peak function such as $\sigma_i = \frac{1}{\epsilon + |r_i|}$ or a Gaussian mapping centered at $r_i=0$.
4.  **SDF Prediction:** Query $f_g(\mathbf{x}_i)$ to obtain the global SDF value $s_i$ and geometry features $\mathbf{F}_g$ [S1].
5.  **Color Prediction:** Query $f_c(\mathbf{F}_g, \mathbf{d})$ to predict color $\mathbf{c}_i$ [S1].
6.  **Volume Rendering:** Integrate $\sigma_i$ and $\mathbf{c}_i$ along the ray using standard volumetric rendering to produce the pixel color [S1].
7.  **Visibility Prediction:** The SRDF MLP directly outputs the visibility probability $v_i$ for each sampled point [S1].

**Formulas:**
*   **SRDF Definition:** $r(\mathbf{x}, \mathbf{d})$ represents the signed distance to the nearest surface intersection along the ray passing through $\mathbf{x}$ with direction $\mathbf{d}$ [S1].
*   **SRDF-SDF Consistency Loss ($\mathcal{L}_{con}$):** Constrains the signs of $r$ and $s$ to match, ensuring consistent spatial occupancy indication [S1]:
    $$ \mathcal{L}_{con} = \mathbb{E} \left[ \max(0, -\text{sign}(r) \cdot s) \right] $$
    [G] This hinge-style loss penalizes points where the SRDF and SDF signs disagree.
*   **Self-Supervised Visibility Loss:** Generates pseudo-labels from the predicted SRDF and SDF to train the visibility probability [S1]. [G] The loss minimizes the mean squared error between the predicted visibility probability and the pseudo-label indicating occlusion status.

**Parameters:**
*   **MLP Architectures:** $f_g$, $f_s$, and $f_c$ are standard MLPs [S1]. Specific layer sizes are not given in the sources.
*   **Sampling:** Number of samples per ray is not given in the sources.

**Edge Cases and Pitfalls:**
*   **Multi-object Scenes:** Standard SDFs may produce false local maxima due to neighboring objects; SRDF mitigates this by being strictly ray-specific [S1].
*   **Visibility Computation:** Unlike methods like VIP-NeRF, RS-Recon avoids multi-view geometry computations for visibility labels, reducing computational overhead [S1].
## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Reduces noise in multi-object indoor scenes; eliminates interference from surrounding surfaces not on the camera ray; self-supervised visibility task requires minimal computational increase compared to multi-view geometry methods [S1].
*   **Limitations:** Requires predicting both SRDF and SDF, increasing model complexity compared to single-field approaches [S1].
*   **When to use:** Indoor scene reconstruction with multiple objects where global SDFs suffer from interference [S1].
## Background
RS-Recon was proposed in the paper "Ray-Distance Volume Rendering for Neural Scene Reconstruction" [S1]. It addresses limitations in NeRF-based reconstruction methods that use SDFs for density modeling, specifically in indoor environments with multiple objects [S1]. The method builds on the principles of [Signed Distance Function (SDF) Representations](12495-signed-distance-function-sdf-representations.md) but introduces the SRDF to handle ray-specific density distribution [S1].
## Sources
[S1] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
