# Neural LiDAR Fields


## Overview
Neural LiDAR Fields (LiDAR4D) reconstructs LiDAR point clouds into an implicit continuous representation by modeling geometric depth, reflection intensity, and ray-drop probability, differing from standard NeRFs which optimize for photometric RGB loss [S1]. It distinguishes itself by combining coarse-resolution multi-planar features with high-resolution hash grids to handle large-scale dynamic driving scenarios efficiently [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** LiDAR sensor origin $o$, laser direction $\mathbf{d}$ (defined by azimuth $\theta$ and elevation $\phi$), and temporal features [S1].
*   **Outputs:** Predicted depth $\hat{\mathcal{D}}(\mathbf{r})$, intensity $\hat{\mathcal{I}}(\mathbf{r})$, and ray-drop probability $\hat{\mathcal{P}}(\mathbf{r})$ for a ray $\mathbf{r}$ [S1].

**Data Structures:**
The method uses a hybrid feature representation [S1]:
1.  **Multi-planar Features:** Coarse-resolution features aggregated over time [S1].
2.  **Hash Grid:** High-resolution spatial features [S1].
3.  **Temporal Encoding:** Encodes time steps for dynamic scene modeling [S1].
4.  **Positional Encoding:** Hierarchical sine/cosine encoding for coordinates and directions [S1].

**Numbered Steps:**
1.  **Ray Generation:** Define the laser ray origin $o$ at the LiDAR sensor center [S1]. Compute direction $\mathbf{d}$ using azimuth $\theta$ and elevation $\phi$:
    $$ \mathbf{d} = (\cos \theta \cos \phi , \ \sin \theta \sin \phi , \ \cos \phi )^T $$
    [S1]
2.  **Sampling:** Sample $N$ 3D points $z_i$ along the ray $\mathbf{r}$ within the defined range [S1].
3.  **Feature Query:** For each sample point, retrieve temporal aggregated planar features $\mathbf{f}_\mathrm{planar}$ and hash features $\mathbf{f}_\mathrm{hash}$ [S1]. Compute positional encoding $\gamma(\mathbf{d})$ for the view direction [S1].
4.  **Density Prediction:** Query a neural field (MLP) to predict density $\sigma_i$ at each sample point $z_i$ [S1].
5.  **Intensity and Ray-Drop Prediction:** Use separate MLPs to predict point-wise intensity $i_i$ and ray-drop probability $p_i$:
    $$ i_i = \mathrm {MLP}_\mathrm {intensity}(\mathbf {f}_\mathrm {planar}, \mathbf {f}_\mathrm {hash}, \gamma (\mathbf {d})) $$
    $$ p_i = \mathrm {MLP}_\mathrm {raydrop}(\mathbf {f}_\mathrm {planar}, \mathbf {f}_\mathrm {hash}, \gamma (\mathbf {d})) $$
    [S1]
6.  **Alpha Computation:** Compute opacity $\alpha_i$ for each sample:
    $$ \alpha_i = 1 - e^{-\sigma_i \delta_i} $$
    where $\delta_i$ is the segment length between adjacent samples [G].
7.  **Rendering:** Compute the final rendered values using alpha-composition:
    *   Depth: $\hat {\mathcal {D}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \left ( 1 - e^{-\sigma _i\delta _i} \right ) z_i$
    *   Intensity: $\hat {\mathcal {I}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \alpha _i i_i$
    *   Ray-Drop: $\hat {\mathcal {P}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \alpha _i p_i$
    where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance [S1].
8.  **Ray-Drop Refinement (Optional):** A U-Net with residuals refines the global ray-drop mask $\hat{\mathcal{M}}_\mathrm{Pred}$ using the predicted depth, intensity, and ray-drop probability as inputs, optimized via binary cross-entropy loss [S1].

**Formulas:**
*   Positional Encoding: $\gamma (x) = (\sin (2^{0}x), \cos (2^{0}x), ..., \sin (2^{L-1}x) ,\cos (2^{L-1}x))$ [S1].
*   Depth Rendering: $\hat {\mathcal {D}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \left ( 1 - e^{-\sigma _i\delta _i} \right ) z_i$ [S1].
*   Intensity Rendering: $\hat {\mathcal {I}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \alpha _i i_i$ [S1].
*   Ray-Drop Rendering: $\hat {\mathcal {P}}(\mathbf {r}) = \sum _{i=1}^{N}T_i \alpha _i p_i$ [S1].

**Parameters:**
*   $N$: Number of samples per ray. Not given in the sources.
*   $L$: Maximum frequency for positional encoding. Not given in the sources.
*   FOV: 360-degree horizontal field of view for spinning LiDAR [S1].

**Edge Cases and Pitfalls:**
*   **Ray-Drop Noise:** Raw point-wise ray-drop prediction is noisy; global refinement via U-Net is recommended to preserve consistent patterns [S1].
*   **Hash Collisions:** The method uses multi-planar features combined with hash grids to substantially avoid adverse effects of hash collisions [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Evaluated on LiDARsim, NKSR, and PCGen datasets [S1].
*   **Scaling:** Designed for large-scale dynamic driving scenarios [S1].
*   **Strengths:** Efficient reconstruction via hybrid features; handles dynamic scenes with temporal encoding; models LiDAR-specific properties (intensity, ray-drop) [S1].
*   **Limitations:** Relies on LiDAR data; ray-drop prediction requires refinement [S1].
*   **When to Use:** Novel space-time view LiDAR synthesis for dynamic environments [S1].

## Background
*   **Origin:** Proposed in "LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis" [S1].
*   **History:** Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) but redefines neural fields for LiDAR data, focusing on geometric depth, reflection intensity, and ray-drop probability [S1].
*   **Usage:** Used for large-scale dynamic driving scenario reconstruction and novel view synthesis [S1].

## Sources
[S1] LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis, https://doi.org/10.1109/cvpr52733.2024.00492, fetched 2026-10-30
