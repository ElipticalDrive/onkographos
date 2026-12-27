# Joint Optimization with Loss Functions

Also called: Joint Optimization of Surfel Parameters and HDR Environment Map

## Overview
Joint optimization with loss functions simultaneously updates scene representation parameters (surfel positions, orientations, and material properties) and environmental lighting parameters (HDR environment maps) via gradient descent to minimize a composite objective [S1, unofficial]. It addresses the ill-posed inverse rendering problem by combining photometric fidelity with geometric regularizers (silhouette, depth consolidation, and normal consistency) to prevent spurious depth layers and enforce geometric thinness [S1, unofficial]. It builds on [Regularization losses](1413-regularization-losses.md) by injecting differentiable geometric priors directly into the optimization loop [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground-truth images $\mathbf{I}^*$, optional foreground masks $\mathbf{M}^*$, camera poses, an initial scene representation (surfel positions $\mathbf{c}$, orientations $\mathbf{q}$, log-space scales, albedo $\rho$, metallic $\rho_m$, roughness $\rho_r$), and an initial HDR environment map [S1, unofficial].
*   **Outputs:** Optimized scene parameters $\Theta$ and optimized HDR environment map [S1, unofficial].

**Data Structures:**
*   **Surfel Parameters:** Each surfel $i$ stores position $\mathbf{c}_i$, orientation (unit quaternion $\mathbf{q}_i$), log-space scales $(\log s_x, \log s_y)$, albedo $\rho_i$, metallic $\rho_{m,i}$, and roughness $\rho_{r,i}$ [S1, unofficial].
*   **HDR Environment Map:** A $16 \times 32$ equirectangular map storing radiance values $L$, optimized directly with solid-angle compensation for non-uniform texel area [S2].
*   **Spatial Data Structure:** A KNN index structure used to compute normal consistency neighbors, rebuilt periodically and cached between updates to amortize computational cost [S1, unofficial].

**Loss Components:**
The total loss is an additive composition:
$$ \mathcal{L} = \mathcal{L}_{\text{photo}} + \lambda_{\text{sil}} \mathcal{L}_{\text{sil}} + \lambda_{\text{cons}} \mathcal{L}_{\text{cons}} + \lambda_{\text{nc}} \mathcal{L}_{\text{nc}} $$
where each $\lambda$ is a scalar weight [S1, unofficial].

1.  **Photometric Loss ($\mathcal{L}_{\text{photo}}$):**
    Combines $\ell_1$ reconstruction and SSIM [S1, unofficial]. For HDR targets, a log-space and sRGB transfer is applied to both rendered $\hat{\mathbf{I}}$ and ground-truth $\mathbf{I}^*$ before computation to compress dynamic range [S1, unofficial].
    $$ \mathcal{L}_{\text{photo}} = (1 - \lambda_{\text{ssim}}) \|\hat{\mathbf{I}} - \mathbf{I}^*\|_1 + \lambda_{\text{ssim}} (1 - \text{SSIM}(\hat{\mathbf{I}}, \mathbf{I}^*)) $$
    where $\hat{\mathbf{I}}$ is the rendered image after tone mapping and gamma correction, $\mathbf{I}^*$ is the ground-truth image, and $\lambda_{\text{ssim}}$ controls the relative weighting [S1, unofficial].

2.  **Silhouette Loss ($\mathcal{L}_{\text{sil}}$):**
    Supervises the total accumulated coverage $1 - \bar{T}_{K+1}$ (residual transmittance) against the ground-truth mask $\mathbf{M}^*$ using soft IoU [S1, unofficial].
    $$ \mathcal{L}_{\text{sil}} = \text{IoU}(1 - \bar{T}_{K+1}, \mathbf{M}^*) $$
    where $\bar{T}_{K+1}$ is the residual transmittance, $\mathbf{M}^*$ is the ground-truth mask, and IoU denotes the soft intersection-over-union loss [S1, unofficial]. This term provides a strong signal during early training and is disabled once adaptive density control begins [S1, unofficial].

3.  **Depth Consolidation Loss ($\mathcal{L}_{\text{cons}}$):**
    Prevents spurious depth layers by penalizing weight allocation across distant layers (inter-layer) and depth spread within layers (intra-layer) [S1, unofficial].
    $$ \mathcal{L}_{\text{cons}} = \frac{1}{|\mathcal{P}|} \sum_{p \in \mathcal{P}} (\mathcal{L}_{\text{inter-c}} + \mathcal{L}_{\text{intra-c}}) $$
    $$ \mathcal{L}_{\text{inter-c}} = \sum_{i < j} w_i w_j |z_i - z_j| $$
    $$ \mathcal{L}_{\text{intra-c}} = \sum_i w_i^2 \sigma_i^2 $$
    where $\mathcal{P}$ is the set of pixels, $w_i$ is the compositing weight, $z_i$ is the mean depth, and $\sigma_i^2$ is the depth variance of layer $i$ at pixel $p$ [S1, unofficial]. The inter-layer term drives contributions into a single surface layer, while the intra-layer term encourages surfels in the same group to be tightly coplanar [S1, unofficial].

4.  **Normal Consistency Loss ($\mathcal{L}_{\text{nc}}$):**
    Penalizes angular deviation between a surfel's normal and its orientation-aware nearest neighbors in 3D [S1, unofficial].
    $$ \mathcal{L}_{\text{nc}} = \frac{\sum_i \sum_{j \in \mathcal{N}_i} w_{ij} (1 - \mathbf{n}_i \cdot \mathbf{n}_j)}{\sum_i \sum_{j \in \mathcal{N}_i} w_{ij}} $$
    where $\mathcal{N}_i$ are nearest neighbors with compatible normal orientation, $\mathbf{n}_i, \mathbf{n}_j$ are normals, and $w_{ij} = \exp(-\|\mathbf{c}_i - \mathbf{c}_j\|^2 / 2\sigma^2)$ are distance-dependent weights derived from local intersample spacing [S1, unofficial].

**Optimization Steps:**
1.  **Initialize:** Set up surfel parameters and HDR environment map [S1, unofficial].
2.  **Forward Pass:** Render image $\hat{\mathbf{I}}$ using current scene parameters [S1, unofficial]. Compute residual transmittance $\bar{T}_{K+1}$, layer compositing weights/depths/variances, and surfel normals $\mathbf{n}_i$ [S1, unofficial].
3.  **Loss Computation:** Apply log-space/sRGB transfer to $\hat{\mathbf{I}}$ and $\mathbf{I}^*$ for HDR targets [S1, unofficial]. Compute $\mathcal{L}_{\text{photo}}$, $\mathcal{L}_{\text{sil}}$, $\mathcal{L}_{\text{cons}}$, and $\mathcal{L}_{\text{nc}}$ [S1, unofficial]. Aggregate total loss $\mathcal{L}$ [S1, unofficial].
4.  **Backward Pass:** Compute gradients $\nabla_\Theta \mathcal{L}$ with respect to all surfel parameters and environment map texels [S1, unofficial]. Update parameters using the Adam optimizer [S1, unofficial].
5.  **Maintenance:** Periodically rebuild and cache the KNN spatial data structure for $\mathcal{L}_{\text{nc}}$ [S1, unofficial]. Adjust $\lambda$ weights according to the training schedule (e.g., disable $\mathcal{L}_{\text{sil}}$ after density control starts) [S1, unofficial].

**Parameters:**
*   $\lambda_{\text{ssim}}$: SSIM weighting factor [S1, unofficial].
*   $\lambda_{\text{sil}}, \lambda_{\text{cons}}, \lambda_{\text{nc}}$: Scalar weights for regularization terms [S1, unofficial].
*   Environment Map Resolution: $16 \times 32$ equirectangular [S2].
*   Sampling: Normal-based hemisphere sampling is used to halve the number of rays per pixel compared to full-sphere sampling [S2].

**Edge Cases and Pitfalls:**
*   **Gradient Dominance:** Bright pixels can dominate gradients in HDR scenes; mitigated by log-space/sRGB transfer [S1, unofficial].
*   **Spurious Layers:** Without consolidation loss, multi-layer compositing may distribute surfels across incorrect depths [S1, unofficial].
*   **Over-smoothing:** Screen-space normal regularizers can oversmooth geometry; 3D geometric normal regularization is preferred [S1, unofficial].
*   **Illumination Absorption:** Extended second-stage optimization degrades relighting quality as albedo absorbs illumination information [S2].

## Subtopics

### HDR Environment Map Optimization
Models distant lighting as a high-dynamic-range spherical environment map in equirectangular coordinates [S2]. Radiance values are optimized directly with solid-angle compensation for non-uniform texel area [S2]. It sets itself apart from direct optimization of lighting parameters by preserving high-frequency angular detail and supporting sharp cast shadows without requiring many analytic lobes [S2]. Use when accurate relighting is required [G]. Map resolution is typically $16 \times 32$, limiting recoverable illumination bandwidth to the object's BRDF lobes [S2]. Normal-based hemisphere sampling halves the number of rays per pixel compared to full-sphere sampling [S2]. After hemisphere culling and empty-space removal, there are 512 candidate directions [S2].

## Operating characteristics
*   **Time Complexity:** Optimization iterations involve ray tracing for visibility and shading [S2]. A full second-stage optimization iteration takes approximately 1.25 seconds per iteration on the evaluated hardware [S2]. Forward relighting spends ~55% of time on visibility queries and ~44% on BRDF/environment-map integration [S2].
*   **Memory Complexity:** Depends on the number of surfels and the environment map size ($16 \times 32$ texels) [S2]. The spatial data structure is rebuilt periodically and cached between updates to amortize cost [S1, unofficial].
*   **Performance:** Evaluated on object-level inverse rendering tasks assessing geometry reconstruction, novel view synthesis, and novel scene relighting against mesh-based, volumetric, and point-based baselines [S1, unofficial].
*   **Strengths:** Joint optimization stabilizes the ill-posed inverse problem [S1, unofficial]. Depth consolidation prevents spurious depth layers [S1, unofficial]. Normal consistency improves geometric smoothness [S1, unofficial].
*   **Limitations:** Compact environment map limits high-frequency lighting recovery [S2]. Extended second-stage optimization degrades relighting quality [S2].
*   **When to use:** Inverse rendering tasks requiring both geometry and lighting recovery [G].
*   **When not to use:** Real-time applications requiring instant convergence, or scenes where lighting is known and fixed [G].

## Background
Developed for joint optimization of surfel parameters and HDR environment maps in inverse rendering [S1, unofficial]. The method addresses the challenges of jointly optimizing material and lighting parameters, which are highly coupled in inverse rendering [S1, unofficial]. It builds on prior work in differentiable rendering and regularization techniques like depth consistency [S1, unofficial].

## Sources
[S1] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S2] VisibilitySplat: Ray-Traced Occlusion for Relighting with 3D Gaussian Splatting, https://doi.org/10.24132/csrn.2026-e17, fetched 2026-10-26
