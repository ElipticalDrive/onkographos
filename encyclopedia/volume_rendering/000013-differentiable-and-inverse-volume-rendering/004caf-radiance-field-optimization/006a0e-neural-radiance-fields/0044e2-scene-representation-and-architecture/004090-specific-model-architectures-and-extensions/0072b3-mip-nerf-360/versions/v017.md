# Mip-NeRF 360

Also called: Unbounded NeRF, mip360

## Overview
Mip-NeRF 360 extends NeRF rendering quality to unbounded scenes where the camera may rotate 360 degrees and content exists at arbitrary distances [S2, S5]. It solves the problems of blurry renderings and floating artifacts in large-scale captures by combining anti-aliased cone-casting with a non-linear scene contraction that maps infinite space into a bounded domain [S1, S2]. Unlike its parent [Mip-NeRF](10278-mip-nerf.md), which handles aliasing for bounded objects, Mip-NeRF 360 introduces online distillation and a distortion-based regularizer to manage the ambiguity and capacity constraints of unbounded environments [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated images with known camera poses and intrinsics (near plane $t_n$, far plane $t_f$) [S2].
*   **Outputs:** A rendered pixel color $\mathbf{C}(\mathbf{r})$ for any ray $\mathbf{r}$, and the trained parameters for the Proposal MLP and NeRF MLP [S2].

**Data Structures:**
1.  **Proposal MLP:** A small multi-layer perceptron parameterized by $\Theta_{\text{prop}}$ [S2]. It takes the contracted 3D coordinates (or their integrated positional encodings) and outputs a scalar volumetric density $\tau$ [S2]. It does not output color [S2].
2.  **NeRF MLP:** A larger multi-layer perceptron parameterized by $\Theta_{\text{NeRF}}$ [S2]. It takes integrated positional encodings of contracted 3D coordinates and view direction, and outputs volumetric density $\tau$ and color $\mathbf{c}$ [S2].
3.  **Sampling Intervals:** A sorted list of distances $t$ along the ray [S2].

**Method Steps:**

1.  **Scene Contraction:**
    Map any 3D point $\mathbf{x} \in \mathbb{R}^3$ to a bounded domain using the contraction function [S2][S7, unofficial]:
    $$
    \text{contract}(\mathbf{x}) = \begin{cases} 
    \mathbf{x} & \|\mathbf{x}\| \le 1 \\
    \left(2 - \frac{1}{\|\mathbf{x}\|}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|} & \|\mathbf{x}\| > 1
    \end{cases}
    $$
    This allocates more MLP capacity to nearby content and compresses distant content [S2].

2.  **Coarse Sampling:**
    Sample $N_c$ distances uniformly from the camera's near and far planes:
    $$
    t^c \sim \mathcal{U}[t_n, t_f], \quad \mathbf{t}^c = \text{sort}(\{t^c\})
    $$
    Define intervals $T_i^c = [t_i^c, t_{i+1}^c)$ [S2].

3.  **Proposal Network Evaluation:**
    For each interval $T_i^c$, compute the mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ of the conical frustum [S6]. The mean is the center of the interval, and the covariance radius is determined by the ray's focal length and pixel size [S2].
    Evaluate the Proposal MLP to get coarse densities $\tau_i^c$:
    $$
    \tau_i^c = \text{ProposalMLP}(\text{contract}(\boldsymbol{\mu}); \Theta_{\text{prop}})
    $$
    [S2].

4.  **Fine Sampling (Online Distillation):**
    Compute coarse alpha compositing weights $w_i^c$ using the coarse densities:
    $$
    w_i^c = \left(1 - e^{-\tau_i^c (t_{i+1}^c - t_i^c)}\right) e^{-\sum_{j < i} \tau_j^c (t_{j+1}^c - t_j^c)}
    $$
    where $\Delta t_j^c = t_{j+1}^c - t_j^c$ [S2].
    Sample $N_f$ fine distances from the histogram defined by $\mathbf{t}^c$ and $\mathbf{w}^c$ using inverse transform sampling:
    $$
    \mathbf{t}^f \sim \text{hist}(\mathbf{t}^c, \mathbf{w}^c), \quad \mathbf{t}^f = \text{sort}(\{t^f\})
    $$
    [S2].

5.  **NeRF Network Evaluation:**
    For each fine interval $T_i^f$, compute mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ [S6].
    Compute the **Integrated Positional Encoding** $\gamma(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ for $L$ frequency bands [S2, S6]:
    $$
    \gamma(\boldsymbol{\mu}, \boldsymbol{\Sigma}) = \left\{ \begin{bmatrix} \sin(2^\ell \boldsymbol{\mu}) \exp\left(-2^{2\ell-1} \operatorname{diag}(\boldsymbol{\Sigma})\right) \\ \cos(2^\ell \boldsymbol{\mu}) \exp\left(-2^{2\ell-1} \operatorname{diag}(\boldsymbol{\Sigma})\right) \end{bmatrix} \right\}_{\ell=0}^{L-1}
    $$
    [S2]. Note: Some implementations include $\pi$ in the frequency scaling [S7, unofficial], but the source formula [S2] does not. We follow [S2].
    
    Query the NeRF MLP with the encoded coordinates and view direction $\mathbf{d}$ to get density $\tau_i$ and color $\mathbf{c}_i$:
    $$
    (\tau_i, \mathbf{c}_i) = \text{NeRFMLP}(\gamma(\boldsymbol{\mu}, \boldsymbol{\Sigma}), \mathbf{d}; \Theta_{\text{NeRF}})
    $$
    [S2].

6.  **Volume Rendering:**
    Compute the final pixel color using alpha compositing [S2]:
    $$
    \mathbf{C}(\mathbf{r}) = \sum_{i} w_i \mathbf{c}_i
    $$
    where the weights are:
    $$
    w_i = \left(1 - e^{-\tau_i (t_{i+1} - t_i)}\right) e^{-\sum_{j < i} \tau_j (t_{j+1} - t_j)}
    $$
    [S2].

7.  **Training Loss:**
    Minimize a weighted combination of reconstruction losses for coarse and fine renders [S2]:
    $$
    \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \frac{1}{10} \mathcal{L}_{\text{recon}}(\mathbf{C}(\mathbf{r}, \mathbf{t}^c), \mathbf{C}^*(\mathbf{r})) + \mathcal{L}_{\text{recon}}(\mathbf{C}(\mathbf{r}, \mathbf{t}^f), \mathbf{C}^*(\mathbf{r}))
    $$
    where $\mathcal{L}_{\text{recon}}$ is mean squared error (MSE), $\mathbf{C}^*$ is the ground truth color, and $\mathcal{R}$ is the set of training rays [S2].
    
    **Distortion Regularizer:**
    The distortion loss penalizes the expected distance of the sampled points from the ray origin, weighted by their contribution to the image, to discourage "floaters" (spurious geometry) [S2][S7, unofficial]. [G: The sources do not provide the exact distortion loss formula. Standard implementations compute the expected distance of the sampled points weighted by their alpha contribution, but the precise formulation is omitted here.]

8.  **Online Distillation Update:**
    The Proposal MLP is not supervised by the image reconstruction loss [S2]. Instead, its weights are updated to match the histogram weights generated by the NeRF MLP [S2]. This allows the small proposal network to guide sampling efficiently while the large NeRF network focuses on high-fidelity rendering [S2].

**Parameters:**
*   $N_c, N_f$: Number of coarse and fine samples. (Not given in the sources.)
*   $L$: Number of frequency bands in positional encoding. (Not given in the sources.)
*   Model Capacity: The total model capacity is approximately 15 times larger than mip-NeRF's capacity [S2].

**Edge Cases and Pitfalls:**
*   **Surface Accuracy:** Mip-NeRF 360 has poor surface accuracy because it uses a density representation without explicit surface geometry [S1].
*   **Unbounded Ambiguity:** Without the distortion regularizer, unbounded scenes suffer from floating artifacts and background collapse [S2][S7, unofficial].
*   **Training Time:** Training time increases by approximately 2 times compared to mip-NeRF [S2].

## Subtopics

### [Zip-NeRF](3030-zip-nerf.md)
Zip-NeRF is a method that integrates scale-aware anti-aliased neural radiance fields with fast grid-based training to achieve lower error rates and faster convergence than prior techniques. It solves the problem of aliasing artifacts in both spatial rendering and the loss function during online distillation, which are particularly prominent when rendering scenes across multiple scales or with sparse sampling. It sets itself apart from its parent [Mip-NeRF 360](3306-mip-nerf-360.md) by replacing the large MLP with an Instant-NGP (iNGP) grid structure and introducing specific anti-aliasing mechanisms (multisampling, downweighting, and interlevel loss) to handle the high-frequency details of grid-based representations. Choose it when rendering scenes across multiple scales or with sparse sampling.

### [Distortion Loss with Power Transformation](4560-distortion-loss-with-power-transformation.md)
A modification of the mip-NeRF 360 distortion loss that applies a power transformation to metric distance before computing the loss. This curves metric distance to aggressively penalize "floaters" (spurious geometry artifacts) near the camera, which significantly improves the quality of rendered videos. Unlike the standard distortion loss, which treats metric distance linearly, this method maps distance into a normalized space where the gradient is steep near the origin and tapers off, resembling log-distance behavior. Choose it when rendering videos and prioritizing artifact suppression over linear distance penalties.

## Operating characteristics
*   **Time Complexity:** Training time is approximately 24-48 hours on the Blender dataset (specifically 26.8 hours reported) on a single NVIDIA A100 GPU [S1]. This is ~2x slower than mip-NeRF but 300% faster than NeRF in Detail's learned proposer approach [S2].
*   **Memory Complexity:** The total model capacity is ~15x larger than mip-NeRF [S2].
*   **Rendering Speed:** Approximately 30+ seconds per image at 1080p on a single A100 GPU [S1].
*   **Performance:**
    *   NeRF Synthetic (Blender): PSNR = 32.4 +- 0.4 dB [S1].
    *   Mip-NeRF 360 Unbounded Dataset: PSNR = 29.4 +- 0.4 dB [S1].
    *   LLFF Forward-Facing: PSNR = 26.4 +- 0.4 dB [S1].
*   **Strengths:** Reduces mean squared error by 57% compared to mip-NeRF; produces realistic synthesized views and detailed depth maps for highly intricate, unbounded real-world scenes [S2]. It shows much smaller degradation on unbounded scenes than NeRF and Instant-NGP [S1].
*   **Limitations:** Poor surface accuracy [S1]; requires a central camera running for a week to establish a model, making it unsuitable for SLAM's arbitrary camera poses [S8].

## Background
Mip-NeRF 360 was introduced in November 2021 as an extension of Mip-NeRF to address the challenges of unbounded scenes, specifically 360-degree captures where the camera rotates around a point [S2][S4, unofficial]. It was the first NeRF variant designed to model unbounded scenes effectively [S8]. The method builds on [Mip-NeRF](10278-mip-nerf.md) by adding non-linear scene parameterization, online distillation, and a distortion-based regularizer [S2][S4, unofficial]. It is widely used as a baseline for unbounded scene reconstruction and has influenced subsequent methods like Zip-NeRF and Nerfacto [S3, S5, S6].

## Sources
[S1] Neural Rendering Techniques, https://doi.org/10.5281/zenodo.19614729, fetched 2026-10-26
[S2] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S5] NeRF-QA: Neural Radiance Fields Quality Assessment Database, https://doi.org/10.1109/qomex58391.2023.10178625, fetched 2026-10-26
[S6] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S7] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S8] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28
