# Training Optimization

Also called: Joint Optimization of Network Weights, Feature Grids, and Latent Codes

## Overview
Training Optimization refers to the joint minimization of a total loss function with respect to neural network weights, feature grid parameters, and latent codes to reconstruct scenes from observations [S1]. It distinguishes itself from methods that optimize only weights or only latent codes by treating the feature grids and latent codes as learnable parameters alongside the network, enabling flexible reconstruction from single-view or sparse inputs without fixed encoders [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training data (e.g., depth maps with object masks and camera poses [S1], or exemplar volumes for precomputation [S3]); initial network weights; initial feature grids; initial latent codes.
*   **Outputs:** Optimized network weights ($\Theta_s, \Theta_d$), optimized feature grids ($M$), and optimized latent codes ($Z$) [S1].

**Data Structures:**
*   **Network Parameters:**
    *   $\Theta_s$: Learnable parameters of the Signed Distance Function (SDF) model $f_s$ [S1].
    *   $\Theta_d$: Learnable parameters of the Directional Distribution Function (DDF) model $f_d$ [S1].
*   **Feature Grids ($M$):**
    *   $M = (M_s, M_d)$ [S1].
    *   $M_s$: SDF feature grids, defined as $M_s = \{M^s_i \mid i \in \{xy, yz, zx\}\}$ [S1]. These are 2D projection grids storing features for the SDF [S1].
    *   $M_d$: DDF feature grids, defined as $M_d = \{M^d_i \mid i \in \{pxpy, \dots, rzrx\}\}$ [S1]. These are 2D projection grids storing features for the DDF [S1]. The indices correspond to specific viewing direction projections (e.g., $pxpy$ implies projection onto the plane defined by x and y axes for viewing directions) [S1].
*   **Latent Codes ($Z$):**
    *   $Z = \{z_i \mid i = 1 \dots J\}$: A set of latent codes representing $J$ training shapes [S1].

**Loss Function:**
The total loss $\mathcal{L}$ is a weighted sum of individual losses [S1]:
$$ \mathcal{L} = w_s \mathcal{L}_{SDF} + w_d \mathcal{L}_{DDF} + w_\sigma \mathcal{L}_{\sigma} + w_{tv} \mathcal{L}_{TV} + w_{ts} \mathcal{L}_{TS} + w_l \mathcal{L}_{latent} $$
Where:
*   $w_s, w_d, w_\sigma, w_{tv}, w_{ts}, w_l$ are scalar weights for the SDF loss, DDF loss, Ray hit loss, Total Variation (TV) regularizer, TrackSDF regularizer, and latent code regularizer, respectively [S1].
*   Specific silhouette losses are defined as [S1]:
    $$ \mathcal{L}_{S_{s_+}}(m) = \| \langle s, m \rangle \|_1 $$
    $$ \mathcal{L}_{S_{s_-}}(m) = \| |\langle s, 1-m \rangle| - \tau \|_1 $$
    where $s$ is the ground truth silhouette mask, $m$ is the predicted occupancy, and $\tau$ is a threshold [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize $\Theta_s, \Theta_d, M, Z$ [G].
2.  **Sampling:** For each training iteration, sample points along rays from camera poses [G]. For depth map reconstruction, compute intersection points $p$ of rays $r$ with a unit sphere [S1].
3.  **Forward Pass:** Query the SDF model $f_s$ and DDF model $f_d$ using coordinates and directions, retrieving features from grids $M_s$ and $M_d$ and combining them with latent codes $z_i$ [S1].
4.  **Loss Computation:** Compute the individual loss terms ($\mathcal{L}_{SDF}, \mathcal{L}_{DDF}, \dots$) based on the rendered outputs and ground truth [S1].
5.  **Optimization:** Update $\Theta_s, \Theta_d, M, Z$ simultaneously using gradient descent (e.g., SGD or Adam) to minimize $\mathcal{L}$ [S1].
6.  **Test-Time Reconstruction:** For new shapes, keep $\Theta_s, \Theta_d, M$ fixed and optimize only the latent code $z$ for the new shape [S1]. This avoids the need for sphere tracing at every iteration [S1].

**Parameters:**
*   $w_s, w_d, w_\sigma, w_{tv}, w_{ts}, w_l$: Loss weights. Typical values are not specified in the sources [S1].
*   $\tau$: Silhouette threshold. Not specified [S1].

**Edge Cases and Pitfalls:**
*   **Sphere Tracing:** The method highlights that test-time reconstruction obviates the need for sphere tracing at every iteration, which is a common computational bottleneck in implicit surface methods [S1].
*   **Level-Set Derivatives:** Derivatives of distance functions for intersection points cannot be computed by autodiff and must be computed analytically [G].

## Subtopics

### [Factor Fields Optimization](22964-factor-fields-optimization.md)
Factor Fields Optimization is a training method that jointly optimizes network weights, feature grids, and latent codes by modeling signals as a product of factor fields. It distinguishes itself by using a structured factorization (basis and coefficient factors) with DCT-initialized bases, enabling efficient joint optimization of multiple signals by sharing projection and basis parameters while keeping coefficient factors distinct. It regularizes the solution via stochastic dropout to encourage sparsity and prevent co-adaptation of features.

### [End-to-end rate-distortion optimization for CBNs](24053-end-to-end-rate-distortion-optimization-for-cbns.md)
This method jointly optimizes coordinate-based networks (CBNs), latent transform coefficients, and entropy models to minimize a rate-distortion Lagrangian loss, enabling high-fidelity compression of volumetric signals like point cloud attributes. It differs from standard linear transform coding (e.g., RAHT) by omitting the analysis transform, directly learning transform coefficients $V$ via optimization, and using a non-linear CBN for interpolation instead of linear synthesis.

### [ACORN Adaptive Multiscale Network Training](24081-acorn-adaptive-multiscale-network-training.md)
ACORN is a neural representation method that uses an adaptive multiscale decomposition (quadtree or octree) to allocate network resources dynamically during training. It solves the problem of inefficient resource allocation in neural implicit representations, where equal density of training samples and forward passes are typically required for all regions, by refining or coarsening the partition of the input domain to fit signals of interest efficiently. It sets itself apart from fixed-resolution baselines like SIREN by using an Integer Linear Programming (ILP) solver to optimize the block hierarchy based on fitting error, allowing gigapixel image and 3D scene representation with significantly reduced training time and memory usage.

#### ACORN Pruning
ACORN Pruning is a post-optimization step that removes blocks representing perfectly uniform regions from the active partition [S2]. Pruned blocks are stored in a look-up table and cannot be split further, freeing up capacity in the partition for finer splits of other blocks [S2].
*   **Steps:**
    1.  Check if the fitting error $E_i$ of block $B_i$ is less than an application-specific threshold [S2].
    2.  Check if the variance of the values output by the network $\Psi(x_i^{i,j})$ within the block is low (values are not spread) [S2].
    3.  If both criteria are met, prune the block: remove it from the active partition, set its value in a look-up table, and allow the ILP to split other active blocks more aggressively in the next optimization step [S2].
*   **Pitfall:** Pruning is disabled for image fitting tasks because it is assumed that all blocks contain some non-zero texture, making uniform regions unlikely [S2].

#### Modular Precomputation for Synthesized Models
Modular Precomputation is a technique to accelerate optimization for synthesized models by directly downsampling exemplars as precomputation, allowing synthesized models to share this precomputation [S3].
*   **Steps:**
    1.  Downsample all exemplars together by stacking them (randomly) into a single exemplar volume [S3].
    2.  To obtain a synthesized model at lower-resolution, directly replace its blocks with the precomputed downsampled versions [S3].
*   **Pitfall:** Different ways of stacking exemplars can theoretically lead to varying optimization results due to high-order multiple scattering across neighboring exemplars, but in practice, visually identical results are obtained [S3].
*   **Comparison:** Stacking exemplars together guarantees similar scaled phase functions for voxels with similar input albedo and phase functions, avoiding visible discontinuities, and offers better performance than optimizing each exemplar separately [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. ACORN reports 36.9 hours for gigapixel image fitting [S2].
*   **Memory Complexity:** Not given in the sources. ACORN reports 33.0 GB GPU memory for gigapixel image fitting [S2].
*   **Measured Performance:** ACORN achieves 38.59 dB PSNR and 0.94 SSIM on gigapixel images with 168.0 M parameters [S2].
*   **Scaling:** ACORN scales to gigapixel resolutions, exceeding previous limits of 1 MP [S2].
*   **Strengths:** Joint optimization allows reconstruction from single-view data without fixed encoders [S1]. ACORN reduces training time and memory usage compared to fixed-resolution baselines [S1]. Modular precomputation reduces amortized downsampling overhead for synthesized models [S3].
*   **Limitations:** Requires careful tuning of loss weights [S1]. Pruning is not suitable for image fitting [S2].
*   **When to use:** When reconstructing from sparse or single-view data, or when adaptive resolution is needed for large scenes [S1, S2].
*   **When not to use:** When fixed encoders are sufficient and joint optimization is too costly [S1].

## Background
*   **Origin:** The joint optimization of network weights, feature grids, and latent codes was introduced in "FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions" [S1].
*   **History:** ACORN was introduced to dynamically allocate network resources during training using an adaptive multiscale decomposition [S2]. Modular precomputation was developed to accelerate optimization for synthesized models in anisotropic media rendering [S3].
*   **Usage:** Used in 3D reconstruction from depth maps [S1], gigapixel image representation [S2], and rendering anisotropic media [S3].

## Sources
[S1] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
[S2] ACORN: Adaptive Coordinate Networks for Neural Scene Representation, https://doi.org/10.48550/arxiv.2105.02788, fetched 2026-10-26
[S3] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28
