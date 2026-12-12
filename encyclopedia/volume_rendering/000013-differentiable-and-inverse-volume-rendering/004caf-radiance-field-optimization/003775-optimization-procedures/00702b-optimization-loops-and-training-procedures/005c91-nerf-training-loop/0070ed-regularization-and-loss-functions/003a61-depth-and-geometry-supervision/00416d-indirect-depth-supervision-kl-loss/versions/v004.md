# Indirect Depth Supervision (KL Loss)

Also called: DS-NeRF loss, Depth supervision via KL-divergence, KL-Divergence Depth Loss, LiDAR depth loss

## Overview
Indirect Depth Supervision treats the volume-rendering weights along a ray as a discrete probability distribution of depth and minimizes the Kullback-Leibler (KL) divergence between this rendered distribution and a unimodal target distribution centered at a measured LiDAR range [S1, unofficial][S2]. It differs from direct depth supervision (e.g., [Direct Depth Supervision](11396-direct-depth-supervision.md)) by comparing distributions rather than scalar expected values, thereby constraining the shape of the density field rather than just its mean [S1, unofficial][S2].

## How it works
**Inputs and Outputs**
*   **Inputs**:
    *   A set of LiDAR rays $\mathcal{R}_{\text{LiDAR}}$, where each ray $r$ has a measured range $d_r^*$ [S1, unofficial].
    *   For each ray, the sampled depths $d_i$, rendering weights $w_i$, and sample spacing $\Delta t_i$ [S1, unofficial][S2].
    *   The voxel size $v_{s_i}$ containing each sample point $i$ [S1, unofficial].
    *   Hyperparameters: $\epsilon$ (kernel bound/parameter) and $\hat{\sigma}$ (variance parameter) [S2].
*   **Outputs**:
    *   A scalar loss value $\mathcal{L}_{\text{depth}}$ to be minimized [S1, unofficial].

**Data Structures**
*   **Rendering Weights ($w_i$)**: Computed as $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$, where $T_i$ is accumulated transmittance and $\sigma_i$ is density [G]. These form the source distribution $p_r(d_i) = w_i$ [S1, unofficial].
*   **Target Distribution ($q_r$)**: A discrete distribution defined over the sample points $d_i$ [S1, unofficial].

**Steps**
1.  **Compute Rendering Weights**: For each LiDAR ray $r$, compute the rendering weights $w_i$ for all samples $i$ along the ray [S1, unofficial]. These weights sum to approximately 1 and represent the probability that the ray interacts with the scene at depth $d_i$ [G].
2.  **Construct Target Distribution**: For each sample $i$ on ray $r$, compute the unnormalized target probability $q_r(d_i)$ using a Gaussian kernel centered at the measured LiDAR range $d_r^*$ [S1, unofficial]:
    $$ q_r(d_i) \propto \Delta t_i \exp\left(-\frac{(d_i - d_r^*)^2}{2v_{s_i}^2}\right) $$
    where $d_i$ is the depth of sample $i$, $\Delta t_i$ is the spacing between samples, and $v_{s_i}$ is the size of the voxel containing sample $i$ [S1, unofficial].
3.  **Normalize Target Distribution**: Normalize $q_r(d_i)$ so that $\sum_i q_r(d_i) = 1$ [G].
4.  **Compute KL Divergence**: Calculate the KL divergence for ray $r$ and sum over all LiDAR rays [S1, unofficial]:
    $$ \mathcal{L}_{\text{depth}} = \sum_{r \in \mathcal{R}_{\text{LiDAR}}} D_{\text{KL}}(q_r(d) \parallel p_r(d)) $$
    Expanding the KL divergence $D_{\text{KL}}(q \parallel p) = \sum_i q_r(d_i) \log q_r(d_i) - \sum_i q_r(d_i) \log p_r(d_i)$, and noting that $\sum_i q_r(d_i) \log q_r(d_i)$ is constant with respect to the network parameters (as $q$ depends only on ground truth and geometry, not $\sigma$ or $\mathbf{c}$), the loss simplifies to [S1, unofficial]:
    $$ \mathcal{L}_{\text{depth}} = - \sum_{r \in \mathcal{R}_{\text{LiDAR}}} \sum_i q_r(d_i) \log(w_i) $$
    *Note: Source [S2] presents a variant involving a kernel $\epsilon(x)$ and variance $\hat{\sigma}$, but the core DS-NeRF formulation [S1, unofficial] is the standard implementation referenced in [S2] as the representative of indirect supervision [S2].*

**Parameters**
*   $v_{s_i}$: The size of the voxel containing sample $i$. This parameter causes the target distribution to sharpen as the map refines (i.e., as voxel sizes decrease) [S1, unofficial].
*   $\hat{\sigma}$: Variance parameter used in some variants (e.g., URF loss) [S2].
*   $\epsilon$: Kernel parameter bounding the domain of the target distribution [S2].

**Pitfalls**
*   **Voxel Size Dependency**: The target distribution width depends on $v_{s_i}$ [S1, unofficial]. If voxel sizes change during training (e.g., in adaptive voxel methods), the target distribution changes, potentially causing instability [G].
*   **Sparsity**: The loss only applies to rays with LiDAR measurements [S1, unofficial]. Between these rays, the density field is unconstrained by this loss, potentially leading to "rippling" or drift in unobserved regions [S1, unofficial].
*   **Implementation Availability**: The URF loss variant has no open-source implementation; the DS-NeRF KL loss is the standard representative [S2].

## Operating characteristics
*   **Time Complexity**: Linear in the number of LiDAR rays and samples per ray [G]. Requires computing the Gaussian kernel for each sample on each LiDAR ray [G].
*   **Memory Complexity**: Linear in the number of samples on LiDAR rays to store $w_i$ and $q_r(d_i)$ [G].
*   **Strengths**: Enforces geometric consistency with LiDAR scans by aligning the probability distribution of rendering weights with the depth prior [S2].
*   **Limitations**: Only effective where LiDAR data is available [S1, unofficial]. Does not prevent artifacts in unobserved regions [S1, unofficial]. Requires careful handling of voxel sizes to maintain consistent target distribution scaling [S1, unofficial].
*   **When to use**: When LiDAR data is available and geometric consistency is critical, especially in outdoor or large-scale scenes [S1, unofficial][S2].

## Background
*   **Origin**: The method was introduced in DS-NeRF [S1, unofficial][S2]. It treats rendering weights as a discrete depth distribution and minimizes KL divergence to a target distribution centered at measured LiDAR ranges [S1, unofficial].
*   **History**: It is a form of indirect supervision, where depth priors constrain the NeRF weights rather than the rendered depth directly [S2]. The URF loss is another variant of indirect supervision, but DS-NeRF's KL loss is the primary open-source representative [S2].
*   **Usage**: Used in LiDAR-visual mapping and rendering systems, such as SpaRV, to ensure geometric consistency [S1, unofficial].

## Sources
[S1] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
[S2] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
