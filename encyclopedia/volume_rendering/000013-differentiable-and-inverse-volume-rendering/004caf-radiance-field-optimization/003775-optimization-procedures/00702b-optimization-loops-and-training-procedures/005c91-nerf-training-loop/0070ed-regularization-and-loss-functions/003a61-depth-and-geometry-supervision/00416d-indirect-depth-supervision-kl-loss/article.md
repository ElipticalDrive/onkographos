# Indirect Depth Supervision (KL Loss)
Also called: DS-NeRF loss, Depth supervision via KL-divergence, KL-Divergence Depth Loss, LiDAR depth loss

## Overview
Indirect Depth Supervision treats the volume-rendering weights along a ray as a discrete probability distribution and minimizes the Kullback-Leibler (KL) divergence between this rendered distribution and a unimodal target distribution centered at a measured LiDAR range [S1, unofficial][S2]. It differs from direct depth supervision (e.g., [Direct Depth Supervision](11396-direct-depth-supervision.md)) by enforcing geometric consistency through distribution alignment rather than penalizing the difference between expected depth values [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of LiDAR rays $\mathcal{R}_{\text{LiDAR}}$. For each ray $r$, the measured range $d_r^*$ (ground truth depth) [S1, unofficial]. The neural network parameters $\theta$ (density $\sigma$ and color $\mathbf{c}$) [G].
*   **Outputs:** A scalar loss value $\mathcal{L}_{\text{depth}}$ to be minimized [S1, unofficial].

**Data Structures:**
*   **Ray Samples:** For each ray $r$, a list of $N$ sample points $t_i$ (depths) and their associated rendering weights $w_i$ [G].
*   **Rendering Weights:** $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$, where $T_i = \prod_{j=1}^{i-1} (1 - \rho(t_j))$ is the accumulated transmittance, $\rho(t_i) = 1 - \exp(-\sigma(\mathbf{r}(t_i))\delta_i)$ is the opacity, and $\delta_i = t_{i+1} - t_i$ is the distance between samples [G].
*   **Target Distribution Parameters:**
    *   $d_r^*$: The measured LiDAR range for ray $r$ [S1, unofficial].
    *   $v_{s_i}$: The size of the voxel containing sample $i$ [S1, unofficial].
    *   $\hat{\sigma}$: A variance parameter controlling the spread of the target distribution [S2].
    *   $\epsilon$: A kernel parameter/bound [S2].

**Numbered Steps:**
1.  **Render Weights:** For each LiDAR ray $r \in \mathcal{R}_{\text{LiDAR}}$, compute the rendering weights $w_i$ for all sample points $t_i$ along the ray using the current network parameters $\theta$ [S1, unofficial][S2].
2.  **Construct Target Distribution $q_r(d_i)$:** For each sample $i$ on ray $r$, compute the unnormalized target probability $q_r(d_i)$ based on the distance to the measured range $d_r^*$ [S1, unofficial][S2].
    *   Using the formulation from [S1, unofficial]:
        $$ q_r(d_i) \propto \Delta t_i \exp\left(-\frac{(t_i - d_r^*)^2}{2v_{s_i}^2}\right) $$
        where $\Delta t_i$ is the sample spacing and $v_{s_i}$ is the voxel size [S1, unofficial].
    *   Using the formulation from [S2]:
        $$ q_r(d_i) \propto \exp\left(-\frac{(t_i - D(r_i))^2}{2\hat{\sigma}^2}\right) $$
        where $D(r_i)$ is the ground truth depth and $\hat{\sigma}$ is a variance parameter [S2].
    *   *Note:* The sources provide slightly different normalizations and parameters ($v_{s_i}$ vs $\hat{\sigma}$) [S1, unofficial][S2]. [S1, unofficial] explicitly states the target sharpens as the map refines via $v_{s_i}$. [S2] uses a fixed variance $\hat{\sigma}$ and a kernel $\epsilon$. The standard DS-NeRF approach [S1, unofficial] is cited as the representative for indirect supervision [S2].
3.  **Normalize Target Distribution:** Normalize $q_r(d_i)$ such that $\sum_i q_r(d_i) = 1$ [S1, unofficial].
4.  **Compute KL Divergence:** Calculate the KL divergence between the target distribution $q_r$ and the rendered distribution $p_r$ (where $p_r(d_i) = w_i$) [S1, unofficial]:
    $$ D_{\text{KL}}(q_r \parallel p_r) = \sum_i q_r(d_i) \log \frac{q_r(d_i)}{p_r(d_i)} = \sum_i q_r(d_i) \log q_r(d_i) - \sum_i q_r(d_i) \log w_i $$
    Since $\sum_i q_r(d_i) \log q_r(d_i)$ is constant with respect to $\theta$, the loss simplifies to [S1, unofficial]:
    $$ \mathcal{L}_{\text{depth}} = - \sum_{r \in \mathcal{R}_{\text{LiDAR}}} \sum_i q_r(d_i) \log(w_i) $$
5.  **Aggregate:** Sum the KL divergence over all LiDAR rays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_kl_depth_loss(lidar_rays, network, get_voxel_size):
    """
    Computes the Indirect Depth Supervision (KL Loss).
    
    Args:
        lidar_rays: List of ray objects/dicts. Each must contain:
            'origin': (3,) array
            'direction': (3,) array
            'measured_range': float (d_r^*)
            'samples': list of floats t_i
        network: callable(points, directions) -> (N,) array of sigma
        get_voxel_size: callable(t_i) -> float v_{s_i}
        
    Returns:
        loss: float scalar
    """
    total_loss = 0.0
    for ray in lidar_rays:
        t_samples = ray['samples']
        N = len(t_samples)
        if N == 0:
            continue

        # 1. Query network for density sigma at sample points
        points = [ray['origin'] + t * ray['direction'] for t in t_samples]
        sigmas = network(points, ray['direction'])

        # 2. Compute rendering weights w_i
        delta_t = [t_samples[i+1] - t_samples[i] for i in range(N-1)] + [0.0]
        alphas = [1.0 - math.exp(-sigmas[i] * delta_t[i]) for i in range(N)]
        transmittances = [1.0]
        for i in range(N-1):
            transmittances.append(transmittances[-1] * (1.0 - alphas[i]))
        weights = [transmittances[i] * alphas[i] for i in range(N)]

        # 3. Construct target distribution q_r(d_i) using [S1, unofficial] formulation
        d_star = ray['measured_range']
        q_unnorm = []
        for i in range(N):
            v_s = get_voxel_size(t_samples[i])
            exponent = -((t_samples[i] - d_star) ** 2) / (2.0 * v_s ** 2)
            q_unnorm.append(delta_t[i] * math.exp(exponent))

        # 4. Normalize q_r(d_i) to sum to 1
        q_sum = sum(q_unnorm)
        q = [x / q_sum for x in q_unnorm]

        # 5. Compute KL Divergence term: - sum(q_i * log(w_i))
        eps = 1e-8
        loss_ray = 0.0
        for i in range(N):
            w_clamped = max(weights[i], eps)
            loss_ray -= q[i] * math.log(w_clamped)
        total_loss += loss_ray

    return total_loss
```

**Parameters with Typical Values:**
*   $v_{s_i}$: Size of the voxel containing sample $i$ [S1, unofficial]. Typical value: Not given in the sources.
*   $\hat{\sigma}$: Variance parameter controlling the spread of the target distribution [S2]. Typical value: Not given in the sources.
*   $\epsilon$: Kernel parameter/bound [S2]. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Zero Weights:** If $w_i = 0$, $\log(w_i)$ is undefined. Clamp weights with a small epsilon (e.g., $10^{-8}$) before taking the logarithm [G].
*   **Voxel Size Definition:** The definition of $v_{s_i}$ requires access to the underlying voxel grid structure [S1, unofficial]. If using a continuous coordinate network without explicit voxels, this parameter may need approximation or substitution with $\hat{\sigma}$ [S2].
*   **Distribution Normalization:** The target distribution $q_r$ must be normalized to sum to 1 [S1, unofficial].
*   **LiDAR Ray Availability:** This loss only applies to rays that have corresponding LiDAR measurements [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R)$, where $N$ is the number of samples per ray and $R$ is the number of LiDAR rays [G]. The computation involves forward passes for density, weight calculation, and a summation over samples [G].
*   **Memory Complexity:** $O(N \cdot R)$ to store intermediate weights and target distributions for all LiDAR rays during the backward pass [G].
*   **Strengths:** Enforces geometric consistency by aligning the entire depth distribution with the LiDAR measurement, rather than just the mean [S1, unofficial]. It is robust to noise in the LiDAR data due to the probabilistic nature of the KL divergence [S1, unofficial].
*   **Limitations:** Requires LiDAR data; cannot be used with image-only supervision [S1, unofficial]. The target distribution's sharpness depends on voxel size, which may require careful tuning as the map refines [S1, unofficial].
*   **When to Use:** When LiDAR data is available and geometric consistency is critical, such as in outdoor mapping or SLAM applications [S1, unofficial][S2].
*   **When Not to Use:** When only RGB images are available, or when computational resources are severely limited and the overhead of computing the target distribution is prohibitive [G].

## Background
*   **Origin:** The method was introduced in DS-NeRF [S1, unofficial][S2]. It treats rendering weights as a probability distribution and uses KL divergence to align it with LiDAR measurements [S1, unofficial].
*   **History:** It is part of the broader effort to integrate geometric priors into NeRF training [S2]. The URF loss from Urban-NeRF is another variant of indirect supervision, but it lacks an open-source implementation, making the KL loss the representative for this category [S2].
*   **Usage:** Commonly used in LiDAR-Visual SLAM and mapping systems where geometric accuracy is paramount [S1, unofficial].

## Sources
[S1] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
[S2] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
