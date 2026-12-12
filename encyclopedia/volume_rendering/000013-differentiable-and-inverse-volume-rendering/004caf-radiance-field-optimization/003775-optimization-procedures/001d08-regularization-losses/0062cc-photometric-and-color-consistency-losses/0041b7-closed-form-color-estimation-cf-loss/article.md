# Closed-Form Color Estimation (CF) Loss

Also called: Closed-form photometric loss, closed-form color estimation method

## Overview
Closed-Form Color Estimation (CF) Loss is a regularization term added to the training loss of explicit radiance fields to reduce shape-radiance ambiguity by comparing rendered pixels from an estimated closed-form color field against ground truth images [S1]. It breaks the entanglement of density and color fields by estimating the color field given a fixed density field and posed training images, then using the photometric error of this estimated field to supervise the density field [S1]. Unlike distortion loss, which is not aware of specific geometry, CF loss is sensitive to specific geometric errors and can distinguish objects from background (e.g., wire vs. background) where distortion loss fails [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\mathbf{F}_{v\sigma}$: The trained density field (voxel grid) [S1].
    *   $\mathcal{I}$: A set of $K$ posed training images (source cameras) [S1].
    *   $\mathcal{R}_{cf}$: A mini-batch of rays $r$ sampled from the training images [S1].
    *   $\lambda$: Weight factor for the loss [S1].
*   **Outputs:**
    *   $L_{cf}$: The scalar closed-form photometric loss value [S1].
    *   $\hat{\mathbf{F}}_{vc}$: The estimated closed-form color field (intermediate) [S1].

**Data Structures:**
*   **Voxel Grid:** The 3D space is divided into a voxel grid [S1]. Each voxel $v$ stores:
    *   Density $\sigma_v$ (from $\mathbf{F}_{v\sigma}$) [S1].
    *   Color coefficients $\mathbf{c}_v$: Represented as Spherical Harmonic (SH) coefficients [S1]. The SH degree is set to 2, resulting in $3 \times (2+1)^2 = 27$ coefficients per voxel [S1].
*   **Ray Batch:** A list of rays $r \in \mathcal{R}_{cf}$, each defined by origin and direction [S1].

**Parameters:**
*   $\lambda$: Scales the CF loss in the total training loss [S1].
    *   Plenoxels: DTU=10, NeRF synthetic=0.1, LLFF=0.5 [S1].
    *   DVGO: DTU coarse=1/fine=0.1, NeRF synthetic coarse=2/fine=0.1, LLFF=0.1 [S1].
*   $|\mathcal{R}_{cf}|$: Number of rays for CF loss calculation [S1].
    *   Plenoxels: 25 [S1].
    *   DVGO: 10 [S1].
*   $B$: Batch size (number of rays per training step) [S1]. Typical values: 10, 25 [S1].
*   $K$: Number of source cameras [S1]. Typical values: 44 or 58 for DTU, 100 for NeRF synthetic, 17 to 54 for LLFF [S1].
*   $N$: Order of voxels intersected by a single ray [S1].

**Step-by-Step Method:**

1.  **Ray Sampling:** For each training step, sample a batch of $B$ rays $\mathcal{R}_{cf}$ from the training images [S1]. A uniform probability distribution $p_d(d)$ of directions is applied, meaning $p_d(d) \equiv \frac{1}{4\pi}$ is a constant value [S1].
2.  **Voxel Identification:** Identify the set of voxels $\mathcal{V}_{intersected}$ intersected by the rays in $\mathcal{R}_{cf}$ [S1]. Let $M$ be the number of such voxels [S1]. In theory, $M \approx B \times N$ [S1].
3.  **Closed-Form Color Estimation:** For each voxel $v \in \mathcal{V}_{intersected}$, estimate its color $\hat{\mathbf{F}}_{vc}(v)$ given the fixed density field $\mathbf{F}_{v\sigma}$ and the training images [S1].
    *   The color is represented using SH basis functions [S1].
    *   The estimation solves a linear system derived from the volume rendering equation, treating the color coefficients as unknowns while keeping density fixed [S1].
    *   To handle occlusion and non-uniformly distributed views, a bias reduction scheme is used [S1]. Specifically, for a ray $r$ passing through voxel $v$, the contribution from other voxels is accounted for [S1]. The scheme uses a modified index $\tilde{m}$: $\tilde{m} = m$ if $i = \ell$, else $\tilde{m} = i$ (where $i$ is the index along the ray and $\ell$ is the current voxel index), to reduce estimation biases [S1].
    *   The closed-form pixel color $C_{cf}(r)$ for a ray $r$ is then rendered using the estimated color field $\hat{\mathbf{F}}_{vc}$ and the original density field $\mathbf{F}_{v\sigma}$ following the standard volume rendering equation (Eq. 1 in [S1]):
        $$ C_{cf}(r) = \sum_{i=0}^{N} T_i \cdot (1 - e^{-\sigma_i \delta_i}) \cdot \mathbf{c}_i $$
        where $T_i = e^{-\sum_{j=0}^{i-1} \sigma_j \delta_j}$ is the accumulated transmittance, $\sigma_i$ is the density, $\delta_i$ is the segment length, and $\mathbf{c}_i$ is the estimated color of the $i$-th voxel along the ray [S1].
4.  **Loss Calculation:** Calculate the photometric loss between the ground truth pixel color $C(r)$ and the closed-form rendered color $C_{cf}(r)$ for all rays in the batch:
    $$ L_{cf} = \frac{1}{|\mathcal{R}_{cf}|} \sum_{r \in \mathcal{R}_{cf}} ||C(r) - C_{cf}(r)||_2^2 $$
    where $||\cdot||_2$ denotes the L2 norm [S1].
5.  **Regularization:** Add the weighted loss to the total training loss:
    $$ L_{total} = L_{original} + \lambda L_{cf} $$
    During back-propagation, the CF loss guides the optimization of the density field $\mathbf{F}_{v\sigma}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_cf_loss(density_field, color_field_coeffs, rays, ground_truth_colors, lambda_weight, sh_degree=2):
    intersected_voxels = set()
    for ray in rays:
        intersected_voxels.update(ray.intersected_voxel_indices)
    estimated_color_field = estimate_closed_form_color_field(density_field, intersected_voxels, rays, sh_degree)
    closed_form_rendered_colors = []
    for ray in rays:
        rendered_color = render_ray_with_field(ray, density_field, estimated_color_field)
        closed_form_rendered_colors.append(rendered_color)
    closed_form_rendered_colors = np.array(closed_form_rendered_colors)
    diff = ground_truth_colors - closed_form_rendered_colors
    l2_loss = np.mean(np.sum(diff**2, axis=1))
    cf_loss = lambda_weight * l2_loss
    return cf_loss

def estimate_closed_form_color_field(density_field, voxel_indices, rays, sh_degree):
    num_voxels = len(voxel_indices)
    num_coeffs = 3 * (sh_degree + 1)**2
    estimated_coeffs = np.zeros((num_voxels, num_coeffs))
    for i, v_idx in enumerate(voxel_indices):
        A, b = build_linear_system_for_voxel(v_idx, density_field, rays, sh_degree)
        coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        estimated_coeffs[i] = coeffs
    return estimated_coeffs

def build_linear_system_for_voxel(v_idx, density_field, rays, sh_degree):
    num_cameras = len(rays)
    num_coeffs = 3 * (sh_degree + 1)**2
    A = np.zeros((num_cameras, num_coeffs))
    b = np.zeros((num_cameras, 3))
    for k, ray in enumerate(rays):
        transmittance = 1.0
        for seg in ray.segments:
            if seg.voxel_idx == v_idx:
                break
            sigma = density_field[seg.voxel_idx]
            delta = seg.depth_end - seg.depth_start
            transmittance *= np.exp(-sigma * delta)
        sh_basis = compute_sh_basis(ray.direction, sh_degree)
        reduction_factor = 1.0
        for c in range(num_coeffs):
            A[k, c] = transmittance * sh_basis[c] * reduction_factor
        b[k] = transmittance * ground_truth_colors[k] * reduction_factor
    return A, b

def compute_sh_basis(direction, sh_degree):
    # Standard spherical harmonic basis evaluation for direction vector [G]
    return np.zeros(3 * (sh_degree + 1)**2)

def render_ray_with_field(ray, density_field, color_field):
    total_transmittance = 1.0
    accumulated_color = np.zeros(3)
    for seg in ray.segments:
        sigma = density_field[seg.voxel_idx]
        delta = seg.depth_end - seg.depth_start
        transmittance_factor = 1.0 - np.exp(-sigma * delta)
        color = color_field[seg.voxel_idx]
        accumulated_color += total_transmittance * transmittance_factor * color
        total_transmittance *= (1.0 - transmittance_factor)
    return accumulated_color
```

**Edge Cases and Pitfalls:**
*   **CUDA Thread Limits:** High computational overhead if excessive threads are used due to hardware limits on maximum CUDA threads, preventing guaranteed parallel execution [S1].
*   **Reflective Objects:** The closed-form color field has difficulties perfectly recovering highly reflective objects, resulting in less reflective surfaces compared to ground truth [S1].
*   **Bias:** Non-uniformly distributed views can cause estimation biases [S1]. The bias reduction scheme ($\tilde{m}$) effectively reduces estimation biases [S1].

## Operating characteristics
*   **Time Complexity:** The total number of voxels involved is of order $M = BN$ [S1]. To estimate the color of a voxel, density values along the ray from the voxel to $K$ source cameras need to be calculated [S1]. The total computation is of order $KM N^2 = KBN^2$ in a naive implementation [S1]. However, with CUDA parallelization (one block per voxel, one thread per camera), the overhead is reduced to order $N$ in theory [S1].
*   **Memory Complexity:** Requires storing the density field, the color field (27 SH coefficients per voxel), and intermediate buffers for the linear system solving [S1].
*   **Measured Performance:**
    *   DTU scan 24: DVGO PSNR 27.78, IMRC 17.45 [S1]. DVGO + CF loss PSNR 28.64, IMRC 18.53 [S1].
    *   Mic scene (NeRF synthetic): DVGO PSNR 28.41, IMRC 8.09 [S1]. DVGO + CF loss PSNR 34.01, IMRC 19.83 [S1].
    *   Training time for 9 epochs on DTU: ~24 minutes for batch size 10, ~32 minutes for batch size 25 [S1].
*   **Strengths:** Complements distortion loss; more effective at correcting specific geometric errors like floaters and distinguishing objects from background [S1].
*   **Limitations:** Struggles with highly reflective objects; computational cost can be high if batch size is large due to CUDA thread limits [S1].
*   **When to use:** Explicit NeRFs (Plenoxels, DVGO) where shape-radiance ambiguity is a concern and geometric accuracy is prioritized [S1].

## Background
*   **Origin:** Proposed in "Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method" [S1].
*   **History:** Developed to address the shape-radiance ambiguity problem in NeRFs, where wrong geometry can be learned and poor novel-views rendered even with simple backgrounds and abundant training images [S1].
*   **Usage:** Applied to explicit NeRFs such as Plenoxels and DVGO [S1].

## Sources
[S1] Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method, https://doi.org/10.52202/075280-2570, fetched 2026-10-26
