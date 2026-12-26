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
    *   Density $\sigma_v$ from the trained field $\mathbf{F}_{v\sigma}$ [S1].
    *   Color coefficients $\mathbf{c}_v$: Represented as Spherical Harmonic (SH) coefficients with degree 2, yielding $3 \times (2+1)^2 = 27$ coefficients per voxel [S1].
*   **Ray Batch:** A list of rays $r \in \mathcal{R}_{cf}$, each containing segment intersections with voxel indices, camera IDs, and directions [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each training step, sample a batch of $B$ rays $\mathcal{R}_{cf}$ from the training images [S1]. A uniform probability distribution $p_d(d)$ of directions is applied, meaning $p_d(d) \equiv \frac{1}{4\pi}$ is a constant value [S1].
2.  **Voxel Identification:** Identify the set of voxels intersected by the rays in $\mathcal{R}_{cf}$ [S1]. The total number of voxels involved is $M = BN$, where $N$ is the order of voxels intersected by a single ray [S1].
3.  **Closed-Form Color Estimation:** For each intersected voxel $v$, estimate its color $\hat{\mathbf{F}}_{vc}(v)$ given the fixed density field $\mathbf{F}_{v\sigma}$ and the training images $\mathcal{I}$ [S1]. The method recovers the color field by handling occlusion and non-uniformly distributed views, applying a bias reduction scheme where $\tilde{m} = m$ if $i = \ell$, else $\tilde{m} = i$, to reduce estimation biases [S1].
4.  **Closed-Form Rendering:** Render a closed-form pixel $C_{cf}(r)$ for each ray $r$ using the estimated color field $\hat{\mathbf{F}}_{vc}$ and the original density field $\mathbf{F}_{v\sigma}$ following the standard volume rendering equation [S1].
5.  **Loss Calculation:** Calculate the photometric loss between the ground truth pixel color $C(r)$ and the closed-form rendered color $C_{cf}(r)$ for all rays in the batch [S1].
6.  **Regularization:** Add the weighted loss $\lambda L_{cf}$ to the total training loss [S1]. During back-propagation, the CF loss guides the optimization of the density field $\mathbf{F}_{v\sigma}$ [S1].

**Formulas:**
*   Closed-form photometric loss:
    $$ L_{cf} = \frac{1}{|\mathcal{R}_{cf}|} \sum_{r \in \mathcal{R}_{cf}} ||C(r) - C_{cf}(r)||_2^2 $$
    where $||\cdot||_2$ denotes the L2 norm, $C(r)$ is the ground truth pixel color, and $C_{cf}(r)$ is the closed-form rendered color [S1].
*   Total training loss:
    $$ L_{total} = L_{original} + \lambda L_{cf} $$
    where $\lambda$ scales the CF loss in the total training loss [S1].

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

**Edge Cases and Pitfalls:**
*   **CUDA Thread Limits:** High computational overhead if excessive threads are used due to hardware limits on maximum CUDA threads, preventing guaranteed parallel execution [S1].
*   **Reflective Objects:** The closed-form color field has difficulties perfectly recovering highly reflective objects, resulting in less reflective surfaces compared to ground truth [S1].
*   **Bias:** Non-uniformly distributed views can cause estimation biases [S1].

**Pseudocode:**
```python
import numpy as np

def compute_cf_loss(density_field, rays, ground_truth_colors, lambda_weight, sh_degree=2):
    # 1. Identify voxels intersected by the ray batch
    intersected_voxels = set()
    for ray in rays:
        intersected_voxels.update(ray.intersected_voxel_indices)
        
    # 2. Estimate closed-form color field for intersected voxels
    estimated_color_field = {}
    for v_idx in intersected_voxels:
        A, b = build_linear_system(v_idx, density_field, rays, ground_truth_colors, sh_degree)
        coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        estimated_color_field[v_idx] = coeffs
        
    # 3. Render closed-form colors and compute photometric loss
    losses = []
    for ray in rays:
        cf_color = np.zeros(3)
        accumulated_transmittance = 1.0
        for seg in ray.segments:
            sigma = density_field[seg.voxel_idx]
            delta = seg.depth_end - seg.depth_start
            transmittance_factor = 1.0 - np.exp(-sigma * delta)
            color = estimated_color_field.get(seg.voxel_idx, np.zeros(3))
            cf_color += accumulated_transmittance * transmittance_factor * color
            accumulated_transmittance *= (1.0 - transmittance_factor)
        losses.append(np.sum((ground_truth_colors[ray.camera_id] - cf_color)**2))
        
    l2_loss = np.mean(losses)
    return lambda_weight * l2_loss

def build_linear_system(v_idx, density_field, rays, ground_truth_colors, sh_degree):
    # Solves for voxel color coefficients given fixed density and posed cameras
    # Each camera ray passing through the voxel provides one linear equation
    A = []
    b = []
    for ray in rays:
        if v_idx not in ray.intersected_voxel_indices:
            continue
        # Compute transmittance from camera to the target voxel
        transmittance = 1.0
        for seg in ray.segments:
            if seg.voxel_idx == v_idx:
                break
            sigma = density_field[seg.voxel_idx]
            delta = seg.depth_end - seg.depth_start
            transmittance *= np.exp(-sigma * delta)
        # Bias reduction scheme: m_tilde = m if i == l else i [S1]
        reduction_factor = 1.0 
        sh_basis = compute_sh_basis(ray.direction, sh_degree)
        num_coeffs = 3 * (sh_degree + 1)**2
        row = [transmittance * sh_basis[c] * reduction_factor for c in range(num_coeffs)]
        A.append(row)
        b.append(transmittance * ground_truth_colors[ray.camera_id] * reduction_factor)
    return np.array(A), np.array(b)

def compute_sh_basis(direction, sh_degree):
    # Standard spherical harmonic basis evaluation for direction vector [G]
    x, y, z = direction
    num_coeffs = 3 * (sh_degree + 1)**2
    basis = np.zeros(num_coeffs)
    # SH degree 0
    basis[0] = 0.282095
    # SH degree 1
    if sh_degree >= 1:
        basis[1] = 0.488603 * y
        basis[2] = 0.488603 * z
        basis[3] = 0.488603 * x
    # SH degree 2
    if sh_degree >= 2:
        basis[4] = 1.092548 * x * y
        basis[5] = 1.092548 * y * z
        basis[6] = 0.315392 * (3 * z**2 - 1)
        basis[7] = 1.092548 * x * z
        basis[8] = 0.546274 * (x**2 - y**2)
    return basis
```

## Operating characteristics
*   **Time Complexity:** The total number of voxels involved is of order $M = BN$ [S1]. To estimate the color of a voxel, density values along the ray from the voxel to $K$ source cameras need to be calculated [S1]. The total computation is of order $KBN^2$ in a naive implementation [S1]. However, with CUDA parallelization (one block per voxel, one thread per camera), the overhead is reduced to order $N$ in theory [S1].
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
