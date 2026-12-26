# Volume Prior Initialization

Also called: Gradient-based Gaussian Initialization with Volume Prior

## Overview
Volume Prior Initialization initializes 3D Gaussian primitives by extracting gradients from a ground-truth volume $\mathbf{V}_{\text{gt}}$ and optimizing a voxelized representation against it [S1]. It sets itself apart from sibling methods by using a voxelizer-based strategy that extracts gradients directly from the ground-truth volume to guide initialization [S1].

## How it works
**Inputs:**
- Ground-truth volume $\mathbf{V}_{\text{gt}}$: A dense 3D voxel grid representing the target geometry [S1].
- Optimization hyperparameters: SSIM weight $\alpha_{\text{SSIM}}$ [S1].

**Outputs:**
- Initial Gaussian set $\Theta_0$: A set of Gaussians derived from gradients extracted from $\mathbf{V}_{\text{gt}}$ [S1].

**Data Structures:**
- $\mathbf{V}_{\text{gt}}$: 3D array of voxel values (e.g., density or intensity) [S1].
- $\mathbf{V}_r$: Voxelized representation of the current Gaussian set, used for loss evaluation [S1].
- Gaussian parameters: Position $\mu$, covariance $\Sigma$, opacity $\alpha$, color $c$ [G].

**Steps:**
1. **Gradient Extraction:** Compute spatial gradients from the ground-truth volume $\mathbf{V}_{\text{gt}}$ using a variant of gradient-based Gaussian initialization [S1].
2. **Gaussian Seeding:** Initialize the Gaussian set $\Theta_0$ based on the extracted gradients [S1].
3. **Voxelization:** During optimization, convert the current Gaussian representation into a voxel grid $\mathbf{V}_r$ [S1].
4. **Loss Evaluation:** Evaluate $\mathbf{V}_r$ against $\mathbf{V}_{\text{gt}}$ using L1 and 3D SSIM loss [S1]:
   $$
   \mathcal{L}_{\text{total}} = \mathcal{L}_1(\mathbf{V}_r, \mathbf{V}_{\text{gt}}) + \alpha_{\text{SSIM}} \mathcal{L}_{\text{SSIM}}(\mathbf{V}_r, \mathbf{V}_{\text{gt}})
   $$
5. **Optimization:** Update Gaussian parameters to minimize $\mathcal{L}_{\text{total}}$ in a loop [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_prior_initialization(V_gt, alpha_ssim, num_iterations, lr):
    # Step 1: Extract gradients from ground-truth volume
    grad_x = V_gt[1:, :, :] - V_gt[:-1, :, :]
    grad_y = V_gt[:, 1:, :] - V_gt[:, :-1, :]
    grad_z = V_gt[:, :, 1:] - V_gt[:, :, :-1]
    grad_magnitude = sqrt(grad_x**2 + grad_y**2 + grad_z**2)

    # Step 2: Initialize Gaussian set based on gradients
    threshold = percentile(grad_magnitude, 90)
    positions = [(i, j, k) for i, j, k in indices(grad_magnitude > threshold)]
    gaussians = []
    for p in positions:
        gaussians.append({'pos': p, 'cov': identity(3), 'opacity': 1.0, 'color': V_gt[p]})

    for step in range(num_iterations):
        # Step 3: Voxelize current Gaussian representation
        V_r = zeros_like(V_gt)
        for g in gaussians:
            # Standard 3D Gaussian projection onto voxel grid [G]
            V_r += project_gaussian_to_grid(g, shape(V_gt))

        # Step 4: Compute losses
        l1_loss = mean(abs(V_r - V_gt))
        ssim_loss = compute_ssim_3d(V_r, V_gt)
        total_loss = l1_loss + alpha_ssim * ssim_loss

        # Step 5: Optimize Gaussians
        for g in gaussians:
            g['pos'] -= lr * compute_gradient(total_loss, g['pos'])
            g['cov'] -= lr * compute_gradient(total_loss, g['cov'])

    return gaussians
```

**Parameters:**
- $\alpha_{\text{SSIM}}$: Weight for the 3D SSIM loss. Typical values are not specified in the sources [S1].

**Edge Cases and Pitfalls:**
- **Voxelization Cost:** The voxelization step can be computationally expensive due to the number of processed voxels, making a single optimization step slower than standard splatting approaches [S1].
- **Gradient Noise:** Noisy gradients in $\mathbf{V}_{\text{gt}}$ may lead to poor initial Gaussian placement. Smoothing or filtering may be required [G].

## Subtopics

### [Prior-Conditioned Parameterization (I)](21550-prior-conditioned-parameterization-i.md)
An initialization method that seeds anisotropic Gaussians by estimating local surface statistics from a dense prior, providing spatial support and rapid early convergence. It builds on Volume Prior Initialization by explicitly constructing disc-like covariance structures aligned to estimated normals.

## Operating characteristics
- **Time Complexity:** Slower per step than standard 3D Gaussian Splatting due to the voxelization overhead [S1].
- **Memory Complexity:** Requires storing the ground-truth volume $\mathbf{V}_{\text{gt}}$ and the voxelized representation $\mathbf{V}_r$ during optimization [S1].
- **Strengths:** Provides a direct, data-driven initialization strategy that is likely more effective than previous methods [S1].
- **Limitations:** Computationally intensive per step due to voxelization [S1].
- **When to Use:** Ideal for CT reconstruction and other volumetric imaging tasks where a high-quality ground-truth volume is available [S1].
- **When Not to Use:** Requires a ground-truth volume $\mathbf{V}_{\text{gt}}$ for gradient extraction, making it inapplicable to tasks without volumetric supervision [S1].

## Background
The method originates from CT reconstruction research, where it replaces heuristic initialization with a voxelizer-based strategy that extracts gradients directly from the ground-truth volume to guide Gaussian placement [S1].

## Sources
[S1] FaCT-GS: Fast and Scalable CT Reconstruction with Gaussian Splatting, https://doi.org/10.1007/978-3-032-37464-6_13, fetched 2026-10-26
