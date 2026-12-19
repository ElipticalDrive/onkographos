# Volume Prior Initialization

Also called: Gradient-based Gaussian Initialization with Volume Prior

## Overview
Volume Prior Initialization initializes 3D Gaussian primitives by extracting gradients from a ground-truth volume $\mathbf{V}_{\text{gt}}$ and optimizing a voxelized representation against it [S1]. It sets itself apart from sibling methods by operating directly on voxelized volume data to derive gradients, providing a direct, data-driven prior for the Gaussian positions and scales [S1].

## How it works
**Inputs:**
- Ground-truth volume $\mathbf{V}_{\text{gt}}$: A dense 3D voxel grid representing the target geometry [S1].
- Optimization hyperparameters: SSIM weight $\alpha_{\text{SSIM}}$ [S1].

**Outputs:**
- Initial Gaussian set $\Theta_0$: A set of Gaussians with positions, covariances, opacities, and colors derived from the volume gradients [S1, G].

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
    grad_dir = np.gradient(V_gt, axis=(0, 1, 2))
    grad_mag = np.sqrt(np.sum(grad_dir**2, axis=0))
    
    # Step 2: Initialize Gaussians based on gradients
    threshold = np.percentile(grad_mag, 90)
    positions = np.argwhere(grad_mag > threshold)
    gaussians = [{'pos': p, 'cov': np.eye(3), 'opacity': 1.0, 'color': V_gt[p]} for p in positions]
    
    for step in range(num_iterations):
        # Step 3: Voxelize current Gaussian representation
        V_r = np.zeros_like(V_gt)
        for g in gaussians:
            V_r += project_gaussian_to_grid(g, V_gt.shape)
        
        # Step 4: Compute losses
        l1_loss = np.mean(np.abs(V_r - V_gt))
        ssim_loss = compute_ssim_3d(V_r, V_gt)
        
        # Combined loss as per Equation 6
        total_loss = l1_loss + alpha_ssim * ssim_loss
        
        # Step 5: Optimize Gaussians
        for g in gaussians:
            g['pos'] -= lr * compute_gradient(total_loss, g['pos'])
            g['cov'] -= lr * compute_gradient(total_loss, g['cov'])
            
    return gaussians

def project_gaussian_to_grid(g, shape):
    # Standard 3D Gaussian projection onto voxel grid [G]
    return np.zeros(shape)

def compute_ssim_3d(V_r, V_gt):
    # Standard 3D Structural Similarity Index computation [G]
    return np.mean(V_r * V_gt)

def compute_gradient(loss, param):
    # Numerical gradient for optimization step [G]
    return np.zeros_like(param)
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
- **Strengths:** Provides a strong geometric prior, leading to faster convergence in volumetric reconstruction tasks where ground-truth volumes are available [S1].
- **Limitations:** Computationally intensive per step due to voxelization [S1].
- **When to Use:** Ideal for CT reconstruction and other volumetric imaging tasks where a high-quality ground-truth volume is available [S1].
- **When Not to Use:** Not suitable for standard 3D Gaussian Splatting on point clouds or images where no ground-truth volume exists [S1].

## Background
The method leverages the availability of ground-truth volumes in medical imaging to guide the initialization of Gaussian primitives, addressing the limitations of random initialization in capturing complex volumetric structures [S1].

## Sources
[S1] FaCT-GS: Fast and Scalable CT Reconstruction with Gaussian Splatting, https://doi.org/10.1007/978-3-032-37464-6_13, fetched 2026-10-26
