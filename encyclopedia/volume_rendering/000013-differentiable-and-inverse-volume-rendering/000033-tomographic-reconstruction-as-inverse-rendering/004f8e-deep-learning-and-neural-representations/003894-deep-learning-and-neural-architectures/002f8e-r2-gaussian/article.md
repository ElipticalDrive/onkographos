# R2-Gaussian

Also called: Rectified Radiative Gaussians, R²-Gaussian

## Overview
R2-Gaussian is a 3D Gaussian Splatting (3DGS)-based framework for sparse-view tomographic reconstruction that rectifies an integration bias inherent in standard 3DGS to enable accurate volume retrieval from X-ray projections [S3]. Unlike sibling methods that treat 3DGS solely as data augmentation for traditional algorithms (e.g., FDK) or replace rasterization with CT simulators, R2-Gaussian directly rasterizes X-ray projections and voxelize density volumes from Gaussians using a tailored radiative kernel [S3]. It sets itself apart by deriving new X-ray rendering functions that correct the covariance-related scaling factor overlooked in standard splatting, ensuring volumetric consistency across views [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse-view 2D X-ray projections (sinograms), initial Gaussian parameters (optional, often from FDK) [S3].
*   **Outputs:** Optimized 3D Gaussian parameters ($\mu_i, \Sigma_i, \rho_i$) representing the density field, and a reconstructed 3D volume $V_{pred}$ [S1, S3].

**Data Structures:**
Each Gaussian $i$ is parameterized by:
*   $\mu_i \in \mathbb{R}^3$: Mean position [S1, S3].
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (symmetric positive definite) [S1, S3].
*   $\rho_i \in \mathbb{R}_+$: Scaling coefficient representing central density/attenuation [S1, S3].

**Formulas:**
The radiative Gaussian kernel $G_{r2,i}$ acts as a local density field [S1, S3]:
$$G_{r2,i}(\mathbf{x}|\rho_i, \mu_i, \Sigma_i) = \rho_i \exp\left(-\frac{1}{2}(\mathbf{x} - \mu_i)^\top \Sigma_i^{-1}(\mathbf{x} - \mu_i)\right)$$
where $\mathbf{x}$ is a point in 3D space [S1, S3].

X-ray imaging follows the Beer-Lambert Law [S3]. The raw pixel value $I'(r)$ for a ray $r(t) = o + td$ with bounds $t_n, t_f$ and initial intensity $I_0$ is:
$$I'(r) = I_0 \exp\left(-\int_{t_n}^{t_f} \sigma(r(t)) dt\right)$$
Tomography transforms this to logarithmic space to linearize the line integral of the isotropic density/attenuation coefficient $\sigma(x)$:
$$I(r) = \log I_0 - \log I'(r) = \int_{t_n}^{t_f} \sigma(r(t)) dt$$
Here, $\sigma(x)$ is approximated by the sum of Gaussian kernels [S3].

**Rectification of Integration Bias:**
Standard 3DGS splatting overlooks a covariance-related scaling factor when mapping 3D Gaussians to 2D, leading to integration bias [S3]. R2-Gaussian rectifies this by deriving new X-ray rendering functions [S3]. For 2D projection at pixel $\mathbf{u}$, the intensity is approximated as:
$$I_{\text{proj}}(\mathbf{u}) \approx \sum_i \rho_i G_i^{2D}(\mathbf{u})$$
where $G_i^{2D}$ is the 2D Gaussian resulting from the rectified projection of the 3D kernel [S1]. This correction ensures that the rendered projections are consistent with the underlying 3D density [S3].

**Voxelization:**
To extract the 3D volume and enable regularization, a CUDA-based differentiable voxelizer is used [S3]. The target space is partitioned into $8 \times 8 \times 8$ 3D tiles [S1]. For each tile, Gaussians whose 99% confidence ellipsoids intersect the tile are selected [S1]. The voxel density $V_{pred}(\mathbf{x})$ at location $\mathbf{x}$ is computed as:
$$V_{pred}(\mathbf{x}) = \sum_i \rho_i G_i(\mathbf{x}|\mu_i, \Sigma_i)$$
where the sum is over selected Gaussians [S1].

**Optimization:**
Gaussian parameters ($\mu_i, \Sigma_i, \rho_i$) are optimized using photometric losses derived from X-ray projections [S3]. The total loss function is:
$$\mathcal{L}_{r2g} = \mathcal{L}_{l1}(I_{\text{proj}}, I_{\text{gt}}) + \lambda_{\text{dssim}}\mathcal{L}_{\text{dssim}}(I_{\text{proj}}, I_{\text{gt}}) + \lambda_{\text{tv}}\mathcal{L}_{\text{tv}}(V_{\text{tv}})$$
where:
*   $\mathcal{L}_{l1}$ is the L1 loss between projected and ground truth images [S1].
*   $\mathcal{L}_{\text{dssim}} = (1 - \text{SSIM})/2$ is the D-SSIM loss [S1].
*   $\mathcal{L}_{\text{tv}}$ is the Total Variation loss on the estimated volume $V_{tv}$ to impose spatial smoothing [S1].
*   $\lambda_{\text{dssim}}$ and $\lambda_{\text{tv}}$ are weighting coefficients [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def r2_gaussian_reconstruction(projections, initial_gaussians=None, max_iterations=30000):
    # 1. Initialization
    if initial_gaussians is None:
        # Initialize Gaussian parameters using the analytical FDK method [S3]
        gaussians = initialize_gaussians_fdk(projections)
    else:
        gaussians = initial_gaussians

    for iteration in range(max_iterations):
        total_loss = 0.0
        gradients = {k: torch.zeros_like(v) for k, v in gaussians.items()}

        # 2a. Forward Projection (Rectified Rasterization)
        for view_idx, gt_proj in enumerate(projections):
            # Rectify 3D Gaussians to 2D Gaussians correcting integration bias [S3]
            # Derive new X-ray rendering functions by applying local affine approximation
            # and correcting the covariance-related scaling factor [S3]
            proj_2d_gaussians = rectify_3d_to_2d_gaussians(gaussians, view_idx)

            # Render projection by summing 2D Gaussians: I_proj(u) approx sum_i rho_i * G_i^2D(u) [S1]
            rendered_proj = render_rectified_projection(proj_2d_gaussians)

            # Compute photometric losses [S1]
            l1_loss = torch.nn.functional.l1_loss(rendered_proj, gt_proj)
            dssim_loss = compute_dssim_loss(rendered_proj, gt_proj)

            total_loss += l1_loss + dssim_loss

        # 2b. Voxelization and Regularization
        # Partition space into 8x8x8 tiles [S1]
        # Select Gaussians intersecting tiles (99% confidence ellipsoid) [S1]
        # Compute voxel density V_pred(x) = sum rho_i * G_i(x) [S1]
        voxel_volume = differentiable_voxelize(gaussians)

        # Compute TV loss on volume for spatial smoothing [S1]
        tv_loss = compute_tv_loss(voxel_volume)
        total_loss += tv_loss

        # 2c. Backpropagation and Update
        # Optimize parameters using photometric losses [S3]
        grads = torch.autograd.grad(total_loss, list(gaussians.values()))
        update_gaussians(gaussians, grads)

    return gaussians

def initialize_gaussians_fdk(projections):
    # Initialize using analytical FDK method [S3]
    return {}

def rectify_3d_to_2d_gaussians(gaussians, view_idx):
    # Apply local affine approximation to map 3D Gaussians to 2D detector plane
    # Correct covariance-related scaling factor to remove integration bias [S3]
    return {}

def render_rectified_projection(proj_2d_gaussians):
    # Sum 2D Gaussians weighted by rho_i
    return torch.zeros_like(proj_2d_gaussians[0])

def compute_dssim_loss(rendered, gt):
    # D-SSIM loss: (1 - SSIM) / 2 [S1]
    return 0.0

def compute_tv_loss(volume):
    # Total Variation loss for spatial smoothing [S1]
    return 0.0

def differentiable_voxelize(gaussians):
    # CUDA-based differentiable voxelizer extracting 3D volumes from Gaussians [S3]
    return torch.zeros(8, 8, 8)

def update_gaussians(gaussians, grads):
    # Standard gradient-based parameter update [G]
    pass
```

**Parameters:**
*   Tile size: $8 \times 8 \times 8$ [S1].
*   Selection threshold: 99% confidence ellipsoid intersection [S1].
*   $\lambda_{\text{dssim}}, \lambda_{\text{tv}}$: Weighting coefficients (values not given in sources) [S1].

**Edge Cases and Pitfalls:**
*   **Integration Bias:** Standard 3DGS formulation overlooks a covariance-related scaling factor when splatting, leading to inconsistent volumetric properties queried from different views [S3]. R2-Gaussian specifically addresses this [S3].
*   **Sparse Views:** The method is designed for sparse-view tomography [S3].
*   **Precision:** The rectification requires precise derivation of the 2D Gaussian from the 3D kernel to avoid artifacts [S3].

## Subtopics

### Tomography Application of Volumetrically Consistent Rasterizer
A tomography reconstruction setup that uses the volumetrically consistent rasterizer to recover the underlying 3D density field $\sigma(\mathbf{x})$ from 2D images, requiring no changes to the alpha computation process [S4]. Unlike R2-Gaussian which rectifies the rasterizer by refactoring the projection, this approach normalizes Gaussians to remove integration bias while still incurring the affine approximation in 3DGS [S4]. It provides a more accurate forward rendering model for tomography, producing fewer points compared to R2-Gaussian while maintaining accuracy [S4].

## Operating characteristics
*   **Time Complexity:** R2-Gaussian is significantly faster than NeRF-based solutions [S3]. It converges to optimal results in 15 minutes (30k iterations) [S3].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On the IntraTomo dataset, R2-Gaussian achieves 34.56 dB PSNR in 3 minutes (10k iterations) and 35.01 dB in 10 minutes (30k iterations) [S3]. It outperforms IntraTomo (33.19 dB, 138 min), NAF (33.99 dB, 32 min), and SAX-NeRF (34.45 dB, 792 min) [S3].
*   **Scaling:** It is 12x faster than the most efficient NeRF-based solution (NAF) [S3].
*   **Strengths:** High reconstruction quality, fast convergence, direct extraction of 3D density volumes, efficient rasterization [S3].
*   **Limitations:** Relies on the accuracy of the rectified rasterization; performance depends on the quality of initial parameters (e.g., FDK) [S3].
*   **When to use:** Sparse-view tomographic reconstruction where speed and accuracy are critical, and direct 3D volume extraction is needed [S3].
*   **When not to use:** Dense-view tomography where traditional methods might be sufficient, or when view-dependent color rendering is required (R2-Gaussian is for X-ray/density) [S3].

## Background
R2-Gaussian (Rectified Radiative Gaussians) was introduced by Zha et al. in 2024 as the first 3DGS-based framework for sparse-view tomographic reconstruction [S3]. It addresses the under-explored potential of 3DGS in volumetric reconstruction tasks like X-ray CT [S3]. The method was developed to overcome the integration bias in standard 3DGS and the inefficiency of existing Gaussian-based X-ray methods that rely on traditional reconstruction algorithms [S3]. It builds on the principles of 3DGS [23] but adapts them to the physics of X-ray imaging (Beer-Lambert Law) [S3].

## Sources
[S1] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
[S2] Radioactive 3D Gaussian Ray Tracing for Tomographic Reconstruction, https://arxiv.org/abs/2602.01057v1, fetched 2026-10-26 (unofficial)
[S3] R$^2$-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction, https://arxiv.org/abs/2405.20693v2, fetched 2026-10-26
[S4] Volumetrically Consistent 3D Gaussian Rasterization, https://arxiv.org/abs/2412.03378v3, fetched 2026-10-26
