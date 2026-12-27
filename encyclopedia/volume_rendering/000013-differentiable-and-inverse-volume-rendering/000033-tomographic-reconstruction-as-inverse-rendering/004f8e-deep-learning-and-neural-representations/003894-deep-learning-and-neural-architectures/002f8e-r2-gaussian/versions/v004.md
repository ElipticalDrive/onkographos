# R2-Gaussian

Also called: Rectified Radiative Gaussians, R²-Gaussian

## Overview
R2-Gaussian is a 3D Gaussian Splatting (3DGS)-based framework for sparse-view tomographic reconstruction that rectifies an integration bias inherent in standard 3DGS to enable accurate volume retrieval from X-ray projections [S3]. It differs from sibling methods like [Deep Image Prior Reconstruction](1221-deep-image-prior-reconstruction.md) and [End-to-End Reconstruction Model Architecture](7504-end-to-end-reconstruction-model-architecture.md) by explicitly modeling the density field as a sum of radiative Gaussians and correcting the covariance scaling factor during rasterization, whereas other approaches either treat 3DGS as data augmentation for traditional algorithms (e.g., X-Gaussian) or replace efficient rasterization with CT simulators [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 2D X-ray projections (sinograms) $I_{gt}$ at various angles [S1, S3].
*   **Outputs:** A 3D density volume $V_{pred}$ and optimized Gaussian parameters [S1, S3].

**Data Structures:**
Each Gaussian primitive $i$ is parameterized by:
*   $\mu_i \in \mathbb{R}^3$: Mean position (center) [S1, S3].
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (shape/orientation) [S1, S3].
*   $\rho_i \in \mathbb{R}_+$: Scaling coefficient representing central density/attenuation [S1, S3].

**Step 1: Initialization**
Initialize Gaussian parameters ($\mu_i, \Sigma_i, \rho_i$) using the analytical Filtered Back Projection (FBP) method, specifically the Feldkamp-Davis-Kress (FDK) algorithm [S3].

**Step 2: Radiative Gaussian Kernel Definition**
Represent the density field using a radiative Gaussian kernel $G_{r2,i}$ [S1, S3]:
$$
G_{r2,i}(\mathbf{x}|\rho_i, \mu_i, \Sigma_i) = \rho_i \exp\left(-\frac{1}{2}(\mathbf{x} - \mu_i)^\top \Sigma_i^{-1}(\mathbf{x} - \mu_i)\right)
$$
where $\mathbf{x}$ is the 3D position, $\rho_i$ is the density scaling, $\mu_i$ is the mean, and $\Sigma_i$ is the covariance [S1, S3].

**Step 3: X-ray Projection (Rasterization)**
X-ray imaging follows the Beer-Lambert Law [S3]. The raw pixel value $I'(r)$ for a ray $r(t) = o + td$ with bounds $t_n, t_f$ is:
$$
I'(r) = I_0 \exp\left(-\int_{t_n}^{t_f} \sigma(r(t)) dt\right)
$$
Tomography transforms this to logarithmic space to linearize the line integral of the isotropic density $\sigma(\mathbf{x})$ [S3]:
$$
I(r) = \log I_0 - \log I'(r) = \int_{t_n}^{t_f} \sigma(r(t)) dt
$$
Standard 3DGS rasterization uses a local affine approximation to map 3D Gaussians to 2D Gaussians on the detector [S2, unofficial]. However, this overlooks a covariance-related scaling factor, causing an integration bias [S3]. R2-Gaussian rectifies this by deriving new X-ray rendering functions that correct the integration bias, ensuring the projected intensity $I_{proj}$ accurately reflects the line integral of the density field [S3]. The projected intensity at pixel $\mathbf{u}$ is approximated as:
$$
I_{proj}(\mathbf{u}) \approx \sum_i \rho_i G_i^{2D}(\mathbf{u})
$$
where $G_i^{2D}$ is the rectified 2D Gaussian projection [S1].

**Step 4: Differentiable Voxelization**
To enable voxel-based regularization and direct volume extraction, a CUDA-based differentiable voxelizer is used [S3].
1. Partition the target 3D space into $8 \times 8 \times 8$ 3D tiles [S1].
2. For each tile, select Gaussians whose 99% confidence ellipsoids intersect the tile [S1].
3. Compute the voxel density $V_{pred}(\mathbf{x})$ at location $\mathbf{x}$ as the sum of the Gaussian kernels:
$$
V_{pred}(\mathbf{x}) = \sum_i \rho_i G_i(\mathbf{x}|\mu_i, \Sigma_i)
$$
[S1]

**Step 5: Optimization**
Optimize Gaussian parameters ($\mu_i, \Sigma_i, \rho_i$) by minimizing the total loss $\mathcal{L}_{r2g}$ [S1, S3]:
$$
\mathcal{L}_{r2g} = \mathcal{L}_{l1}(I_{proj}, I_{gt}) + \lambda_{dssim}\mathcal{L}_{dssim}(I_{proj}, I_{gt}) + \lambda_{tv}\mathcal{L}_{tv}(V_{tv})
$$
where $\mathcal{L}_{l1}$ is the L1 loss between projected and ground truth images [S1], $\mathcal{L}_{dssim} = (1 - \text{SSIM})/2$ is the D-SSIM loss [S1], $\mathcal{L}_{tv}$ is the Total Variation (TV) loss applied to the estimated volume $V_{tv}$ to impose spatial smoothing [S1], and $\lambda_{dssim}$ and $\lambda_{tv}$ are weighting coefficients [S1].

**Parameters:**
*   Tile size for voxelization: $8 \times 8 \times 8$ 3D tiles [S1].
*   Selection threshold for voxelization: Gaussians whose 99% confidence ellipsoids intersect the tile [S1].
*   Loss weighting coefficients $\lambda_{dssim}$ and $\lambda_{tv}$: Not given in the sources.

**Edge cases and pitfalls:**
*   **Integration Bias:** Standard 3DGS splatting ignores a covariance-related scaling factor when mapping 3D to 2D Gaussians, leading to inconsistent volumetric properties and inaccurate density retrieval [S3].
*   **View Independence:** Unlike natural images, X-ray projections are view-independent line integrals; methods relying on view-dependent color or opacity (standard 3DGS) must be adapted [S1].
*   **Affine Approximation Degradation:** The local affine approximation used in the rasterization can degrade reconstruction quantitative accuracy and complicate the incorporation of nonlinear geometric corrections [S2, unofficial].

## Subtopics

### Tomography Application of Volumetrically Consistent Rasterizer
A tomography reconstruction setup that uses the volumetrically consistent rasterizer to recover the underlying 3D density field $\sigma(\mathbf{x})$ from 2D images [S4]. Unlike R2-Gaussian, which removes the integration bias from the alpha computation process by normalizing Gaussians but still incurs the affine approximation in 3DGS [S4], this approach requires no changes to the alpha computation process and avoids the affine approximation entirely [S4]. It provides a more accurate forward rendering model for tomography, producing fewer points than R2-Gaussian while maintaining accuracy [S4].

## Operating characteristics
*   **Time Complexity:** R2-Gaussian converges to optimal results in approximately 15 minutes (30k iterations), which is 12x faster than the most efficient NeRF-based solution (NAF) [S3].
*   **Memory Complexity:** Not given in the sources [S3].
*   **Measured Performance:** On the IntraTomo dataset, R2-Gaussian achieves 34.56 dB PSNR in 3 minutes (10k iterations) and 35.01 dB in 10 minutes (30k iterations) [S3]. This outperforms IntraTomo (33.19 dB, 138 min), NAF (33.99 dB, 32 min), and SAX-NeRF (34.45 dB, 792 min) [S3].
*   **Strengths:** High reconstruction quality, significant speedup over NeRF-based methods, direct extraction of 3D density volumes from Gaussians, and efficient rasterization [S3].
*   **Limitations:** The affine approximation in the underlying 3DGS rasterizer can degrade reconstruction quantitative accuracy and complicate the incorporation of nonlinear geometric corrections [S2, unofficial].
*   **When to use:** Sparse-view tomographic reconstruction where speed and accuracy are critical, and direct 3D volume extraction is required [S3].
*   **When not to use:** When high-fidelity nonlinear geometric corrections are needed, or when view-dependent effects are present (not applicable to X-ray) [S2, unofficial][S3].

## Background
R2-Gaussian (Rectified Radiative Gaussians) was introduced by Zha et al. in 2024 as the first 3DGS-based framework for sparse-view tomographic reconstruction [S3]. It addresses the under-explored potential of 3DGS in volumetric reconstruction tasks like X-ray CT [S3]. The method was developed to overcome the limitations of prior works like X-Gaussian and Gao et al., which could not directly extract 3D density volumes, and Li et al., which replaced efficient rasterization with CT simulators [S3]. It builds on the principles of 3D Gaussian Splatting (3DGS) [23] but adapts them to the physics of X-ray imaging (Beer-Lambert Law) [S3].

## Sources
[S1] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
[S2] Radioactive 3D Gaussian Ray Tracing for Tomographic Reconstruction, https://arxiv.org/abs/2602.01057v1, fetched 2026-10-26 (unofficial)
[S3] R$^2$-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction, https://arxiv.org/abs/2405.20693v2, fetched 2026-10-26
[S4] Volumetrically Consistent 3D Gaussian Rasterization, https://arxiv.org/abs/2412.03378v3, fetched 2026-10-26
