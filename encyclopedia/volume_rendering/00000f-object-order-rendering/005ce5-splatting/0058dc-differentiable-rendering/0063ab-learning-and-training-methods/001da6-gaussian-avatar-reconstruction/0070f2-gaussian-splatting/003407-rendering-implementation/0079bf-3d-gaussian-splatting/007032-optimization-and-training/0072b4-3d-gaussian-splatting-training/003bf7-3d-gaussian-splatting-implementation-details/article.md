# 3D Gaussian Splatting Implementation Details

Also called: 3DGS CUDA kernel implementation, GS Implementation Parameters, GSGEN Implementation Details, Gaussian Splatting Training Configuration, gsplat implementation details, half-precision rasterization implementation

## Overview
This article details the specific implementation parameters, optimization schedules, and kernel-level configurations required to train and render 3D Gaussian Splatting (3DGS) models efficiently [S1, S2, S3]. It addresses the problem of translating the theoretical differentiable rendering pipeline into a stable, high-performance GPU-accelerated training loop [S2]. It sets itself apart from general optimization strategies by focusing on concrete hyperparameters (learning rates, thresholds, iteration intervals), data structures (covariance matrices, SH coefficients), and numerical precision choices (FP16 vs FP32) that determine convergence speed and visual fidelity [S2, S3].

## How it works
The implementation consists of a training loop managing Gaussian densification and pruning, alongside a rasterization kernel handling forward and backward passes [S1, S2].

### Inputs and Outputs
- **Inputs**: Sparse or dense set of 2D images $\{I_k\}$, camera poses $\{C_k\}$ (extrinsics $R_k, t_k$ and intrinsics $K_k$), and an initial point cloud $\mathcal{P}_0$ from Structure-from-Motion (SfM) [G].
- **Outputs**: A set of $N$ 3D Gaussian primitives $\mathcal{G} = \{G_i\}_{i=1}^N$, where each $G_i$ is defined by position $\mu_i$, covariance $\Sigma_i$ (or scale $s_i$ and rotation $q_i$), opacity $\alpha_i$, and spherical harmonic coefficients $c_{i,lm}$ [G].

### Data Structures
1. **Gaussian Primitive**:
   - $\mu_i \in \mathbb{R}^3$: Center position.
   - $s_i \in \mathbb{R}^3$: Scale vector (log-space stored for optimization) [G].
   - $q_i \in \mathbb{R}^4$: Rotation quaternion (normalized) [G].
   - $\alpha_i \in \mathbb{R}$: Opacity (sigmoid output) [G].
   - $c_{i,lm} \in \mathbb{R}^3$: SH coefficients for order $L$. Total $3(L+1)^2$ coefficients [G].
2. **Covariance Matrix**:
   - $\Sigma_i = R_i S_i S_i^T R_i^T$, where $S_i = \text{diag}(s_i)$ and $R_i$ is the rotation matrix derived from $q_i$ [G].
   - In the rasterizer, the 2D projected covariance $\Sigma'_i$ is computed via the Jacobian of the projection function [G].

### Training Loop Parameters
- **Optimizer**: Adam with learning rate $1 \times 10^{-3}$ [S3].
- **SH Degree**: 1 [S3].
- **Supervision**: Randomly select a single image from a random scene as supervision for each iteration [S3].
- **Precision**: Half-precision memory fetches on feature vectors during rasterization for both forward and backward kernels to reduce register pressure [S2].
- **Loss Scaling**: An automatic scaling factor is applied to loss values to improve half-precision training stability [S2].

### Densification and Pruning Steps
1. **Gradient Tracking**: Store view-space position gradients $\nabla_{\mu} L$ for each Gaussian per iteration [S1].
2. **Splitting**: Every 500 iterations, split Gaussians where $\|\nabla_{\mu} L\| > T_{pos}$ with threshold $T_{pos} = 0.02$ [S1].
3. **Pruning**: Every 200 iterations, remove Gaussians with opacity $\alpha_i < \alpha_{min}$ ($\alpha_{min} = 0.05$) and those with excessively large world-space or view-space radii [S1].
4. **Compactness**: Every 1000 iterations, perform compactness-based densification to merge or remove redundant Gaussians [S1].

### Rasterization Kernel (Forward Pass)
1. **Projection**: For each Gaussian $i$, compute the 2D mean $\mu'_i$ and covariance $\Sigma'_i$ in screen space using the camera projection matrix $K$ and view matrix $V$ [G].
   $$ \Sigma'_i = J W \Sigma_i W^T J^T $$
   where $W$ is the view transformation Jacobian and $J$ is the projection Jacobian [G].
2. **Tile Assignment**: Assign Gaussians to image tiles (e.g., $16 \times 16$ pixels) based on their bounding box [G].
3. **Sorting**: Sort Gaussians within each tile by depth (z-coordinate) to ensure correct alpha blending order [G].
4. **Alpha Blending**: For each pixel, iterate through sorted Gaussians covering the pixel. Compute opacity contribution $\alpha_i$ and color $C_i$ (evaluated from SH coefficients at viewing direction). Composite:
   $$ C_{out} = \sum_{i \in \text{sorted}} C_i \alpha_i \prod_{j < i} (1 - \alpha_j) $$
   where $\alpha_i$ is the projected Gaussian's alpha at the pixel center [G].

### Backward Pass
- Compute gradients $\frac{\partial L}{\partial \mu_i}, \frac{\partial L}{\partial s_i}, \frac{\partial L}{\partial q_i}, \frac{\partial L}{\partial \alpha_i}, \frac{\partial L}{\partial c_{i,lm}}$ using the chain rule through the alpha-compositing equation [G].
- Update parameters using the Adam optimizer [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def train_3dgs(images, poses, initial_points, num_iterations=30000):
    # Initialize Gaussians from SfM points
    gaussians = []
    for p in initial_points:
        g = {
            'mu': p.position.clone().requires_grad_(True),
            'scale': torch.log(torch.ones(3) * 0.5).requires_grad_(True),
            'rot': torch.nn.Parameter(F.normalize(torch.rand(4), dim=0)),
            'opacity': torch.tensor(0.1).requires_grad_(True),
            'sh_coeffs': torch.zeros(3 * 9).requires_grad_(True) # SH degree 1 -> 9 coeffs
        }
        gaussians.append(g)
    
    optimizer = torch.optim.Adam(gaussians, lr=1e-3)
    
    for iteration in range(1, num_iterations + 1):
        # 1. Sample a random image and pose
        idx = torch.randint(0, len(images), (1,)).item()
        image = images[idx]
        pose = poses[idx]
        
        # 2. Forward pass: Rasterize
        rendered_image = rasterize(gaussians, pose, image.shape)
        
        # 3. Compute Loss
        loss = compute_loss(rendered_image, image) # L1 + SSIM
        
        # 4. Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # 5. Update parameters
        optimizer.step()
        
        # 6. Densification (every 500 iters)
        if iteration % 500 == 0:
            gradients = get_view_space_gradients(gaussians)
            for g in gaussians:
                if torch.norm(gradients[g['mu']]) > 0.02: # T_pos
                    split_gaussian(g)
        
        # 7. Pruning (every 200 iters)
        if iteration % 200 == 0:
            for g in gaussians:
                if g['opacity'] < 0.05: # alpha_min
                    remove_gaussian(g)
                elif compute_radius(g) > threshold:
                    remove_gaussian(g)
                    
        # 8. Compactness (every 1000 iters)
        if iteration % 1000 == 0:
            compactify(gaussians)

def rasterize(gaussians, pose, shape):
    # Custom CUDA kernel implementation [S2]
    # Uses half-precision memory fetches on feature vectors [S2]
    projected_gaussians = []
    for g in gaussians:
        mu_2d, sigma_2d = project_gaussian(g['mu'], g['scale'], g['rot'], pose)
        projected_gaussians.append({'mu': mu_2d, 'sigma': sigma_2d, 'sh': g['sh_coeffs'], 'op': g['opacity']})
    
    # Tile assignment, sorting, and alpha blending [G]
    return alpha_blend(projected_gaussians, shape)

def project_gaussian(mu, scale, rot, pose):
    # Compute 2D mean and covariance via Jacobians [G]
    # Sigma' = J W Sigma W^T J^T
    pass

def compute_loss(rendered, target):
    # L1 + SSIM loss [G]
    pass

def get_view_space_gradients(gaussians):
    # Extract gradients w.r.t position [S1]
    pass

def split_gaussian(g):
    # Clone and split logic [S1]
    pass

def remove_gaussian(g):
    # Mark for removal [S1]
    pass

def compactify(gaussians):
    # Merge/remove redundant Gaussians [S1]
    pass
```

## Subtopics

### Selective Defocus Blurring
Predicts a per-Gaussian scale offset $\delta s_j$ using a compact MLP to selectively enlarge covariances, creating pixel-wise variable blur kernels that match spatially varying scene blurriness [S4]. The offset is added to the base scale to transform the covariance, which is then projected to 2D space and used as a blur kernel during rasterization [S4]. If $\delta s_j$ is predicted as a constant for all Gaussians, it degrades to a uniform Gaussian blur over the entire image [S4]. Unlike naive Gaussian blur or learnable single-kernel approaches, this method predicts per-Gaussian offsets, enabling spatially varying blur shapes and magnitudes [S4].

### Denoise-GS
A self-supervised denoising method for sparse-view 3D Gaussian Splatting that combines unsupervised image denoising with explicitly differentiable 3DGS to address suboptimal reconstruction in sparse view and noisy scenes [S5]. Round 1: Train a UNet using Noise2Void (N2V) for denoising, process denoised images through InstantSplat to initialize/train/render 3DGS, and group/filter rendered results by viewpoint [S5]. Round 2: Fine-tune the same UNet using a composite loss balancing low-frequency and perceptual detail consistency, then render again on selected viewpoints [S5]. Unlike supervised methods or Noise2Noise (N2N), N2V requires no paired clean data, making it robust to uncertain noise patterns in sparse viewpoint scenarios [S5].

### Multi-Scale Constraint
Applies position-aware point adaptive control to use different scales for Gaussians based on viewer distance, improving rendering of distant objects [S6]. A distance-dependent factor is computed as $\gamma(\mu) = 1$ if $\|\mu - c\|^2 < 2r$, and $\gamma(\mu) = \|\mu - c\|^2 / r - 1$ if $\|\mu - c\|^2 \ge 2r$, where $r$ is the scene radius and $c$ is the camera center [S6]. If $\max(s) < g \cdot \gamma(\mu)$, a cloning operation is performed; if $\max(s) \ge g \cdot \gamma(\mu)$, a splitting procedure is executed; and ellipsoids where $\max(s) > b \cdot \gamma(\mu)$ are eliminated, with $g$ and $b$ as scale threshold parameters [S6].

### LS-Gaussian Viewpoint Transformation
Leverages inter-frame continuity for efficient sparse rendering by transforming the viewpoint between consecutive frames, rather than rendering each frame separately [S7]. Unlike naive pixel warping that fails to reduce preprocessing costs because projected Gaussians are assigned to tiles, this method operates at the tile/Gaussian level to enable sparse rendering [S7]. It is used in LS-Gaussian to enable sparse rendering where only one frame in every 6 frames is fully rendered [S7]. Rendering quality degrades noticeably as the number of consecutively transformed frames increases due to accumulated interpolation errors [S7].

### Opacity Offset Table for DSA
Constructs an opacity offset table to model changes in digital subtraction angiography [S8].

### GAINS (Gaussian-based Inverse Rendering from Sparse multi-view captures)
A two-stage inverse rendering framework that leverages foundation model priors to stabilize geometry and material estimation from sparse multi-view RGB captures [S9]. Stage I: Optimize geometry using monocular depth, normal, and diffusion priors [S9]. Stage II: Jointly optimize material parameters and lighting using segmentation, intrinsic image decomposition (IID), and diffusion priors to minimize re-rendering loss [S9]. It uses 2DGS instead of 3DGS because 2DGS provides more accurate geometry reconstruction, which is essential for accurate material property estimation [S9]. The number of input views $N$ typically ranges from 4 to 32 [S9].

### SAGS (Adaptive Gaussian Splatting)
Utilizes an adaptive 2D low-pass filter at inferencing time based on rendering resolution and camera distance to handle aliasing [S10, unofficial].

### GraphiGS
A variant of the GraphiXS framework where the component distribution $\delta_\theta$ is modeled as a 3D Gaussian primitive, providing compact spatial support and exponential density decay [S11]. The distribution for a single component is defined as $\delta_{GS}(x; \mu, \Sigma) = \exp(-\frac{1}{2} (x - \mu)^\top \Sigma^{-1} (x - \mu))$ [S11]. While Gaussian primitives provide compact spatial support, they may be limited in capturing broader uncertainty regions compared to heavy-tailed distributions [S11].

### Local 3DGS for Relative Pose Estimation
Estimates the relative camera pose between two adjacent frames by optimizing a rigid SE-3 transformation applied to a pre-trained set of 3D Gaussians, rather than optimizing camera parameters directly [S12]. Given a pre-trained set $G_t^*$ and next frame $I_{t+1}$, the transformation $T_t$ is optimized to minimize the photometric loss $\mathcal{L}_{rgb}(\mathcal{R}(T_t \odot G_t), I_{t+1})$ [S12]. During optimization, all attributes of the pre-trained Gaussians are frozen to separate camera movement from Gaussian deformation [S12]. The transformation $T$ is represented by a quaternion rotation $q \in so(3)$ and translation vector $t \in \mathbb{R}^3$ [S12]. The pose optimization step typically requires 5-10 seconds to complete [S12].

### AM-GS Implementation Configuration
Holds inherited object Gaussians, optimizer, loss, and direction-conditioned asymptotic-color head fixed so that only the spatial water representation and query change [S13, unofficial]. Uses a fixed lattice size $N = 8$ with coverage normalization and geometric camera-ray distance for query [S13, unofficial]. Employs 2,048 water Gaussians and 12,288 RGB transport parameters [S13, unofficial]. Eighteen analytic-renderer unit tests covering diagonal rays, finite segments, anisotropic bases, culling, and transformed cameras agree with independent float64 integration within $2.90 \times 10^{-6}$ [S13, unofficial].

### 3DGS Self-Initialization
Generates additional Gaussian centers by training a lightweight 3DGS model and reusing its primitive centers as a point cloud to compensate for regions with insufficient image features [S14]. A lightweight first-pass 3DGS $G^{(0)}$ is trained on downsampled low-resolution inputs seeded by SfM points $P_0$, using SH degree 0 (DC color only) for economy [S14]. Training stops when densification plateaus or a small step budget is reached [S14]. A colored point set $P_1$ is formed by taking primitive centers $X_n = \mu_n$ and DC color $C_n = c_n$ for each Gaussian primitive $g_n$ [S14].

### Mesh-adsorbed Gaussian Representation (MaGS)
A hybrid 3D representation composed of a triangular mesh and 3D Gaussians, where Gaussians are constrained to roam near the mesh surface, combining rendering flexibility with structured mesh properties [S15, unofficial]. During reconstruction, RGD-Net models relative displacement between the mesh and Gaussians to enhance rendering fidelity under mesh constraints [S15, unofficial]. Unlike conventional anchored/fixed mesh-Gaussian methods that rigidly bind Gaussians to the mesh, MaGS allows relative displacement via RGD-Net, bypassing the trade-off between rendering accuracy and deformation rationality [S15, unofficial].

### Intersection Depth
The depth of the intersection between the Gaussian and the ray emitted from the camera center, calculated by flattening the Gaussian ellipsoid into a planar shape [S16]. The depth is computed as $d(n, p) = r_z \cdot (n \cdot p) / (n \cdot r)$, where $r_z$ is the z-value of the ray direction $r$, $n$ is the normal, and $p$ is the position [S16]. Scale regularization loss $L_s$ is applied to squeeze the 3D Gaussian ellipsoids into highly flat shapes by constraining the minimum component of the scaling factor $s$ towards zero [S16].

### Mesh Extraction from Dynamic 3D Gaussians
Extracts temporally consistent coarse meshes from dynamic Gaussians by generating a base mesh at one time step and using a deformation network to adjust vertices over time, preserving facet-ID correspondence [S15, unofficial]. A single coarse mesh is generated using a Truncated Signed Distance Function (TSDF) integrated from RGB-D views at a given time $t$ [S15, unofficial]. A deformation network adjusts the mesh vertices over time, producing a sequence of coarse meshes with consistent facet-ID correspondence across frames [S15, unofficial]. Standard TSDF integration combined with quadric decimation on multiple views produces meshes lacking temporal facet-ID correspondence, which breaks the ability to transfer learned deformation principles from rendering to simulation [S15, unofficial].

### Numerical Precision Strategy
Preserves mathematical semantics of standard 3DGS blending while handling numerical precision limits, using lightweight mixed-precision support on critical paths and fixed-point representation for large-magnitude intermediate values [S17, unofficial]. At high resolutions, the main numerical challenge comes from the enlarged dynamic range of screen-space coordinates and local increments in boundary-related computation [S17, unofficial]. For a single projected 32x32 Gaussian, direct FP16 computation yields an average absolute alpha error of $6.75 \times 10^{-5}$ relative to FP32, while DeGS Eq. 19 application yields an average absolute error of $2.72 \times 10^{-4}$ relative to direct FP16 [S17, unofficial]. End-to-end rendering quality gap compared to GPU reference (RTX 3090) is 0.225 dB / 0.478 dB in PSNR, 0.00155 / 0.00381 in SSIM, and 0.00112 / 0.00273 in LPIPS across 720p to 8K [S17, unofficial]. Unlike pruning/compression which change the rendered result, DeGS preserves mathematical semantics so deviations arise only from limited numerical precision and LUT implementation [S17, unofficial].

### Unified Initialization Protocol
Trains for 15,000 iterations using the original 2DGS framework, fixes the Gaussian primitive count, expands the Gaussian kernel to the higher flexibility kernel (GH), and completes the remaining 15,000-step training [S18]. This protocol is applied to original 2DGS, 2DGES, and 2DGH for fair comparison [S18].

## Operating characteristics
- **Time Complexity**: Training is $O(N \cdot I \cdot P)$ where $N$ is Gaussian count, $I$ is iterations, $P$ is pixels. Rasterization is $O(N \cdot T)$ where $T$ is tiles, but effectively linear with respect to visible Gaussians due to culling.
- **Memory Complexity**: $O(N \cdot D)$ where $D$ is feature dimension (SH coefficients). High-resolution scenes can exceed GPU memory, requiring offloading [S17, unofficial] or tiling.
- **Performance**: Real-time rendering (30-100+ FPS) on modern GPUs (RTX 3090/4090) for standard resolutions [S17, unofficial]. Training takes 10-30 minutes for typical scenes [S3].
- **Strengths**: Fast training, real-time rendering, explicit representation.
- **Limitations**: High memory usage for large scenes, artifacts in textureless regions, sensitivity to initialization [S14].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. It builds on the concept of splatting (rasterizing 3D primitives to 2D) and differentiable rendering. The method gained popularity for its ability to achieve photorealistic novel view synthesis at interactive frame rates, surpassing NeRFs in speed while maintaining comparable quality. It has since been extended to dynamic scenes, large-scale environments, and various specialized applications.

## Sources
[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S2] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S4] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S5] Denoise-GS: Self-Supervised Denoising for Sparse-View 3D Gaussian Splatting., https://doi.org/10.3390/s26020651, fetched 2026-10-26
[S6] TraGraph-GS: Trajectory Graph-based Gaussian Splatting for Arbitrary Large-Scale Scene Rendering., https://doi.org/10.1109/tpami.2026.3709368, fetched 2026-10-26
[S7] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
[S8] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S9] GAINS: Gaussian-Based Inverse Rendering from Sparse Multi-view Captures, https://doi.org/10.1007/978-3-032-37602-2_18, fetched 2026-10-29
[S10] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S11] Graphical X Splatting (GraphiXS): A Graphical Model for 4D Gaussian Splatting under Uncertainty, https://doi.org/10.1145/3799902.3811085, fetched 2026-11-05
[S12] COLMAP-Free 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.01965, fetched 2026-10-26
[S13] Optical-Mass Water Gaussians for Per-Scene Underwater Rendering, https://doi.org/10.21203/rs.3.rs-10938586/v1, fetched 2026-10-26 (unofficial)
[S14] Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS., https://doi.org/10.1109/tvcg.2026.3736471, fetched 2026-10-26
[S15] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S16] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29
[S17] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)
[S18] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
