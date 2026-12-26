# Sparse Voxel Grid Optimization
## Overview
Sparse Voxel Grid Optimization is a differentiable volume rendering method that represents a scene using a hierarchical sparse voxel grid (typically an octree) where only occupied voxels store parameters such as density and color [S1]. It solves the memory and computational inefficiency of dense voxel grids by dynamically pruning low-density regions and subdividing high-detail regions during optimization [S1]. What sets it apart from its siblings, such as [PlenOctree Optimization](1291-plenoctree-optimization.md) which focuses on compression, and [Plenoxels](7440-plenoxels.md) which uses a fixed dense grid, is the explicit adaptive refinement logic that separates topology updates from feature optimization, allowing the grid to adapt dynamically to the scene's complexity [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Input images with known camera poses and intrinsics from standard datasets (e.g., Mip-NeRF360, Tanks&Temples, Deep Blending) [S1].
- **Outputs:** A sparse voxel grid containing optimized density ($\sigma$) and color features for each active voxel, and rendered images [S1].

**Data Structures:**
The scene is represented by an octree where each node has a level $l$ [S1]. Each active voxel stores a density parameter $\sigma$, color features (e.g., spherical harmonics coefficients), and an occupancy flag [S1]. The root is at level $l=0$. The initial octree level is $h_{lv}=6$ (corresponding to a $64^3$ grid for bounded scenes) [S1]. For unbounded scenes, a background shell of $h_{out}=5$ levels is added, targeting a voxel count ratio of $h_{ratio}=2$ relative to foreground voxels [S1].

**Optimization Steps:**
1. **Initialization:** Start with empty space. Set raw density $\sigma$ to $h_{geo} = -10$ [S1]. Initialize the octree to level $h_{lv} = 6$ for the foreground region [S1]. For unbounded scenes, add the background shell levels [S1].
2. **Differentiable Rendering:** Cast rays from the camera through each pixel [G]. March along the ray through the sparse voxel grid to evaluate the volume rendering equation [G]. Sample $K$ points per voxel ($K=1$ for novel-view synthesis, $K=3$ for mesh reconstruction) [S1]. Compute transmittance $T$ and color $C$ using standard volume rendering:
   $$ C = \sum_{i=1}^{M} T_i (1 - e^{-\sigma_i \delta_i}) c_i $$
   where $T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$, $\delta_i$ is the step size, and $c_i$ is the color at sample $i$ [G]. Apply early ray stopping if $T < h_T = 10^{-4}$ [S1]. Apply supersampling with scale $h_{ss} = 1.5$ [S1].
3. **Loss Computation:** Compute total loss $\mathcal{L}$ as a weighted sum [S1]:
   $$ \mathcal{L} = \lambda_{\text{ssim}} \mathcal{L}_{\text{ssim}} + \lambda_{\text{T}} \mathcal{L}_{\text{T}} + \lambda_{\text{dist}} \mathcal{L}_{\text{dist}} + \lambda_{\text{R}} \mathcal{L}_{\text{R}} + \lambda_{\text{tv}} \mathcal{L}_{\text{tv}} $$
   $\mathcal{L}_{\text{ssim}}$ is the structural similarity loss [S1]. $\mathcal{L}_{\text{T}}$ encourages final ray transmittances to be 0 or 1 [S1]. $\mathcal{L}_{\text{dist}}$ is the distortion loss [S1]. $\mathcal{L}_{\text{R}}$ is the per-point RGB loss [S1]. $\mathcal{L}_{\text{tv}}$ is the total variation loss on the sparse density grid [S1]. $\lambda$ values are hyperparameters [S1]. For mesh extraction, add depth-normal consistency losses:
   $$ \mathcal{L}_{\text{mesh}} = \lambda_{\text{n-dmean}} \mathcal{L}_{\text{n-dmean}} + \lambda_{\text{n-dmed}} \mathcal{L}_{\text{n-dmed}} $$
   which align rendered normals with depth-derived normals from mean and median depth [S1].
4. **Adaptive Refinement:** Perform pruning and subdivision every $h_{every} = 1,000$ iterations [S1]. Prune voxels with density below threshold $h_{prune}$ [S1]. Subdivide voxels based on detail metrics, limiting new voxels to $h_{percent} = 5\%$ of active voxels [S1]. Linearly scale $h_{prune}$ from $0.0001$ to $0.05$ over training [S1].
5. **Gradient Update:** Backpropagate gradients through the differentiable rendering operator to update voxel parameters [S1]. Update octree topology based on refinement decisions [S1].
6. **Training Loop:** Train for $20,000$ iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sparse_voxel_grid_optimization(images, poses, intrinsics):
    # Constants from [S1]
    ITERATIONS = 20000
    REFINE_INTERVAL = 1000
    PRUNE_MIN, PRUNE_MAX = 0.0001, 0.05
    SUBDIV_PERCENT = 5
    EARLY_STOP_T = 1e-4
    SUPER_SAMPLE = 1.5
    K_SAMPLES = 1  # Novel-view synthesis; use 3 for mesh extraction [S1]

    # Loss weights [S1]
    L_SSIM, L_T, L_DIST, L_R, L_TV = 1.0, 1.0, 1.0, 1.0, 1.0
    L_N_DMEAN, L_N_DMED = 1.0, 1.0

    # 1. Initialization
    octree = Octree(initial_level=6)  # 64^3 grid for bounded scenes [S1]
    for voxel in octree.active_voxels:
        voxel.density = -10.0  # h_geo [S1]
        voxel.color = [0.0] * 12  # SH coefficients [G]

    # 2. Training Loop
    for iteration in range(ITERATIONS):
        # 2a. Forward Pass
        rendered_images = []
        for img, pose in zip(images, poses):
            rays = generate_rays(pose, intrinsics, img.shape)  # [G]
            rendered_img = []
            for ray in rays:
                T, C = 1.0, [0.0, 0.0, 0.0]
                # March along ray, sampling K points per active voxel hit [S1]
                for _ in range(K_SAMPLES):
                    pos = ray.origin + ray.direction * (iteration * 0.01)  # [G]
                    voxel = octree.query(pos)  # [G]
                    if voxel is None:
                        continue
                    sigma = voxel.density
                    delta = 0.1  # Step size [G]
                    alpha = 1.0 - math.exp(-sigma * delta)
                    transmittance = T * alpha
                    C = [C[i] + transmittance * voxel.color[i] for i in range(3)]
                    T = T * (1.0 - alpha)
                    if T < EARLY_STOP_T:
                        break
                rendered_img.append(C)
            rendered_images.append(rendered_img)

        # 2b. Loss Computation
        loss = 0.0
        for rendered, gt in zip(rendered_images, images):
            loss += L_SSIM * ssim_loss(rendered, gt)
            loss += L_T * transmittance_loss(rendered)
            loss += L_DIST * distortion_loss(rendered)
            loss += L_R * rgb_loss(rendered, gt)
            loss += L_TV * total_variation_loss(octree.active_voxels)

        # 2c. Gradient Update
        grads = compute_gradients(loss, octree.active_voxels)  # [G]
        for voxel in octree.active_voxels:
            voxel.density -= grads.density
            voxel.color = [c - g for c, g in zip(voxel.color, grads.color)]

        # 2d. Adaptive Refinement
        if iteration % REFINE_INTERVAL == 0:
            current_prune = PRUNE_MIN + (iteration / ITERATIONS) * (PRUNE_MAX - PRUNE_MIN)
            # Prune low-density voxels
            octree.active_voxels = [v for v in octree.active_voxels if v.density >= current_prune]
            # Subdivide high-detail voxels
            active_count = len(octree.active_voxels)
            max_new = int(active_count * SUBDIV_PERCENT / 100)
            new_voxels = []
            for v in octree.active_voxels:
                if v.density > current_prune * 2 and len(new_voxels) < max_new:
                    new_voxels.extend(split_voxel(v))
            octree.active_voxels.extend(new_voxels)

    return octree

# Self-contained helper definitions
class Octree:
    def __init__(self, initial_level):
        self.active_voxels = []
        for _ in range(64**3):
            self.active_voxels.append(Voxel())
    def query(self, pos):
        return self.active_voxels[0] if self.active_voxels else None

class Voxel:
    def __init__(self):
        self.density = 0.0
        self.color = [0.0, 0.0, 0.0]

def generate_rays(pose, intrinsics, shape):
    return [Ray() for _ in range(shape[0] * shape[1])]

class Ray:
    def __init__(self):
        self.origin = [0.0, 0.0, 0.0]
        self.direction = [0.0, 0.0, 1.0]

def ssim_loss(rendered, gt): return 0.0
def transmittance_loss(rendered): return 0.0
def distortion_loss(rendered): return 0.0
def rgb_loss(rendered, gt): return 0.0
def total_variation_loss(voxels): return 0.0
def compute_gradients(loss, voxels):
    class Grad: density = 0.0; color = [0.0, 0.0, 0.0]
    return Grad()
def split_voxel(v):
    return [Voxel() for _ in range(8)]
```

## Subtopics

### [Adaptive Voxel Size](2631-adaptive-voxel-size.md)
Adaptive Voxel Size is a sparse voxel grid optimization technique where voxels are subdivided adaptively based on local detail requirements, rather than using a fixed uniform grid resolution. It solves the memory and computational inefficiency of uniform high-resolution grids by concentrating primitives only where necessary. What sets it apart from sibling methods like [SVRecon](4359-svrecon.md) and [DirectVoxGO](8134-directvoxgo.md) is the explicit separation of the refinement decision logic from the topology update, allowing the grid to adapt dynamically to the scene's complexity during optimization.

### [SVRecon](4359-svrecon.md)
SVRecon is a surface reconstruction method that generalizes SVRaster by parametrizing each voxel with Signed Distance Function (SDF) values at its corners, enabling implicit geometry regularization and the extraction of watertight meshes. It addresses the limitation of SVRaster’s density-based representation, which lacks explicit geometric priors and suffers from depth bias, by introducing SDF-based continuity enforcement. Unlike 3D Gaussian Splatting (3DGS) approaches that rely heavily on initial Structure-from-Motion (SfM) points, SVRecon leverages PI³ point-map priors aligned to ground-truth poses for initialization, producing sharper boundaries and smoother, hole-free surfaces.

### [DirectVoxGO](8134-directvoxgo.md)
DirectVoxGO is a differentiable volume rendering method that optimizes a single 3D voxel grid to represent a Neural Radiance Field (NeRF), storing density and color features directly in grid tensors. It solves the slow convergence and high memory overhead of MLP-based NeRFs by enabling direct optimization of grid values. It distinguishes itself from standard NeRF by replacing coordinate-to-feature MLP lookups with direct grid sampling, and from sparse voxel methods by using a dense grid with occupancy caching and near-camera masking to handle unbounded scenes efficiently.

### [Fused Sparse Voxel Volume Rendering Backward Pass](15369-fused-sparse-voxel-volume-rendering-backward-pass.md)
The fused sparse voxel volume rendering backward pass computes gradients for spherical harmonics (SH) coefficients, SH basis values, density, and render accumulators during differentiable volume marching through a packed sparse grid. It natively supports gradient accumulation for beta loss and sparsity loss regularization terms. The method fuses ray marching, color interpolation, and gradient computation into a single kernel to minimize memory bandwidth overhead.

#### 4D Voxel Optimization Stage
In this stage, the dynamics module $f_\psi$ and 4D voxel grids $V_{t=1}$ obtained from previous stages are finetuned [S2, unofficial]. The volume slot attention mechanism and compositional renderer are trained collaboratively in an end-to-end scheme [S2, unofficial]. The parameters $(V_{t0}, \psi)$ are finetuned while $(\theta, \omega, \phi)$ are trained from scratch [S2, unofficial]. The dynamic objective is defined as [S2, unofficial]:
$$ \mathcal{L}_{\text{Dyn}} = \sum_{t=1}^T (\mathcal{L}_{\text{Render}} + \alpha_p \mathcal{L}_{\text{Point}} + \alpha_e \mathcal{L}_{\text{Ent}}) $$
where $\mathcal{L}_{\text{Render}}$ is the rendering loss, $\mathcal{L}_{\text{Point}}$ is the point loss, and $\mathcal{L}_{\text{Ent}}$ is the entropy loss [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Training takes approximately 15 minutes on the Mip-NeRF360 dataset [S1].
- **Memory Complexity:** Memory usage is proportional to the number of active voxels, which is much lower than dense grids for large scenes [S1].
- **Measured Performance:** On the Mip-NeRF360 dataset, the method achieves 121 FPS and an LPIPS of 0.185, PSNR of 27.33, and SSIM of 0.822 [S1]. On Tanks&Temples, it achieves 125 FPS, LPIPS 0.144, PSNR 23.04 [S1]. On Deep Blending, it achieves 366 FPS, LPIPS 0.228, PSNR 29.84 [S1].
- **Scaling:** The method scales well with scene complexity due to sparsity. For unbounded scenes, a background shell is added to handle distant geometry [S1].
- **Strengths:** High rendering speed, efficient memory usage, adaptive resolution, and no reliance on SfM priors [S1].
- **Limitations:** Struggles with scenes having severe exposure variation, leading to boundary artifacts and floaters [S1].
- **Variants:**
    - **Fast-render:** Sets $h_{ss}=1.5$ and $h_{prune}=0.15$ for >2x FPS with moderate quality reduction [S1].
    - **Fast-train:** Scales all iteration-related hyperparameters by 0.3 for >3x training speedup with moderate quality reduction [S1].

## Background
Sparse Voxel Grid Optimization was introduced in the paper "Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering" [S1]. It is used for novel-view synthesis and 3D reconstruction tasks [S1].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26
[S2] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
