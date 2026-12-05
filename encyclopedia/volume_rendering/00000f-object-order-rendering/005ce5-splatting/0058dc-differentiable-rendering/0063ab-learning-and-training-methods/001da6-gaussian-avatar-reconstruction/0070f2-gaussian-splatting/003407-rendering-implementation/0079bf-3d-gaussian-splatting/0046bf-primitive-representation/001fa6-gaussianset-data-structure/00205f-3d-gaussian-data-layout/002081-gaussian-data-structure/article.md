# Gaussian Data Structure

Also called: GaussianList

## Overview
The Gaussian Data Structure is the primary in-memory container for 3D Gaussian primitives in differentiable rendering pipelines, organizing per-primitive attributes into contiguous, batched buffers to enable efficient GPU access and optimization [S1, unofficial]. It differs from interleaved record layouts by using a Structure-of-Arrays (SoA) approach, separating attributes like position, scale, and spherical harmonics into distinct arrays, which improves memory coalescing during rasterization and simplifies dynamic buffer management during densification and pruning [S1, unofficial][S6, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A set of $N$ Gaussian primitives, each defined by position, scale, rotation, opacity, and view-dependent color coefficients.
- **Output:** A structured data object containing batched arrays ready for GPU upload and shader access.

**Data Structures:**
The core structure, often named `GaussianList` or `GaussianSet`, consists of the following fields [S1, unofficial]:
1.  `positions`: A matrix of shape $(4, N)$ or $(N, 4)$ storing homogeneous 3D positions. In the reference implementation, this is `Matrix4xX<f32>` [S1, unofficial].
2.  `scales`: A matrix of shape $(3, N)$ or $(N, 3)$ storing the logarithm of the scale factors. Represented as `Matrix3xX<f32>` [S1, unofficial].
3.  `opacities`: A vector of shape $(N)$ storing the opacity scalar for each Gaussian. Represented as `DVector<f32>` [S1, unofficial].
4.  `rotations`: A matrix of shape $(4, N)$ or $(N, 4)$ storing unit quaternions $(w, x, y, z)$. Represented as `Matrix4xX<f32>` [S1, unofficial].
5.  `sh`: A matrix of shape $(48, N)$ or $(N, 48)$ storing Spherical Harmonics coefficients. The layout is flat, ordered as $C0_R, C0_B, C0_G, C1_R, C1_B, C1_G, \dots$ up to degree 3 (48 coefficients total). Represented as `Matrix48xX<f32>` [S1, unofficial].
6.  `cov3d`: A matrix of shape $(3, N)$ or $(N, 3)$ storing the precomputed 3D covariance matrices (flattened, 6 unique elements per Gaussian due to symmetry). Represented as `Matrix3xX<f32>` [S1, unofficial].
7.  `num_gaussians`: An integer scalar indicating the current count of active primitives. Represented as `usize` [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Create empty arrays for each attribute with capacity $N_{max}$. Initialize `num_gaussians` to 0.
2.  **Population:** For each new Gaussian primitive $i$:
    -   Compute the 3D covariance matrix $\Sigma_{3D}$ from the scale $S_i$ and rotation $R_i$ using $\Sigma_{3D} = R_i S_i S_i^T R_i^T$ [S1, unofficial].
    -   Store the position $p_i$ in `positions`.
    -   Store the log-scale $\log(s_i)$ in `scales`.
    -   Store the quaternion $q_i$ in `rotations`.
    -   Store the opacity $\alpha_i$ in `opacities`.
    -   Store the SH coefficients $c_i$ in `sh`.
    -   Store the flattened $\Sigma_{3D}$ in `cov3d`.
    -   Increment `num_gaussians`.
3.  **Buffer Management:** When `num_gaussians` exceeds current capacity, resize arrays (see [Dynamic Buffer Management](3753-dynamic-buffer-management.md)).
4.  **GPU Upload:** Transfer the contiguous arrays to GPU memory. The SoA layout allows independent streaming of attributes [S1, unofficial].

**Formulas:**
-   **Covariance Construction:**
    $$ \Sigma_{3D} = R S S^T R^T $$
    Where $R$ is the rotation matrix derived from the quaternion, and $S$ is the diagonal scale matrix [S1, unofficial].
-   **SH Coefficient Layout:**
    The array index $k$ for coefficient $c_{l,m}$ is determined by the degree $l$ and order $m$. For degree 3, there are 48 coefficients (3 RGB channels $\times$ 16 SH coefficients) [S1, unofficial].

**Parameters:**
-   **SH Degree:** Typically 3, resulting in 48 coefficients per Gaussian [S1, unofficial].
-   **Data Type:** `f32` (32-bit float) for all geometric and color attributes [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Precision:** Quaternions must be normalized after optimization steps to prevent scale distortion [G].
-   **Boundary:** The `sh` array size is fixed at 48 for degree 3. If lower degrees are used, padding must be handled consistently [S1, unofficial].
-   **Degenerate Input:** If a Gaussian has zero scale, the covariance becomes singular. Clamping minimum scale values is required [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class GaussianList:
    def __init__(self, max_capacity: int):
        self.max_capacity = max_capacity
        self.num_gaussians = 0
        # SoA Layout: (N, 4) for positions/rotations, (N, 3) for scales/cov3d, (N,) for opacities, (N, 48) for SH
        self.positions = np.zeros((max_capacity, 4), dtype=np.float32)
        self.scales = np.zeros((max_capacity, 3), dtype=np.float32)
        self.opacities = np.zeros((max_capacity,), dtype=np.float32)
        self.rotations = np.zeros((max_capacity, 4), dtype=np.float32)
        self.sh = np.zeros((max_capacity, 48), dtype=np.float32)
        self.cov3d = np.zeros((max_capacity, 6), dtype=np.float32) # Flattened symmetric matrix

    def add_gaussian(self, position: np.ndarray, scale: np.ndarray, rotation: np.ndarray, 
                     opacity: float, sh_coeffs: np.ndarray):
        if self.num_gaussians >= self.max_capacity:
            self.resize(self.max_capacity * 2)
        
        idx = self.num_gaussians
        
        # Store attributes
        self.positions[idx] = np.append(position, 1.0) # Homogeneous
        self.scales[idx] = np.log(scale) # Log-scale storage
        self.opacities[idx] = opacity
        self.rotations[idx] = rotation / np.linalg.norm(rotation) # Normalize quaternion
        
        # Store SH coefficients
        self.sh[idx] = sh_coeffs
        
        # Compute and store covariance
        R = quaternion_to_rotation_matrix(rotation)
        S = np.diag(np.exp(self.scales[idx]))
        cov = R @ S @ S.T @ R.T
        self.cov3d[idx] = cov_to_vector(cov) # Extract upper triangle
        
        self.num_gaussians += 1

    def resize(self, new_capacity: int):
        # Resize all arrays to new_capacity, preserving existing data
        self.positions.resize((new_capacity, 4), refcheck=False)
        self.scales.resize((new_capacity, 3), refcheck=False)
        self.opacities.resize((new_capacity,), refcheck=False)
        self.rotations.resize((new_capacity, 4), refcheck=False)
        self.sh.resize((new_capacity, 48), refcheck=False)
        self.cov3d.resize((new_capacity, 6), refcheck=False)
        self.max_capacity = new_capacity
```

## Subtopics

### [GSPull](2773-gspull.md)
Uses neural distance functions to recover mesh structures from the Gaussian set.

### [Composite Error Map and Densification/Pruning Scoring](3396-composite-error-map-and-densification-pruning-scoring.md)
Density control mechanism using frequency-aware masks and photometric loss.

### [Dynamic Buffer Management](3753-dynamic-buffer-management.md)
Runtime strategy for resizing GPU memory buffers during training.

### [GS-W Network Architecture](5927-gs-w-network-architecture.md)
Predicts per-Gaussian appearance attributes from reference images.

### [VastGaussian](6000-vastgaussian.md)
Large-scale method partitioning scenes into spatially-disjoint regions.

### [Data Layout and Storage](6235-data-layout-and-storage.md)
Memory organization and serialization strategies for 3D Gaussian primitives.

### [Spherical Harmonics Representation](10084-spherical-harmonics-representation.md)
Mathematical basis for view-dependent color.

### [7D Gaussian Splatting](11462-7d-gaussian-splatting.md)
Unified framework for dynamic scenes with time and view dimensions.

### [Deformable Radial Kernel (DRK) Parametrization](13703-deformable-radial-kernel-drk-parametrization.md)
Unconstrained learnable parameters for Gaussian kernel attributes.

### [GaussianEditor (Local)](14829-gaussianeditor-local.md)
Local editing of Gaussian primitives based on user commands.

### [Gaussian Grouping](14893-gaussian-grouping.md)
Incorporates identity encodings for object-level manipulation.

### Learnable Scale Modulation for Primitive Compactness
A technique that introduces a learnable per-Gaussian scalar factor $\beta_i$ to reparameterize effective Gaussian scales, providing an optimization pathway for adapting primitive extent while retaining existing tile-culling rules [S2, unofficial]. It initializes $\beta_i \in \mathbb{R}$ to zero for each Gaussian and optimizes it jointly with other attributes using Adam [S2, unofficial]. The effective covariance is scaled by $\gamma_i^2$, where $\gamma_i = \text{sigmoid}(\beta_i)$, changing the overall extent while keeping anisotropic axis ratios governed by base scales [S2, unofficial]. The gradient is $\frac{\partial \gamma_i}{\partial \beta_i} = 2 \cdot \text{sigmoid}(\beta_i) \cdot (1 - \text{sigmoid}(\beta_i))$ [S2, unofficial]. This method reduces the average Gaussian count and improves reconstruction quality (PSNR/SSIM) compared to vanilla 3DGS [S2, unofficial].

### Direct-Unrestricted (DU) Variant
A variant that replaces the structured parameterization $V_{pq} \text{diag}(\Lambda) V_{qq}$ with a free matrix $M \in \mathbb{R}^{3 \times C}$, removing spatial normalization and bounded coupling [S3, unofficial]. It retains directly stored conditional covariance and full query precision [S3, unofficial]. The matrix learning rate is set to $5 \times 10^{-6}$, scaled by the median primitive size [S3, unofficial]. However, unrestricted direct coordinates alone do not explain quality gains; structured parameterization performs better [S3, unofficial].

### DisC-GS 3D Extension
A modification for Discontinuity-aware Gaussian Splatting (DisC-GS) that stores control points of Bézier curves directly in 3D spatial coordinates using attribute $c_{\text{curve}}^{3D} \in \mathbb{R}^{4M \times 3}$ instead of a 2D subspace [S4]. During rendering, the equation used to acquire $c_{\text{curve}}^{3D}$ from $c_{\text{curve}}$ is omitted, as $c_{\text{curve}}^{3D}$ is introduced as a direct attribute [S4].

### GaussianCloud Container
A Python-based container for Gaussian primitives, storing points in a list of `GaussianPoint` objects [S5, unofficial]. It provides methods to retrieve batched NumPy arrays: `get_positions()` returns $(N, 3)$, `get_colors()` returns $(N, 3)$, `get_scales()` returns $(N, 3)$, `get_opacities()` returns $(N,)$, and `get_rotations()` returns $(N, 4)$ [S5, unofficial]. Serialization via `to_dict()` creates a dictionary with keys 'positions', 'colors', 'scales', 'opacities', 'rotations', and 'num_points' [S5, unofficial]. Deserialization via `from_dict()` reconstructs the cloud by iterating through `num_points` and calling `add_point()` [S5, unofficial]. Default scale is $[0.02, 0.02, 0.02]$ if not provided [S5, unofficial].

### Structure Updates and Image Supply
A strategy for handling density-control events (densification/pruning) by determining retained and newly created Gaussians, then committing the structural change in one target layout [S6, unofficial]. The CPU-assisted path creates host-side target arrays for parameters, Adam state, and density statistics, moves retained rows in chunks, and appends new rows [S6, unofficial]. After releasing the old device layout, it uploads the target arrays, reducing coexistence of complete old and new GPU structures [S6, unofficial]. Training images remain as compressed JPEG bytes on the host and are decoded in camera order through a queue of capacity $K=16$ [S6, unofficial].

## Operating characteristics
-   **Time Complexity:** $O(N)$ for adding/removing Gaussians, where $N$ is the number of primitives. Buffer resizing is $O(N)$ due to array reallocation.
-   **Memory Complexity:** $O(N \cdot D)$, where $D$ is the number of attributes per Gaussian. For SH degree 3, $D \approx 60$ floats (position, scale, rotation, opacity, SH, cov3d) [S6, unofficial].
-   **Measured Performance:** For a 12M Gaussian budget with SH3, the memory footprint is approximately 8.23 GiB [S6, unofficial].
-   **Strengths:** SoA layout improves GPU memory coalescing during rasterization. Separate buffers simplify dynamic resizing and partial updates.
-   **Limitations:** High memory consumption for large scenes. Requires careful management of buffer resizing to avoid fragmentation.
-   **When to Use:** Real-time rendering and training of 3D Gaussian Splatting where dynamic primitive counts are expected.
-   **When Not to Use:** Static scenes with fixed primitive counts where interleaved layouts might offer better cache locality for specific access patterns.

## Background
The Gaussian Data Structure is a fundamental component of 3D Gaussian Splatting (3DGS) rendering pipelines, introduced by Kerbl et al. in 2023 [S1, unofficial]. It evolved from the need to efficiently manage millions of Gaussian primitives for real-time differentiable rendering. The Structure-of-Arrays (SoA) layout was adopted to optimize GPU memory access patterns during rasterization, where attributes are accessed in parallel across primitives [S1, unofficial]. Subsequent works have refined this structure to support dynamic resizing, advanced parameterizations, and large-scale scene management [S2, unofficial][S6, unofficial].

## Sources
[S1] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S2] EffGS: Efficient and High-Fidelity Gaussian Splatting, https://arxiv.org/abs/2609.39553, fetched 2026-10-29 (unofficial)
[S3] Direct Conditional Parameterization for N-Dimensional Splatting, https://arxiv.org/abs/2610.22778, fetched 2026-10-30 (unofficial)
[S4] DisC-GS: Discontinuity-aware Gaussian Splatting, https://arxiv.org/abs/2405.15196v2, fetched 2026-10-26
[S5] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S6] BoundedGS: Memory-Efficient High-Resolution Training for 3D Gaussian Splatting, https://arxiv.org/abs/2610.34233v1, fetched 2026-10-26 (unofficial)
