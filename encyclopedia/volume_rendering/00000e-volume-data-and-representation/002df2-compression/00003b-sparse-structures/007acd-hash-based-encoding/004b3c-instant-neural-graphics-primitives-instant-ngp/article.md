# Instant Neural Graphics Primitives (Instant NGP)

Also called: INGP, InstantNGP, Instant-NGP (iNGP)

## Overview
Instant Neural Graphics Primitives (Instant NGP) is a high-performance neural radiance field method that drastically accelerates training and rendering by replacing the large, deep Multi-Layer Perceptron (MLP) of Vanilla NeRF with a compact architecture using multi-resolution learnable hash grids [S3, S4, unofficial][S9]. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by explicitly encoding spatial information into a hierarchy of hash tables, allowing for real-time rendering and training in seconds to minutes [S2][S4, S11, unofficial]. Unlike its siblings [SparseGrid](904-sparsegrid.md) and [Hash Grids](936-hash-grids.md) which may use static or simpler hashing, Instant NGP specifically employs a learned parametric multi-resolution hash encoding trained simultaneously with the rendering MLP, combined with advanced ray marching techniques like empty space skipping [S2, S8].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ images with known camera poses (intrinsics and extrinsics) and a 3D scene domain [S8].
*   **Output:** A trained model consisting of multi-resolution hash feature embeddings, an occupancy grid, and a shallow rendering MLP, capable of predicting density $\sigma$ and color $\mathbf{c}$ for any 3D point and view direction [S8].

**Data Structures:**
1.  **Multi-Resolution Hash Grids:** A hierarchy of $L$ levels [S3, unofficial][S8]. At each level $l \in \{1, \dots, L\}$, there is a hash table mapping 3D vertex indices to trainable feature vectors [S3, unofficial][S8].
    *   **Feature Embedding Collection ($\Theta$):** $\Theta = \{ \theta_{il} = (\theta_{il,1}, \dots, \theta_{il,F}) \in \mathbb{R}^F \mid i = 1, \dots, T_l \}$, where $F$ is the feature dimension and $T_l$ is the size of the hash table at level $l$ [S8].
    *   **Hash Function:** Maps a 3D coordinate's voxel index at level $l$ to an index in the hash table of size $T_l$ [S3, unofficial][S8]. This allows embeddings to be shared across vertices, reducing memory consumption [S3, unofficial][S8].
2.  **Occupancy Grid:** A coarse 3D grid (e.g., resolution 128) storing binary occupancy values to accelerate rendering by skipping empty space [S8, S9].
3.  **Rendering MLP:** A shallow neural network (decoder) that takes concatenated features from all levels and the view direction to predict density and color [S3, unofficial][S8].

**Numbered Steps:**
1.  **Initialization:** Initialize $L$ levels of hash tables with trainable embedding vectors [S3, unofficial][S8]. Initialize the occupancy grid [S8]. Initialize the shallow rendering MLP weights [G].
2.  **Feature Query (Hash Encoding):** For a 3D query point $\mathbf{x}$:
    *   For each level $l \in \{1, \dots, L\}$:
        *   Determine the voxel containing $\mathbf{x}$ at resolution $l$ [S8].
        *   Identify the 8 surrounding vertices of this voxel [S3, unofficial][S8].
        *   Retrieve the feature vectors for these 8 vertices from the hash table at level $l$ using the hash function [S3, unofficial][S8].
        *   Perform trilinear interpolation of these 8 vectors to obtain the feature vector $\mathbf{f}_l(\mathbf{x})$ for level $l$ [S3, unofficial][S8].
        *   Formula: $\mathbf{f}_l(\mathbf{x}) = \text{interp}(\mathbf{x}, \Theta_l)$, where $\Theta_l$ is the set of embeddings at level $l$ [S8].
    *   Concatenate the feature vectors from all $L$ levels: $\mathbf{f}_{\text{concat}} = [\mathbf{f}_1(\mathbf{x}); \dots; \mathbf{f}_L(\mathbf{x})]$ [S3, unofficial][S8].
3.  **Neural Prediction:** Pass $\mathbf{f}_{\text{concat}}$ and the view direction $\mathbf{d}$ into the shallow rendering MLP [S3, unofficial][S8].
    *   The MLP predicts the density $\sigma(\mathbf{x})$ and the view-dependent color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S3, unofficial][S8].
4.  **Ray Marching (Rendering):**
    *   Cast a ray $\mathbf{r}(v) = \mathbf{o} + v\mathbf{d}$ from the camera origin $\mathbf{o}$ through the pixel [S8].
    *   Use the occupancy grid to skip empty space along the ray [S8].
    *   Sample points along the ray. For each sample point $\mathbf{x}$, query the hash encoding and MLP to get $\sigma(\mathbf{x})$ and $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S2, S8].
    *   Accumulate color using volume rendering integration [S8]:
        $$ \hat{C}(\mathbf{r}) = \int_{v_n}^{v_f} T(v) \sigma(\mathbf{r}(v)) \mathbf{c}(\mathbf{r}(v), \mathbf{d}) dv $$
        where $T(v) = \exp \left( - \int_{v_n}^{v} \sigma(\mathbf{r}(u)) du \right)$ is the transmittance [S8].
    *   Use advanced ray marching techniques including exponential stepping and sample compaction to optimize the number of samples [S2].
5.  **Training:**
    *   Compute the loss between the rendered pixel color $\hat{C}(\mathbf{r})$ and the ground truth image color [G].
    *   Update the hash table embeddings $\Theta$ via gradient descent [S3, unofficial].
    *   Note: Only the embeddings associated with the neighborhood of sampled points are updated, providing a local constraint that speeds up convergence compared to global weight updates in Vanilla NeRF [S3, unofficial].

**Parameters:**
*   **Levels ($L$):** Typically 16 levels [S8].
*   **Resolutions:** Range from 16 to 2048 across levels [S8].
*   **Feature Dimension ($F$):** Typically 8 [S8].
*   **Hash Table Size ($T_l$):** Varies by level; total storage is dominated by embeddings [S8].
*   **Occupancy Grid Resolution:** 128 [S8].

**Edge Cases and Pitfalls:**
*   **Feature Collision:** Single-factor models (like the baseline Instant NGP) can suffer from feature collision, where different spatial locations map to the same hash index, causing artifacts. Multi-factor models can alleviate this [S5, unofficial].
*   **Precision:** The method uses mixed-precision computation and cache-friendly lookups to maintain performance [S9].
*   **Boundary Conditions:** The hash function must handle coordinate wrapping or clamping correctly to avoid out-of-bounds access in the hash table [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class InstantNGP:
    def __init__(self, num_levels=16, feature_dim=8, hash_table_sizes=None, occupancy_res=128):
        """
        Initialize Instant NGP.
        :param num_levels: Number of resolution levels L.
        :param feature_dim: Dimension F of each feature vector.
        :param hash_table_sizes: List of T_l for each level. If None, defaults are used.
        :param occupancy_res: Resolution of the occupancy grid.
        """
        self.num_levels = num_levels
        self.feature_dim = feature_dim
        
        # Hash table sizes T_l vary per level, typically powers of 2 [G]
        if hash_table_sizes is None:
            self.hash_table_sizes = [2**19, 2**18, 2**17, 2**16, 2**15, 2**14, 2**13, 2**12, 2**11, 2**10, 2**9, 2**8, 2**7, 2**6, 2**5, 2**4]
        else:
            self.hash_table_sizes = hash_table_sizes
            
        self.embeddings = []
        for size in self.hash_table_sizes:
            # Initialize embeddings with small random values
            self.embeddings.append([[(math.random() - 0.5) * 0.01 for _ in range(feature_dim)] for _ in range(size)])
            
        self.occupancy_grid = [[[0.0 for _ in range(occupancy_res)] for _ in range(occupancy_res)] for _ in range(occupancy_res)]
        
        # Shallow MLP weights (simplified fully-fused implementation)
        input_dim = num_levels * feature_dim
        self.mlp_weights = [[(math.random() - 0.5) * 0.1 for _ in range(input_dim + 3)] for _ in range(128)]
        self.mlp_weights_out = [[(math.random() - 0.5) * 0.1 for _ in range(128)] for _ in range(4)]

    def hash_function(self, level, x, y, z):
        """
        Simple hash function to map 3D integer coordinates to hash table index.
        In practice, this is an optimized CUDA kernel.
        """
        p = 2654435761
        h = 0
        h = (h ^ x) * p
        h = (h ^ y) * p
        h = (h ^ z) * p
        return h % self.hash_table_sizes[level]

    def get_features(self, x, y, z):
        """
        Retrieve and interpolate features for a 3D point (x, y, z) across all levels.
        x, y, z are floats in [-1, 1].
        """
        features = []
        for l in range(self.num_levels):
            # Approximate resolution scaling based on typical NGP configuration
            R_l = 2**(l+4) 
            
            # Normalize x, y, z to [0, R_l-1]
            nx = (x + 1) * 0.5 * (R_l - 1)
            ny = (y + 1) * 0.5 * (R_l - 1)
            nz = (z + 1) * 0.5 * (R_l - 1)
            
            # Get integer voxel coordinates
            ix, iy, iz = int(nx), int(ny), int(nz)
            
            # Get fractional parts for interpolation
            fx, fy, fz = nx - ix, ny - iy, nz - iz
            
            # Get 8 neighbors
            neighbors = []
            for dx in [0, 1]:
                for dy in [0, 1]:
                    for dz in [0, 1]:
                        # Wrap coordinates if necessary
                        wx = (ix + dx) % R_l
                        wy = (iy + dy) % R_l
                        wz = (iz + dz) % R_l
                        
                        # Hash to get index
                        idx = self.hash_function(l, wx, wy, wz)
                        neighbors.append(self.embeddings[l][idx])
            
            # Trilinear interpolation
            n000, n001, n010, n011, n100, n101, n110, n111 = neighbors
            n00 = [n000[k]*(1-fx) + n001[k]*fx for k in range(self.feature_dim)]
            n01 = [n010[k]*(1-fx) + n011[k]*fx for k in range(self.feature_dim)]
            n10 = [n100[k]*(1-fx) + n101[k]*fx for k in range(self.feature_dim)]
            n11 = [n110[k]*(1-fx) + n111[k]*fx for k in range(self.feature_dim)]
            n0 = [n00[k]*(1-fy) + n01[k]*fy for k in range(self.feature_dim)]
            n1 = [n10[k]*(1-fy) + n11[k]*fy for k in range(self.feature_dim)]
            result = [n0[k]*(1-fz) + n1[k]*fz for k in range(self.feature_dim)]
            features.append(result)
            
        return [val for feat in features for val in feat]

    def forward(self, points, directions):
        """
        Forward pass for a batch of points and directions.
        points: list of [x, y, z]
        directions: list of [dx, dy, dz]
        """
        sigma_list, color_list = [], []
        for i in range(len(points)):
            x, y, z = points[i]
            feat = self.get_features(x, y, z)
            
            # Simple MLP forward pass (fully-fused equivalent)
            h = [sum(feat[j]*self.mlp_weights[k][j] for j in range(len(feat))) + sum(directions[i][d]*self.mlp_weights[k][len(feat)+d] for d in range(3)) for k in range(128)]
            h = [max(0.0, val) for val in h] # ReLU
            out = [sum(h[j]*self.mlp_weights_out[k][j] for j in range(128)) for k in range(4)]
            
            sigma = 1.0 / (1.0 + math.exp(-out[0]))
            color = [1.0 / (1.0 + math.exp(-c)) for c in out[1:]]
            sigma_list.append(sigma)
            color_list.append(color)
        return sigma_list, color_list

    def render_ray(self, origin, direction, num_samples=128):
        """
        Render a single ray using volume rendering.
        """
        # Generate sample points along the ray
        points = [[origin[0] + direction[0]*t, origin[1] + direction[1]*t, origin[2] + direction[2]*t] for t in range(num_samples)]
        dirs = [direction for _ in range(num_samples)]
        
        sigma, color = self.forward(points, dirs)
        
        # Volume rendering integration
        delta_t = 1.0 / num_samples
        transmittance = [1.0]
        for s in sigma:
            transmittance.append(transmittance[-1] * math.exp(-s * delta_t))
            
        color_accum = [0.0, 0.0, 0.0]
        for i in range(num_samples):
            weight = sigma[i] * delta_t * transmittance[i]
            for c in range(3):
                color_accum[c] += weight * color[i][c]
        
        return color_accum
```

## Subtopics

### [fV-SRN](10456-fv-srn.md)
fV-SRN is an interactive rendering method for compressed Implicit Neural Representations (INRs) that uses a volumetric latent grid and a lightweight MLP to achieve real-time frame rates by fusing network evaluation into shared memory. It differs from its sibling [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md) and the baseline Neurcomp by eliminating global memory access during inference, achieving a 150–200× rendering speedup.

### [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md)
Context-based NeRF Compression (CNC) is a compression framework for multi-resolution Instant-NGP-based NeRFs that utilizes context models to predict probabilities for entropy encoding feature embeddings, quantizes the rendering MLP, and compresses a binary occupancy grid. It achieves significant rate-distortion improvements over prior methods by excavating level-wise and dimension-wise context dependencies to reduce information entropy. Unlike previous methods that rely on pruning and quantization (Deep Compression concept), CNC decreases information uncertainty (entropy) of voxel feature encoding using efficient entropy codecs like Arithmetic Coding.

### Instant-NGP Large-Scale (INGP)
Instant-NGP adapted to a large-scale setting, using a foreground and background network, each with one multi-resolution hash encoding and prediction heads [S12]. Hash map size is $2^{22}$ entries in the foreground network [S12]. INGP training time is 10h for 100k steps, comparable to Switch-NeRF++ (11h for 100k steps), but Switch-NeRF++ outperforms INGP with less training time [S12].

### Instant 3D
Decouples color and density branches of the embedded grid to compress NeRF computations and enhance training efficiency [S13, unofficial]. Training time is 1.6 seconds per scene with 19,000 watts power consumption, achieving a 41-248x speedup compared to traditional NeRF [S13, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is drastically reduced from several hours (Vanilla NeRF) to a few minutes or even seconds per scene [S3, S4, S11, unofficial]. Rendering is real-time or near real-time due to optimized ray marching and hash lookups [S2, S9].
*   **Memory Complexity:** Memory consumption is drastically reduced compared to unique feature vectors per vertex due to embedding sharing via hashing [S3, unofficial]. The total storage is dominated by feature embeddings (>99%) [S8].
*   **Measured Performance:** On the Ignatius dataset (265 images, 1920x1080), Instant-NGP achieved an error of approximately 1 cm [S1]. On the Lego model (800x800, 20,000 iterations), training took 170s on an RTX 3090 [S11, unofficial]. Performance on 2D Images: 34.73 PSNR / 0.906 SSIM; Radiance Field: 32.56 PSNR / 0.958 SSIM [S5, unofficial].
*   **Strengths:** Extremely fast training and rendering; high-quality reconstruction; compact representation.
*   **Limitations:** Can suffer from feature collision in single-factor models [S5, unofficial]; storage can still be significant for very large scenes without compression [S8].
*   **When to Use:** When fast training and real-time rendering are required for neural radiance fields [S9].

## Background
Instant Neural Graphics Primitives (Instant NGP) was introduced by NVIDIA in 2022 [S1, S2, S9]. It is built upon the Tiny-CUDA-nn framework, a self-contained framework designed specifically for training and querying neural networks [S1]. The method was developed to address the slow training and rendering speeds of previous NeRF implementations by leveraging multi-resolution hash encoding and optimized GPU kernels [S2, S9]. It has been widely adopted in the NVlabs framework and influenced many subsequent NeRF variants [S1, S10].

## Sources
[S1] NERF FOR HERITAGE 3D RECONSTRUCTION, https://doi.org/10.5194/isprs-archives-xlviii-m-2-2023-1051-2023, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S5] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S6] NeRF-QA: Neural Radiance Fields Quality Assessment Database, https://doi.org/10.1109/qomex58391.2023.10178625, fetched 2026-10-26
[S7] ScanNeRF: a Scalable Benchmark for Neural Radiance Fields, https://doi.org/10.1109/wacv56688.2023.00088, fetched 2026-10-26
[S8] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
[S9] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S10] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S11] Taichi NeRF (Part 1): Develop and Deploy Instant NGP without writing CUDA | Taichi Docs, https://docs.taichi-lang.org/blog/taichi-instant-ngp, fetched 2026-10-29 (unofficial)
[S12] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
[S13] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
