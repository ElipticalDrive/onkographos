# Instant Neural Graphics Primitives (Instant NGP)
Also called: INGP, InstantNGP, Instant-NGP, iNGP

## Overview
Instant Neural Graphics Primitives (Instant NGP) is a method for accelerating the training and rendering of Neural Radiance Fields (NeRFs) by replacing the large, deep Multi-Layer Perceptron (MLP) of vanilla NeRF with a compact architecture based on multi-resolution learnable hash encodings [S1, S2][S3, unofficial][S9]. It solves the bottleneck of slow convergence and high memory usage inherent in coordinate-based implicit representations [S3, unofficial][S9]. Unlike vanilla NeRF, which updates global weights, Instant NGP uses local constraints where only embeddings near a sampled point are updated, and it employs a fully-fused MLP implementation to maximize GPU cache efficiency [S3, S11, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D query point $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S8]. Training uses a set of images with known camera poses [S1, S2].
*   **Output:** Volume density $\sigma(\mathbf{x})$ and view-dependent color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S8].

**Data Structures:**
1.  **Multi-Resolution Hash Grids:** A hierarchy of $L$ levels [S3, unofficial][S8]. At each level $l \in \{1, \dots, L\}$, a 3D grid of resolution $R_l$ is defined [S3, unofficial][S8]. Instead of storing a feature vector for every vertex, a fixed-size hash table of size $T^l$ maps vertex indices to feature vectors [S3, unofficial][S8].
    *   **Hash Function:** A spatial hashing function maps the integer coordinates of a grid vertex to an index in the hash table [S3, unofficial][S8].
    *   **Feature Embeddings:** Each entry in the hash table stores a trainable feature vector $\boldsymbol{\theta}_{il} \in \mathbb{R}^F$, where $F$ is the feature dimension and $i$ is the hash table index [S8].
    *   **Total Storage:** The feature embeddings account for over 99% of the total storage size [S8].
2.  **Occupancy Grid:** A coarse binary grid used to skip empty space during ray marching [S2, S8].
3.  **Rendering MLP:** A shallow, small neural network (decoder) that takes the concatenated features as input [S3, unofficial][S8].

**Numbered Steps:**

1.  **Initialization:** Initialize $L$ levels of hash tables [S8]. Typical parameters: $L=16$ levels, resolutions ranging from 16 to 2048, feature dimension $F=8$ [S8], and hash table sizes $T^l$ [S8, S12]. (Note: size calculations in sources use $F=2$ [S8]). Initialize the occupancy grid [S8].
2.  **Feature Retrieval (Hash Encoding):** For a 3D query point $\mathbf{x}$:
    *   For each level $l \in \{1, \dots, L\}$:
        *   Identify the voxel containing $\mathbf{x}$ in the grid at level $l$ [S8].
        *   Retrieve the 8 vertex features surrounding $\mathbf{x}$ from the hash table using the spatial hash function [S8].
        *   Perform trilinear interpolation of these 8 features to obtain the level-specific feature vector $\mathbf{f}^l(\mathbf{x})$ [S3, unofficial][S8].
        *   Formula: $\mathbf{f}^l(\mathbf{x}) = \text{interp}(\mathbf{x}, \boldsymbol{\Theta}^l)$, where $\boldsymbol{\Theta}^l$ is the set of embeddings at level $l$ [S8].
    *   Concatenate the features from all levels: $\mathbf{f}_{\text{concat}} = [\mathbf{f}^1(\mathbf{x}); \dots; \mathbf{f}^L(\mathbf{x})]$ [S3, unofficial][S8].
3.  **Density Prediction:** Pass $\mathbf{f}_{\text{concat}}$ through the density branch of the Rendering MLP to predict volume density $\sigma(\mathbf{x})$ [S3, unofficial][S8].
4.  **Color Prediction:** Pass $\mathbf{f}_{\text{concat}}$ and the viewing direction $\mathbf{d}$ (optionally encoded via positional encoding) through the color branch of the Rendering MLP to predict color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S3, unofficial][S8].
5.  **Volume Rendering:** Render the pixel color $\hat{C}(\mathbf{r})$ along a ray $\mathbf{r}(v)$ by accumulating density and color [S8]:
    $$ \hat{C}(\mathbf{r}) = \int_{v_n}^{v_f} T(v) \sigma(\mathbf{r}(v)) \mathbf{c}(\mathbf{r}(v), \mathbf{d}) dv $$
    where transmittance $T(v) = \exp \left( - \int_{v_n}^{v} \sigma(\mathbf{r}(u)) du \right)$ [S8].
6.  **Optimization:** Update the hash table embeddings via gradient descent [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class InstantNGP:
    def __init__(self, num_levels=16, feature_dim=8, hash_table_sizes=None):
        """
        Initialize Instant NGP.
        :param num_levels: Number of resolution levels L.
        :param feature_dim: Dimension F of each feature vector.
        :param hash_table_sizes: List of T^l for each level.
        """
        self.L = num_levels
        self.F = feature_dim
        self.hash_tables = []
        
        # Initialize hash tables for each level
        for l in range(self.L):
            size = hash_table_sizes[l] if hash_table_sizes else 2 ** (16 + l)
            # Embeddings: [T^l, F]
            self.hash_tables.append([[0.0] * self.F for _ in range(size)])
            
        # Shallow Rendering MLP: density and color branches
        input_dim = self.L * self.F
        self.W1 = [[0.0] * 128 for _ in range(input_dim)]
        self.W2 = [[0.0] * 128 for _ in range(128)]
        self.W_density = [0.0] * 128
        self.W_color = [0.0] * 3

        # Occupancy Grid (simplified as a boolean tensor for this example)
        self.occupancy_grid = [[[False] * 128 for _ in range(128)] for _ in range(128)]

    def spatial_hash(self, coords, level):
        """
        Spatial hash function mapping 3D integer coordinates to hash table index [G].
        :param coords: List of 3 integer coordinates.
        :param level: Level index l.
        :return: Hash index.
        """
        p = [73856093, 19349663, 83492791]
        h = 0
        for i, c in enumerate(coords):
            h ^= c * p[i]
        return h % len(self.hash_tables[level])

    def get_features(self, x):
        """
        Retrieve and interpolate features for point x across all levels.
        :param x: List of 3 float coordinates.
        :return: Concatenated features list of length L*F.
        """
        all_features = []
        
        for l in range(self.L):
            # Determine grid resolution for level l
            resolution = 16 * (2 ** l) 
            
            # Map continuous coordinates to grid indices (assumes x in [-1, 1] range [G])
            grid_coords = [int((xi + 1.0) * 0.5 * resolution) for xi in x]
            frac = [(xi + 1.0) * 0.5 * resolution - gc for xi, gc in zip(x, grid_coords)]
            
            # Get 8 neighbors for trilinear interpolation
            neighbors = []
            for dx in [0, 1]:
                for dy in [0, 1]:
                    for dz in [0, 1]:
                        neighbor_coords = [grid_coords[i] + [dx, dy, dz][i] for i in range(3)]
                        neighbor_indices = self.spatial_hash(neighbor_coords, l)
                        neighbors.append(self.hash_tables[l][neighbor_indices])
            
            # Trilinear interpolation weights
            w = [
                (1-frac[0])*(1-frac[1])*(1-frac[2]), frac[0]*(1-frac[1])*(1-frac[2]),
                (1-frac[0])*frac[1]*(1-frac[2]), frac[0]*frac[1]*(1-frac[2]),
                (1-frac[0])*(1-frac[1])*frac[2], frac[0]*(1-frac[1])*frac[2],
                (1-frac[0])*frac[1]*frac[2], frac[0]*frac[1]*frac[2]
            ]
            
            # Weighted sum of 8 neighbors
            interp_feat = [sum(w[k] * neighbors[k][j] for k in range(8)) for j in range(self.F)]
            all_features.append(interp_feat)
            
        return [val for feat in all_features for val in feat]

    def forward(self, x, d):
        """
        Forward pass to predict density and color.
        :param x: Points [3]
        :param d: Directions [3]
        :return: sigma [float], color [list of 3 floats]
        """
        features = self.get_features(x)
        h1 = [max(0.0, sum(features[j] * self.W1[j][k] for j in range(len(features)))) for k in range(128)]
        sigma = 1.0 / (1.0 + math.exp(-sum(h1[k] * self.W_density[k] for k in range(128))))
        h2 = [max(0.0, sum(h1[k] * self.W2[k][m] for k in range(128))) for m in range(128)]
        color = [1.0 / (1.0 + math.exp(-sum(h2[m] * self.W_color[m] for m in range(3))))] * 3
        return sigma, color

    def render_ray(self, ray_o, ray_d, t_near, t_far, num_samples=128):
        """
        Render a single ray using volume rendering.
        """
        # Sample points along the ray
        t_vals = [t_near + i * (t_far - t_near) / (num_samples - 1) for i in range(num_samples)]
        points = [[ray_o[i] + ray_d[i] * t for i in range(3)] for t in t_vals]
        
        # Get density and color
        sigmas, colors = [], []
        for p in points:
            s, c = self.forward(p, ray_d)
            sigmas.append(s)
            colors.append(c)
        
        # Volume rendering accumulation
        dt = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)] + [t_vals[-1] - t_vals[-2]]
        alphas = [1.0 - math.exp(-s * d) for s, d in zip(sigmas, dt)]
        Ts = [1.0]
        for a in alphas[:-1]:
            Ts.append(Ts[-1] * math.exp(-a))
            
        result = [0.0, 0.0, 0.0]
        for a, t, c in zip(alphas, Ts, colors):
            for i in range(3):
                result[i] += a * t * c[i]
        return result
```

**Parameters:**
*   $L$: Number of levels. Typical value: 16 [S8].
*   $F$: Feature vector dimension. Typical value: 8 [S8]. (Note: size calculations in sources use $F=2$ [S8]).
*   Resolutions: Range from 16 to 2048 across levels [S8].
*   Hash Table Size $T^l$: Varies per level, typically $2^{16}$ to $2^{22}$ [S8, S12].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Spatial hashing can cause different vertices to map to the same hash table index, leading to feature interference [S3, unofficial].
*   **Boundary Conditions:** Interpolation at the boundaries of the hash grid or occupancy grid must be handled to avoid artifacts [G].
*   **Memory Usage:** Although reduced compared to dense grids, the hash tables can still consume significant memory, especially for high-resolution levels [S8].

## Subtopics

### [fV-SRN](10456-fv-srn.md)
fV-SRN is an interactive rendering method for compressed Implicit Neural Representations (INRs) that uses a volumetric latent grid and a lightweight MLP to achieve real-time frame rates by fusing network evaluation into shared memory. It differs from its sibling [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md) and the baseline Neurcomp by eliminating global memory access during inference, achieving a 150–200× rendering speedup.

### [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md)
Context-based NeRF Compression (CNC) is a compression framework for multi-resolution Instant-NGP-based NeRFs that utilizes context models to predict probabilities for entropy encoding feature embeddings, quantizes the rendering MLP, and compresses a binary occupancy grid. It achieves significant rate-distortion improvements over prior methods by excavating level-wise and dimension-wise context dependencies to reduce information entropy. Unlike previous methods that rely on pruning and quantization (Deep Compression concept), CNC decreases information uncertainty (entropy) of voxel feature encoding using efficient entropy codecs like Arithmetic Coding.

### Instant-NGP Large-Scale (INGP)
Instant-NGP adapted to a large-scale setting, using a foreground and background network, each with one multi-resolution hash encoding and prediction heads [S12]. Hash map size: $2^{22}$ entries in the foreground network [S12]. INGP training time is 10h for 100k steps, comparable to Switch-NeRF++ (11h for 100k steps) [S12]. Switch-NeRF++ outperforms INGP with less training time [S12].

### Instant 3D
Decouples color and density branches of the embedded grid to compress NeRF computations and enhance training efficiency [S13, unofficial]. Training: 1.6 seconds per scene. Power: 19,000 watts. Speedup: 41-248x compared to traditional NeRF [S13, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Training Time:** Drastically reduced from several hours (vanilla NeRF) to a few minutes or even seconds per scene [S3, S4, S11, unofficial]. For example, 170 seconds on an RTX 3090 for 20,000 iterations on the Lego model [S11, unofficial].
*   **Memory Consumption:** Drastically reduced compared to unique feature vectors per vertex due to embedding sharing via hashing [S3, unofficial]. Feature embeddings account for over 99% of storage [S8].

**Measured Performance:**
*   On the Ignatius dataset (265 images, 1920x1080), Instant-NGP achieved an error of approximately 1 cm [S1].
*   On the Mausoleum dataset, standard deviation of ca 15 cm compared to TLS ground truth [S1].
*   Performance on 2D Images: 34.73 PSNR / 0.906 SSIM [S5, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Extremely fast training and rendering; real-time rendering capability; high-quality reconstruction [S1, S2, S9].
*   **Limitations:** Storage cost can still be high for very large scenes [S8].

**When to Use:**
*   When fast training and real-time rendering are required [S9].

**When Not to Use:**
*   For very large-scale scenes without adaptation (consider Large-Scale INGP) [S12].

## Background
Instant Neural Graphics Primitives (Instant NGP) was introduced by NVIDIA in 2022 [S1, S2, S9]. It was built upon the Tiny-CUDA-nn framework, designed for training and querying neural networks [S1]. The method revolutionized NeRF training by introducing multi-resolution hash encoding, which replaced the large MLP with a compact structure of learnable hash grids [S3, unofficial][S9]. It is used in the NVlabs framework [S1] and has become a baseline for many subsequent NeRF variants [S7, S10].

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
