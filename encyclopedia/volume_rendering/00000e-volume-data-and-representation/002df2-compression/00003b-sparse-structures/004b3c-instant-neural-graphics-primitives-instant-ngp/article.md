# Instant Neural Graphics Primitives (Instant NGP)

Also called: INGP, Instant-NGP (iNGP)

## Overview
Instant Neural Graphics Primitives (Instant NGP) is a high-performance neural radiance field method that utilizes multi-resolution hash encoding to accelerate training and enable real-time rendering [S2, S9]. It replaces the large, deep Multi-Layer Perceptron (MLP) of Vanilla NeRF with a compact structure using multiresolution learnable hashgrids to explicitly encode spatial information, reducing computation cost and improving training stability [S3, unofficial]. Unlike its siblings [SparseGrid](904-sparsegrid.md) and [Hash Grids](936-hash-grids.md) which may use static or simpler hashing, Instant NGP employs a learned parametric multi-resolution hash encoding trained simultaneously with the NeRF model MLPs, allowing embeddings to be shared across vertices to drastically reduce memory consumption while preserving fine detail [S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ training images with known camera poses, a 3D query point $\mathbf{x}$, and a viewing direction $\mathbf{d}$ [G].
*   **Output:** Volume density $\sigma(\mathbf{x})$ and view-dependent color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [G].

**Data Structures:**
1.  **Multi-Resolution Hash Grids:** A hierarchy of $L$ levels [S3, unofficial]. At each level $l \in \{1, \dots, L\}$, a 3D grid of resolution $R_l$ exists [S3, unofficial]. Instead of storing features at every vertex, a fixed-size hash table of size $T_l$ maps vertex indices to feature vectors [S3, unofficial].
    *   **Feature Embeddings ($\Theta$):** A collection of trainable vectors $\Theta = \{\theta_{il} \in \mathbb{R}^F \mid i = 1, \dots, T_l, l = 1, \dots, L\}$, where $F$ is the feature dimension and $T_l$ is the hash table size at level $l$ [S8].
    *   **Hash Function:** A spatial hashing function maps the integer coordinates of a grid vertex to an index in the hash table $\Theta$ for a given level [S3, unofficial][S8].
2.  **Occupancy Grid:** A binary grid used to accelerate rendering by skipping empty space during ray sampling [S8].
3.  **Rendering MLP:** A shallow neural network (decoder) that takes the concatenated features from all levels and predicts $\sigma$ and $\mathbf{c}$ [S3, unofficial][S8].

**Numbered Steps:**
1.  **Initialization:** Define $L$ levels of hash grids with resolutions ranging from low (e.g., 16) to high (e.g., 2048) [S8]. Initialize the feature embeddings $\Theta$ and the Rendering MLP weights [G].
2.  **Feature Retrieval (Encoding):** For a 3D query point $\mathbf{x}$:
    *   For each level $l \in \{1, \dots, L\}$:
        *   Determine the voxel containing $\mathbf{x}$ in the grid at level $l$ [G].
        *   Identify the 8 surrounding vertices of this voxel [G].
        *   Map each vertex's integer coordinates to an index in the hash table for level $l$ using the spatial hash function [S8].
        *   Retrieve the corresponding feature vectors $\theta_{il}$ from $\Theta$ [S8].
        *   Perform trilinear interpolation of these 8 vectors to obtain the feature vector $\mathbf{f}_l(\mathbf{x})$ for level $l$ [S3, unofficial][S8].
    *   Concatenate the feature vectors from all $L$ levels: $\mathbf{f}_{concat} = [\mathbf{f}_1(\mathbf{x}); \dots; \mathbf{f}_L(\mathbf{x})]$ [S3, unofficial][S8].
3.  **Decoding:** Pass $\mathbf{f}_{concat}$ and the viewing direction $\mathbf{d}$ (optionally encoded) into the shallow Rendering MLP to predict density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S3, unofficial][S8].
4.  **Rendering (Volume Integration):** Cast a ray $\mathbf{r}(v) = \mathbf{o} + v\mathbf{d}$ from the camera origin $\mathbf{o}$ [G].
    *   Use the occupancy grid to skip empty space [S8].
    *   Sample points along the ray [G].
    *   Compute transmittance $T(v) = \exp \left( - \int_{v_n}^{v} \sigma(\mathbf{r}(u))du \right)$ and accumulated color $\hat{C}(\mathbf{r}) = \int_{v_n}^{v_f} T(v)\sigma(\mathbf{r}(v))\mathbf{c}(\mathbf{r}(v), \mathbf{d})dv$ [S8].
    *   Advanced ray marching techniques include exponential stepping and sample compaction [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def query_instant_ngp(x, d, hash_tables, mlp, occupancy_grid, num_levels, resolutions, table_sizes, epsilon):
    """
    x: 3D query point (list of 3 floats)
    d: Viewing direction (list of 3 floats)
    hash_tables: List of L lists/arrays, each containing feature vectors indexed by hash
    mlp: Callable that takes concatenated features and direction, returns (sigma, color)
    occupancy_grid: Not used in feature query, used in render_ray
    num_levels: Integer L
    resolutions: List of L integers (R_l)
    table_sizes: List of L integers (T_l)
    epsilon: Transmittance threshold for early ray termination
    """
    features = []
    
    # Step 1: Multi-resolution feature extraction
    for level in range(num_levels):
        res = resolutions[level]
        table = hash_tables[level]
        table_size = table_sizes[level]
        
        # Get voxel coordinates and fractional offsets for x at this resolution
        voxel_coords = [math.floor(x[i] * res) for i in range(3)]
        frac = [x[i] * res - voxel_coords[i] for i in range(3)]
        
        # Get the 8 corner vertices of the voxel
        corners = []
        for i in range(8):
            corner = [voxel_coords[j] + ((i >> j) & 1) for j in range(3)]
            corners.append(corner)
        
        # Retrieve features via hash lookup and interpolate
        corner_features = []
        for corner in corners:
            # Hash the corner coordinates to get index in the hash table for this level
            index = (corner[0] * 73856093 ^ corner[1] * 19349663 ^ corner[2] * 83492791) % table_size
            # Retrieve the feature vector from the hash table
            feat = table[index]
            corner_features.append(feat)
        
        # Trilinear interpolation
        f_l = trilinear_interpolate(corner_features, frac)
        features.append(f_l)
        
    # Concatenate features from all levels
    concat_features = concatenate(features)
    
    # Step 2: Decode
    sigma, color = mlp(concat_features, d)
    
    return sigma, color

def render_ray(ray_origin, ray_direction, hash_tables, mlp, occupancy_grid, num_levels, resolutions, table_sizes, epsilon, delta_v):
    """
    Renders a single pixel by marching along the ray.
    """
    # Use occupancy grid to find valid intervals (non-empty space)
    intervals = get_valid_intervals(ray_origin, ray_direction, occupancy_grid)
    
    total_transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    for interval in intervals:
        # Sample points within the interval (e.g., exponential stepping)
        samples = sample_points(ray_origin, ray_direction, interval)
        
        for sample in samples:
            sigma, color = query_instant_ngp(sample, ray_direction, hash_tables, mlp, occupancy_grid, num_levels, resolutions, table_sizes, epsilon)
            
            # Volume rendering accumulation
            alpha = 1.0 - math.exp(-sigma * delta_v) # delta_v is step size
            weight = total_transmittance * alpha
            accumulated_color = [accumulated_color[i] + weight * color[i] for i in range(3)]
            total_transmittance *= (1.0 - alpha)
            
            if total_transmittance < epsilon:
                break
                
    return accumulated_color

def trilinear_interpolate(feats, frac):
    """Standard 3D trilinear interpolation over 8 corner feature vectors."""
    interp = [0.0] * len(feats[0])
    for i in range(8):
        weight = 1.0
        for j in range(3):
            if (i >> j) & 1:
                weight *= frac[j]
            else:
                weight *= (1.0 - frac[j])
        for k in range(len(feats[0])):
            interp[k] += weight * feats[i][k]
    return interp

def concatenate(features):
    """Concatenate a list of feature vectors into a single vector."""
    return [val for feat in features for val in feat]

def get_valid_intervals(origin, direction, occ_grid):
    """Returns list of [v_near, v_far] intervals where the ray intersects occupied voxels."""
    # Standard occupancy grid ray traversal (e.g., Amanatides & Woo)
    # Returns intervals based on occ_grid occupancy flags
    return [[0.0, 100.0]] # Placeholder for standard grid traversal logic

def sample_points(origin, direction, interval):
    """Returns evenly spaced points along the ray within the given interval."""
    # Standard uniform or exponential sampling
    return [origin[i] + direction[i] * (interval[0] + t * (interval[1] - interval[0])) for t in [0.0, 0.25, 0.5, 0.75, 1.0] for i in range(3)]
```

**Parameters:**
*   **$L$ (Levels):** Number of resolution levels. Typical value: 16 [S8].
*   **Resolutions:** Range from 16 to 2048 [S8].
*   **$F$ (Feature Dimension):** Dimension of each feature vector. Typical value: 8 [S8]. (Note: One source mentions FP32 representation with dimension 2 for specific size calculations, but 8 is cited as the typical value in Sec 4.1 of the compression paper) [S8].
*   **$T_l$ (Hash Table Size):** Size of the feature embedding set at level $l$. Determined by the hash map size (e.g., $2^{22}$ for foreground networks in large-scale variants) [S8, S12].
*   **Occupancy Grid Resolution:** Typical value: 128 [S8].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Since embeddings are shared via hashing, different spatial locations may map to the same feature vector, causing "feature collision" artifacts [S5, unofficial]. Multi-factor models can alleviate this [S5, unofficial].
*   **Precision:** The method relies on mixed-precision computation and cache-friendly lookups; improper handling of FP16/FP32 transitions can degrade quality [S9].
*   **Empty Space:** The occupancy grid accelerates rendering by skipping empty space during ray sampling [S8].

## Subtopics

### [fV-SRN](10456-fv-srn.md)
fV-SRN is an interactive rendering method for compressed Implicit Neural Representations (INRs) that uses a volumetric latent grid and a lightweight MLP to achieve real-time frame rates by fusing network evaluation into shared memory. It differs from its sibling [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md) and the baseline Neurcomp by eliminating global memory access during inference, achieving a 150–200× rendering speedup.

### [Context-based NeRF Compression (CNC)](16592-context-based-nerf-compression-cnc.md)
Context-based NeRF Compression (CNC) is a compression framework for multi-resolution Instant-NGP-based NeRFs that utilizes context models to predict probabilities for entropy encoding feature embeddings, quantizes the rendering MLP, and compresses a binary occupancy grid. It achieves significant rate-distortion improvements over prior methods by excavating level-wise and dimension-wise context dependencies to reduce information entropy. Unlike previous methods that rely on pruning and quantization (Deep Compression concept), CNC decreases information uncertainty (entropy) of voxel feature encoding using efficient entropy codecs like Arithmetic Coding.

### Instant-NGP Large-Scale (INGP)
Instant-NGP adapted to a large-scale setting, using a foreground and background network, each with one multi-resolution hash encoding and prediction heads [S12]. The hash map size is set to $2^{22}$ entries in the foreground network [S12]. INGP training time is 10h for 100k steps, comparable to Switch-NeRF++ (11h for 100k steps), though Switch-NeRF++ outperforms INGP with less training time [S12].

### Instant 3D
Decouples color and density branches of the embedded grid to compress NeRF computations and enhance training efficiency [S13, unofficial]. Training time is 1.6 seconds per scene with 19,000 watts power consumption, achieving a 41-248x speedup compared to traditional NeRF [S13, unofficial].

## Operating characteristics
*   **Time Complexity:** Training convergence is reduced from several hours (Vanilla NeRF) to a few minutes or even seconds per scene [S3, S4, S11, unofficial]. On the Lego model (800x800 resolution, 20,000 iterations), training took 170s on an RTX 3090 [S11, unofficial].
*   **Memory Complexity:** Memory consumption is drastically reduced compared to unique feature vectors per vertex due to embedding sharing via hashing [S3, unofficial]. The total storage includes feature embeddings (accounting for over 99% of storage size), the occupancy grid, and the rendering MLP [S8].
*   **Performance:** On the Ignatius dataset (265 images, 1920x1080 px), Instant-NGP achieved an error of approximately 1 cm [S1]. On the Mausoleum dataset, it showed a standard deviation of ca 15 cm compared to TLS ground truth [S1].
*   **Strengths:** Extremely fast training and rendering; real-time rendering capability; continuous representation avoiding blocky artifacts of voxel grids [S3, unofficial][S9].
*   **Limitations:** Storage cost remains high for very large scenes because feature embeddings account for over 99% of the total size [S8]. Feature collisions can occur when different spatial locations map to the same hash index [S5, unofficial].
*   **When to use:** When fast training and real-time rendering are required, and scene size is moderate to large but fits within GPU memory constraints for the hash tables [G].
*   **When not to use:** When extreme compression is needed without context models, or for scenes where feature collisions significantly degrade quality without multi-factor extensions [G].

## Background
Instant Neural Graphics Primitives (Instant NGP) was introduced by NVIDIA researchers (Müller et al., 2022) [S1, S8]. It was built upon the Tiny-CUDA-nn framework, a self-contained framework designed specifically for training and querying neural networks [S1]. The method was developed to address the slow training and inference speeds of original NeRFs by replacing the deep MLP with a multi-resolution hash encoding [S3, unofficial][S9]. It has been widely used in the NVlabs framework and influenced many subsequent neural rendering methods [S1, S10].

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
