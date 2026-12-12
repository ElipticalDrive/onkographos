# Multi-resolution Hash Encoding

Also called: Hash Grid Encoding, INGP Hash Encoding, Instant Neural Graphics Primitives encoding, Instant-NGP Hash Encoding, Instant-NGP Multiresolution Hash Encoding, NGP hash encoding

## Overview
Multi-resolution Hash Encoding (MHE) is a learnable feature representation that maps 3D spatial coordinates to high-dimensional embeddings using a hierarchy of sparse hash tables, replacing the computationally expensive positional encoding and deep MLPs of standard Neural Radiance Fields (NeRF) [S1][S3, S13, unofficial]. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by transforming heavy MLP inference into efficient, hardware-optimized hash table lookups and trilinear interpolation [S1][S13, unofficial][S16]. Unlike dense voxel grids which scale cubically with resolution, MHE uses spatial hashing to store only relevant features, allowing arbitrary quality adjustment via table size while maintaining comparable reconstruction quality with significantly fewer parameters [S13, unofficial][S18].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point coordinate $x \in \mathbb{R}^3$ (and optionally a viewing direction $d \in \mathbb{R}^3$) [S1][S12, unofficial].
*   **Output:** A concatenated feature vector $F \in \mathbb{R}^{L \cdot F}$, where $L$ is the number of resolution levels and $F$ is the feature dimension per level [S7, S13, unofficial]. This vector is typically fed into a small "decoder" MLP to predict density and color [S1][S7, S12, unofficial].

**Data Structures:**
The representation consists of $L$ hash tables, one for each resolution level $l \in \{1, \dots, L\}$ [S7, S21, unofficial].
*   **Hash Table $H_l$:** A 1D array of size $T_l$ (hash table capacity) [S7, S12, unofficial].
*   **Entry Layout:** Each entry stores a learnable feature vector of dimension $F$ [S7, unofficial].
*   **Precision:** Entries are typically stored in half-precision (2 bytes) for performance, with a master copy in full precision for optimizer updates [S18].
*   **Total Parameters:** $L \times T_l \times F$ [S7, unofficial].

**Parameters:**
*   $L$: Number of levels. Default: 16 [S7, unofficial].
*   $T_l$: Hash table size per level. Default: $2^{19}$ [S7, unofficial]. Performance remains constant for $T \le 2^{19}$; beyond this, L2 cache limits (e.g., 6 MB on RTX 3090) cause performance drops [S18].
*   $F$: Feature dimension per level. Default: 4 [S7, unofficial]. Optimal trade-off on tested GPUs is often $F=2$ [S18].
*   $N_{min}$: Coarsest resolution. Default: 16 [S6][S21, unofficial].
*   $N_{max}$: Finest resolution. Default: 2048 [S6].
*   $\pi_i$: Prime numbers for hashing. Common values: $(1, 2654435761, 805459861)$ [S12, unofficial] or $(73856093, 19349663, 83492791)$ [S13, unofficial].

**Algorithm:**

1.  **Resolution Calculation:**
    For each level $l$, calculate the grid resolution $N_l$. The resolution grows geometrically between $N_{min}$ and $N_{max}$ [S6][S12, unofficial]:
    $$ N_l = \lfloor N_{min} \cdot b^{l-1} \rfloor $$
    where the base $b$ is:
    $$ b = \left( \frac{N_{max}}{N_{min}} \right)^{\frac{1}{L-1}} $$
    Alternatively, some implementations use $b = 2^{\frac{\log_2(N_{max}/N_{min})}{L}}$ [S6].

2.  **Voxel Corner Identification:**
    For a given input point $x$ and level $l$:
    *   Scale the point by the resolution: $x' = x \cdot N_l$ [S6][S12, unofficial].
    *   Compute the lower corner indices (floor): $c_l = \lfloor x' \rfloor$ [S6][S12, unofficial].
    *   Compute the upper corner indices (ceil): $d_l = \lceil x' \rceil$ [S6][S12, unofficial].
    *   The point $x$ lies within a voxel defined by the 8 corners with integer coordinates in $\{c_{l,i}, d_{l,i}\}$ for $i \in \{x, y, z\}$ [S6][S12, unofficial].

3.  **Hashing:**
    Map each corner coordinate $(i, j, k)$ to a hash table index using a spatial hash function $h$ [S12, S13, unofficial]:
    $$ h(i, j, k) = (i \cdot \pi_1 \oplus j \cdot \pi_2 \oplus k \cdot \pi_3) \mod T_l $$
    where $\oplus$ is bitwise XOR and $\pi_1, \pi_2, \pi_3$ are large primes [S12, unofficial]. If $N_l^3 \le T_l$, a direct one-to-one mapping may be used instead of hashing [S6].

4.  **Feature Retrieval:**
    Retrieve the $F$-dimensional feature vectors $v_{c,d} \in \mathbb{R}^F$ from hash table $H_l$ for all 8 corners using the computed indices [S12, S13, unofficial].

5.  **Trilinear Interpolation:**
    Compute the relative position of $x$ within the voxel to determine interpolation weights. Let $w = x' - c_l$ (the fractional part) [S13, unofficial].
    The interpolated feature $f_l \in \mathbb{R}^F$ for level $l$ is obtained by trilinearly interpolating the 8 corner features based on $w$ [S6][S12, unofficial][S16].
    *Note:* Some variants use a second-order continuous interpolation weight function $d(x) = 6x^5 - 15x^4 + 10x^3$ to improve continuity [S6].

6.  **Concatenation:**
    Concatenate the interpolated features from all $L$ levels to form the final encoding vector $F$ [S7, S12, unofficial][S14]:
    $$ F = [f_1; f_2; \dots; f_L] \in \mathbb{R}^{L \cdot F} $$

7.  **Decoding (Optional Context):**
    The vector $F$ is concatenated with auxiliary inputs (e.g., view direction encoded via Spherical Harmonics or Fourier features) and passed to a small MLP (e.g., 2 layers, 64 hidden units) to predict density $\sigma$ and color $c$ [S2][S12, unofficial][S19].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def multi_resolution_hash_encode(x, L, N_min, N_max, T, F, primes, hash_tables):
    """
    Computes the multi-resolution hash encoding for a single 3D point.
    
    Args:
        x: numpy array of shape (3,), input 3D coordinate.
        L: int, number of resolution levels.
        N_min: float, coarsest grid resolution.
        N_max: float, finest grid resolution.
        T: int, hash table size (capacity) per level.
        F: int, feature dimension per level.
        primes: tuple of 3 ints, prime numbers for hashing (pi1, pi2, pi3).
        hash_tables: list of L numpy arrays, each of shape (T, F), storing learnable features.
        
    Returns:
        F_enc: numpy array of shape (L * F,), concatenated feature vector.
    """
    pi1, pi2, pi3 = primes
    b = (N_max / N_min) ** (1.0 / (L - 1))
    
    features = []
    
    for l in range(L):
        # 1. Calculate resolution for this level
        N_l = int(np.floor(N_min * (b ** l)))
        
        # 2. Scale point and find voxel corners
        x_scaled = x * N_l
        c = np.floor(x_scaled).astype(int) # Lower corner (i, j, k)
        d = np.ceil(x_scaled).astype(int)  # Upper corner
        
        # 3. Compute fractional position for interpolation weights
        w = x_scaled - c
        wx, wy, wz = w[0], w[1], w[2]
        
        # 4. Retrieve features from 8 corners
        corner_features = np.zeros((8, F))
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    idx = ix + 2 * iy + 4 * iz
                    cx = c[0] if ix == 0 else d[0]
                    cy = c[1] if iy == 0 else d[1]
                    cz = c[2] if iz == 0 else d[2]
                    
                    # Hash function
                    hash_idx = (cx * pi1 ^ cy * pi2 ^ cz * pi3) % T
                    
                    # Retrieve feature from hash table
                    corner_features[idx] = hash_tables[l][hash_idx]
                    
        # 5. Trilinear Interpolation
        # Weights for the 8 corners based on w
        weights = np.zeros(8)
        weights[0] = (1-wx)*(1-wy)*(1-wz)
        weights[1] = wx*(1-wy)*(1-wz)
        weights[2] = (1-wx)*wy*(1-wz)
        weights[3] = wx*wy*(1-wz)
        weights[4] = (1-wx)*(1-wy)*wz
        weights[5] = wx*(1-wy)*wz
        weights[6] = (1-wx)*wy*wz
        weights[7] = wx*wy*wz
        
        f_l = np.dot(weights, corner_features)
        features.append(f_l)
        
    # 6. Concatenate
    F_enc = np.concatenate(features)
    return F_enc
```

## Subtopics

### [Tetrahedron Property Querying via Instant-NGP](4935-tetrahedron-property-querying-via-instant-ngp.md)
Queries tetrahedron centers using Instant-NGP structures to map point-based fields to volume primitives, handling Delaunay topological changes by using centroids/circumcenters and radius-based downweighting. Choose when converting point clouds to tetrahedral volumes.

### [Multi-resolution Hash Encoding with Simplex Structure](9584-multi-resolution-hash-encoding-with-simplex-structure.md)
Replaces hypercube grids with simplex structures and barycentric interpolation to avoid memory inefficiency of dense grids for simplicial domains. Choose for simplicial mesh domains.

### [Global Preconditioner for Encoder-Induced Metric](11747-global-preconditioner-for-encoder-induced-metric.md)
Applies a fixed linear transformation to isotropize the encoder-induced metric, reducing condition number to 1 without globally rescaling. Choose when anisotropic feature scaling degrades optimization.

### [DWTNeRF](11913-dwtnerf.md)
Adds Discrete Wavelet Transform loss and multi-head attention to Instant-NGP for few-shot NeRF, avoiding architectural changes to the base MLP. Choose for sparse-view reconstruction.

### [Standard Multi-resolution Hash Encoding](13152-standard-multi-resolution-hash-encoding.md)
Foundational CUDA-accelerated method providing base multi-resolution hash lookups with trilinear interpolation. Choose as the baseline encoder.

### [MF-NeRF Mixed-Feature Hash Encoding](13261-mf-nerf-mixed-feature-hash-encoding.md)
Shares features across consecutive resolution grids in a single hash table to reduce memory, assuming overlapping grids exhibit analogous feature distributions. Choose for memory-constrained training.

### [Hash-Frequency Encoding](13636-hash-frequency-encoding.md)
Combines hash encoding with frequency levels to stabilize reconstruction on sparse views, avoiding floaters. Choose when hash-only baselines degrade on sparse inputs.

### [Hashed 3D Representations](16815-hashed-3d-representations.md)
Family decoupling spatial indexing from neural networks using compact structures like triplanes, providing differentiable interpolation. Choose when explicit 3D coordinates are unnecessary.

### [Multi-Resolution Feature Grids with MLP Decoder](19643-multi-resolution-feature-grids-with-mlp-decoder.md)
Explicitly conditions an MLP decoder on concatenated features from all resolution levels rather than using hash encoding solely as positional input. Choose when explicit MLP conditioning on multi-scale grids is needed.

### HashNeRF Variant 4
Pipeline using linear layers with ReLU and concatenated input views, achieving PSNR 27.12 at 319.669 training time, outperforming variants at 1,000 iterations [S24, unofficial]. Choose for low-cost NeRF training.

### F-Hash
Extension to 4D using Tesseract grids and collision-free minimal perfect hashing, achieving 10–100× faster convergence and 9.5–55.2× compression [S25, unofficial]. Choose for 4D scientific volume data.

### Canonical Network with Multi-resolution Hash Encoding
Maps 3D coordinates to scalar density for X-ray imaging, eliminating view-dependency and color output, representing density as continuous $\Theta(x,y,z)$ [S26, unofficial]. Choose for monochromatic dynamic tomography.

### Hybrid Encoding
Concatenates view encoding with all-but-the-first-dimension of hash encoding for the color MLP, while using only the first dimension for the density MLP [S27, unofficial]. Choose when separating density and color feature dependencies is beneficial.

## Operating characteristics
*   **Time Complexity:** Hash table lookups are $O(1)$ [S17, unofficial]. Training is 1000–10000× faster than vanilla NeRF, converging in 2–5 minutes on a single GPU [S1][S15, unofficial]. Rendering is >3000× faster than NeRF [S15, unofficial].
*   **Memory Complexity:** Memory usage is proportional to $L \cdot T \cdot F$ [S12, unofficial]. For $T=2^{19}, L=16, F=4$, parameters are ~12.6M [S12, unofficial]. Training memory is >12× rendering memory due to activations and optimizer states [S5].
*   **Performance:** On NeRF Synthetic (Blender), PSNR = 32.6 ± 0.4 dB [S1]. On Mip-NeRF 360, PSNR = 26.4 ± 0.6 dB [S1]. Rendering speed is ~2.4 FPS on A100 at 1080p [S1].
*   **Strengths:** Extremely fast training, high-quality details, compact representation [S1][S17, unofficial].
*   **Limitations:** Moderate surface accuracy compared to SDF-based methods (e.g., NeuS) [S1]. Hash collisions can degrade quality if $T$ is too small or scene is large [S7, unofficial]. Performance drops if hash table size exceeds L2 cache limits (~6 MB for $2 \cdot T \cdot F$ on RTX 3090) [S18].
*   **When to use:** Rapid prototyping, real-time rendering, resource-constrained training [S1].
*   **When not to use:** Applications requiring explicit, high-precision surface geometry [S1].

## Background
Multi-resolution Hash Encoding was introduced by Müller et al. in the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" (2022) [S1, S18]. It was developed to address the slow training and rendering speeds of original NeRFs, which relied on large, deep MLPs [S3, unofficial]. By replacing the MLP's positional encoding with learnable hash grids, it leveraged GPU-optimized hash lookups to accelerate computation [S1]. The method has since become a standard baseline for fast neural rendering and is used in various applications including medical imaging [S10], agricultural 3D reconstruction [S14], and dynamic tomography [S26, unofficial].

## Sources
[S1] Neural Rendering Techniques, https://doi.org/10.5281/zenodo.19614729, fetched 2026-10-26
[S2] Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://doi.org/10.52202/075280-2853, fetched 2026-10-26
[S3] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S4] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
[S6] Multi-scale hash encoding based neural geometry representation, https://doi.org/10.1007/s41095-023-0340-x, fetched 2026-10-26
[S7] SCALAR-NeRF: SCAlable LARge-scale Neural Radiance Fields for Scene Reconstruction, https://arxiv.org/abs/2311.16657v1, fetched 2026-10-26 (unofficial)
[S8] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
[S9] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S10] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S11] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S12] MF-NeRF: Memory Efficient NeRF with Mixed-Feature Hash Table, https://core.ac.uk/download/564091854.pdf, fetched 2026-10-27 (unofficial)
[S13] [2022 arxiv] Instant Neural Graphics Primitives with a Multiresolution Hash Encoding, https://github.com/gusdlf93/Paper_Survey/issues/16, fetched 2026-10-27 (unofficial)
[S14] High-fidelity 3D Reconstruction of Plants using Neural Radiance Field, https://arxiv.org/abs/2311.04154v1, fetched 2026-10-27
[S15] NEPHELE: A Neural Platform for Highly Realistic Cloud Radiance Rendering, https://arxiv.org/abs/2303.04086v1, fetched 2026-10-27 (unofficial)
[S16] MixRT: Mixed Neural Representations For Real-Time NeRF Rendering, https://doi.org/10.1109/3dv62453.2024.00087, fetched 2026-10-27
[S17] PDF Instant Neural Graphics Primitives with a Multiresolution Hash Encoding, https://neural-representation.github.io/files/ingp.pdf, fetched 2026-10-28 (unofficial)
[S18] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
[S19] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
[S20] Learning Neural Volumetric Representations of Dynamic Humans in Minutes, https://doi.org/10.1109/cvpr52729.2023.00846, fetched 2026-10-30
[S21] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
[S22] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S23] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S24] Low-Cost Neural Radiance Fields, https://doi.org/10.48550/arxiv.2605.09312, fetched 2026-10-26 (unofficial)
[S25] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S26] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
[S27] DWTNeRF: Boosting Few-shot Neural Radiance Fields via Discrete Wavelet Transform, https://arxiv.org/abs/2501.12637v3, fetched 2026-10-27 (unofficial)
