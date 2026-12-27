# Instant Neural Graphics Primitives (InstantNGP) Hash Encoding

Also called: Hash Encodings, HashGrid Encoding, Instant NGP encoding, Instant-NGP Hash Encoding

## Overview
InstantNGP Hash Encoding is a parametric positional encoding method that maps continuous spatial coordinates to high-dimensional feature vectors using a multi-resolution hierarchy of sparse hash tables [S6, unofficial]. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by replacing computationally expensive deep MLP inference with efficient, hardware-optimized hash table lookups and trilinear interpolation [S6, unofficial][S13, unofficial]. It replaces dense voxel grids with spatial hashing to store only relevant features, allowing arbitrary quality adjustment via table size while maintaining comparable reconstruction quality with significantly fewer parameters [S6, unofficial][S13, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A batch of $B$ input coordinates $\mathbf{x} \in \mathbb{R}^D$, where $D$ is typically 3 for spatial position [S6, unofficial]. Values are expected to be normalized to the range $[0, 1]$ [S14, unofficial][S7, unofficial].
*   **Output:** A concatenated feature vector $\mathbf{y} \in \mathbb{R}^{L \cdot C}$, where $L$ is the number of resolution levels and $C$ is the number of feature channels per level [S8][S14, unofficial].

**Data Structures:**
The encoding relies on a set of $L$ hash tables [S6, unofficial][S18]. The memory layout is optimized for GPU cache usage:
1.  **Embeddings (`grids`):** A flattened 1D array of shape $[sO, C]$, where $sO = \sum_{l=0}^{L-1} \text{hashmap\_size}_l$ is the total capacity [S7, unofficial][S14, unofficial]. Entries are stored at half precision (2 bytes) for performance, with a master copy in full precision for stable mixed-precision updates [S6, unofficial][S18].
2.  **Offsets (`offsets`):** An integer array of size $L+1$. `offsets[l]` is the starting index in the `grids` array for level $l$ [S7, unofficial][S14, unofficial]. The size of the hash table for level $l$ is `hashmap_size_l = offsets[l+1] - offsets[l]`.
3.  **Primes:** A static array of unique large primes used for hashing. For $D=3$, the primes are $\pi_1 = 1$, $\pi_2 = 2,654,435,761$, and $\pi_3 = 805,459,861$ [S5, unofficial][S18].

**Parameters:**
*   $L$: Number of resolution levels. Typical value: 16 [S6, unofficial][S18].
*   $T$: Maximum number of entries per level (hash table size). Range: $2^{14}$ to $2^{24}$ [S6, unofficial][S18].
*   $C$: Number of feature channels per level. Typical value: 2 [S6, unofficial][S18]. Supported values: 1, 2, 4, 8 [S14, unofficial][S7, unofficial].
*   $N_{\min}$: Coarsest resolution. Typical value: 16 [S6, unofficial][S18].
*   $N_{\max}$: Finest resolution. Typical range: $[512, 524288]$ [S6, unofficial][S18].
*   $H$: Base resolution. Grid size at level 0 is $H$ [S17, unofficial][S14, unofficial].
*   $S$: Scale factor exponent. Controls exponential resolution growth [S14, unofficial][S7, unofficial].

**Numbered Steps:**
1.  **Input Validation:** Check if any input coordinate is outside $[0, 1]$. If so, set outputs to 0 and return (gradients initialized to 0) [S7, unofficial][S14, unofficial].
2.  **Level Iteration:** Iterate over each resolution level $l$ from $0$ to $L-1$ [S6, unofficial].
3.  **Scale Calculation:** Compute the scale factor for the current level:
    $$ \text{scale} = \exp_2(l \cdot S) \cdot H - 1.0 $$
    The resolution is then $R_l = \lceil \text{scale} \rceil + 1$ [S7, unofficial][S14, unofficial].
4.  **Grid Coordinate Mapping:** Map input $\mathbf{x}$ to continuous grid coordinates $\mathbf{pos}$:
    $$ \text{pos}[d] = \mathbf{x}[d] \cdot \text{scale} + 0.5 $$
    The offset of 0.5 staggers scales to prevent spurious alignment of fractional coordinates [S5, unofficial][S17, unofficial].
5.  **Integer and Fractional Parts:** Compute integer grid coordinates $\text{pos\_grid}$ and fractional remainders $\text{pos}$:
    $$ \text{pos\_grid}[d] = \lfloor \text{pos}[d] \rfloor $$
    $$ \text{pos}[d] = \text{pos}[d] - \text{pos\_grid}[d] $$
    [S7, unofficial][S17, unofficial].
6.  **Corner Iteration:** Iterate over all $2^D$ corners of the voxel defined by $\text{pos\_grid}$ [S7, unofficial]. For each corner index $idx \in [0, 2^D - 1]$:
    a. **Local Coordinate and Weight:** Determine the local grid coordinate $\text{pos\_grid\_local}$ and interpolation weight $w$. For each dimension $d$:
       - If bit $d$ of $idx$ is 0: $\text{pos\_grid\_local}[d] = \text{pos\_grid}[d]$ and weight factor is $(1 - \text{pos}[d])$ [S7, unofficial].
       - If bit $d$ of $idx$ is 1: $\text{pos\_grid\_local}[d] = \text{pos\_grid}[d] + 1$ and weight factor is $\text{pos}[d]$ [S7, unofficial].
       - $w = \prod_{d=0}^{D-1} \text{weight factor}_d$ [S15, unofficial][S17, unofficial].
    b. **Hash Index Calculation:** Map the local grid coordinate to a hash table index using the spatial hash function:
       $$ h(\text{pos\_grid\_local}) = \left( \bigoplus_{i=0}^{D-1} (\text{pos\_grid\_local}[i] \times \pi_i) \right) \pmod{\text{hashmap\_size}} $$
       where $\oplus$ is bitwise XOR and $\pi_i$ are the primes [S5, unofficial][S18].
       The final index in the flattened `grids` array for channel $ch$ is:
       $$ \text{index} = (h(\text{pos\_grid\_local}) \times C) + ch $$
       [S7, unofficial][S17, unofficial].
    c. **Feature Lookup and Accumulation:** Fetch the feature vector from `grids[l][index]` and accumulate into the level's output feature $\text{enc}(\mathbf{x}, l)$ weighted by $w$ [S18][S7, unofficial].
7.  **Concatenation:** Concatenate the interpolated feature vectors from all $L$ levels to form the final encoded input $\mathbf{y}$ [S8][S18].

**Formulas:**
*   Grid coordinate mapping: $\text{pos}[d] = \mathbf{x}[d] \cdot \text{scale} + 0.5$
*   Integer and fractional parts: $\text{pos\_grid}[d] = \lfloor \text{pos}[d] \rfloor$, $\text{pos}[d] = \text{pos}[d] - \text{pos\_grid}[d]$
*   Hash index: $h = \left( \bigoplus_{i=0}^{D-1} (\text{pos\_grid\_local}[i] \times \pi_i) \right) \pmod{\text{hashmap\_size}}$
*   Trilinear interpolation: $\mathbf{f}(\mathbf{x}) = \sum_{v \in \text{corners}} w_v \cdot \mathbf{F}_l[v]$

**Edge Cases and Pitfalls:**
*   **Out-of-bounds inputs:** Coordinates outside $[0, 1]$ must be clamped or rejected; the forward pass outputs 0 and the backward pass returns immediately [S7, unofficial][S14, unofficial].
*   **Hash collisions:** At fine scales, collisions are inevitable. The method relies on the neural network and gradient-based optimization to disambiguate them; colliding gradients average, allowing the largest gradients (most relevant to the loss) to dominate [S6, unofficial][S18]. Reducing table size too much causes visible artifacts [S12, unofficial][S1, unofficial].
*   **Precision and performance:** Atomic addition on half-precision entries is slow on GPUs; implementations use `__half2` vectorization when $C$ is even, falling back to scalar operations otherwise [S7, unofficial][S17, unofficial]. Performance drops significantly if $2 \cdot L \cdot T$ exceeds the GPU L2 cache capacity (e.g., 6 MB on RTX 3090) [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

def hash_grid_forward(x, grids, offsets, L, C, D, H, S):
    """
    x: input coordinate vector of size D, normalized to [0, 1]
    grids: list of L flattened feature arrays
    offsets: list of L+1 integers, cumulative hash table sizes
    L: number of resolution levels
    C: feature channels per level
    D: input dimensionality
    H: base resolution
    S: scale factor exponent
    """
    concatenated_features = []
    
    for l in range(L):
        scale = (2.0 ** (l * S)) * H - 1.0
        hashmap_size = offsets[l+1] - offsets[l]
        
        # Map to grid space
        pos = [x[d] * scale + 0.5 for d in range(D)]
        pos_grid = [math.floor(p) for p in pos]
        frac = [p - math.floor(p) for p in pos]
        
        level_feat = [0.0] * C
        
        # Iterate over 2^D voxel corners
        for idx in range(1 << D):
            w = 1.0
            local_grid = [0] * D
            
            for d in range(D):
                if (idx >> d) & 1:
                    w *= frac[d]
                    local_grid[d] = pos_grid[d] + 1
                else:
                    w *= (1.0 - frac[d])
                    local_grid[d] = pos_grid[d]
            
            # Hash lookup
            hash_val = 0
            for i in range(D):
                hash_val ^= local_grid[i] * PRIMES[i]
            base_idx = (hash_val % hashmap_size) * C
            
            # Accumulate weighted features
            for ch in range(C):
                level_feat[ch] += w * grids[l][base_idx + ch]
                
        concatenated_features.extend(level_feat)
        
    return concatenated_features
```

## Subtopics

### [HashNeRF Parameters](3068-hashnerf-parameters.md)
Defines configuration and hyperparameters for training NeRFs with InstantNGP hash encoding. Differs from standard NeRF by using sparse multi-resolution storage to accelerate training. Choose when targeting fast convergence on consumer hardware.

### [Progressive Training](9142-progressive-training.md)
Strategy that gradually activates higher resolution levels during training. Differs from simultaneous multi-resolution training by freezing finer grids until activation. Choose when training instability or view inconsistency occurs.

### [Dense Grid Encoding](9335-dense-grid-encoding.md)
Maps coordinates to feature vectors using regular, dense grids instead of hashing. Differs by trading larger memory footprint for smaller computational cost per sample. Choose when scene bounds are tightly constrained and memory is abundant.

### [ACORN](9336-acorn.md)
Hybrid implicit-explicit representation using adaptive octrees of active blocks. Differs by requiring no additional feature storage for latent codes and supporting multiscale pruning. Choose when balancing memory efficiency and computational speed for complex signals.

### [Multi-resolution Hash Encoding](10200-multi-resolution-hash-encoding.md)
General learnable feature representation using sparse hash tables across resolutions. Differs by replacing positional encoding and deep MLPs with hardware-optimized lookups. Choose when accelerating NeRF training and reducing memory bottlenecks.

### [RHINO](10245-rhino.md)
Regularization framework that restores interpolation quality via an analytical coordinate transformation. Differs by rebuilding the connection between input space and network output to ensure spectral bias. Choose when discontinuous interpolation causes noise in unsampled regions.

### [HollowNeRF Saliency Grid Weighting](10745-hollownerf-saliency-grid-weighting.md)
Collision mitigation technique learning a 3D probability distribution to weight fetched features. Differs by shuffling collisions to let important features dominate shared buckets. Choose when hash collisions introduce artifacts in dense regions.

### [TetraHashGridEncode](13232-tetrahashgridencode.md)
Differentiable hash grid encoding using tetrahedral decomposition for interpolation. Differs by replacing trilinear interpolation with barycentric interpolation over fixed tetrahedra. Choose when higher-order smoothness or specific gradient properties are required.

### [Vanishing Point Aided Hash-Frequency Encoding](13623-vanishing-point-aided-hash-frequency-encoding.md)
Combines multi-resolution hash encoding with deterministic frequency encoding aligned to scene structure. Differs by adding structural frequency features to improve generalizability. Choose when reconstructing from sparse 360° inputs or imperfect centering.

### [Instant Neural Graphics Primitives with a Hash Encoding](15672-instant-neural-graphics-primitives-with-a-hash-encoding.md)
The core method that drastically reduces NeRF training time to minutes. Differs by replacing traditional positional encoding with a multi-resolution hash grid. Choose for interactive rendering and rapid prototyping.

### [Spatially-Adaptive Hash Encoding](19095-spatially-adaptive-hash-encoding.md)
Learned encoding that dynamically selects its basis by masking features per resolution. Differs by splitting grids into SDF and spatial mask components to balance detail and noise. Choose when fixed resolutions introduce artifacts in smooth regions.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Lookup is $O(1)$ per level per point, independent of scene complexity, enabling real-time rendering [S6, unofficial]. Performance remains constant as long as hash table sizes fit in GPU L2 cache; exceeding the cache threshold causes significant drops [S6, unofficial].
*   **Memory:** Scales linearly with hash table size $T$, avoiding the cubic growth of dense voxel grids [S6, unofficial].

**Measured Performance:**
*   Enables training of high-quality neural graphics primitives in seconds and rendering in tens of milliseconds at 1920×1080 [S6, unofficial].

**Scaling:**
*   Quality scales with $T$ and $N_{\max}$; increasing table size improves reconstruction without significantly increasing training time [S6, unofficial]. Performance is stable across a wide range of table sizes until cache limits are hit [S6, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fast convergence, low memory footprint, adaptive to sparse data distribution, no structural updates needed during training [S6, unofficial].
*   **Limitations:** Hash collisions at fine scales can cause artifacts if table size is insufficient [S1, unofficial][S12, unofficial]. Performance degrades if tables exceed GPU L2 cache capacity [S6, unofficial].

**When to Use:**
*   Use for fast training and interactive rendering of neural graphics primitives [S6, unofficial].
*   Avoid when scenes require extremely high precision without sufficient hash table capacity, as collisions may introduce noise [S1, unofficial].

## Background
Originated by Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller at NVIDIA in 2022 [S6, unofficial]. The paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" introduced the method to accelerate NeRF training and rendering by replacing positional encoding with multi-resolution hash tables [S6, unofficial]. It is implemented as a CUDA-accelerated feature encoding technique that maps input coordinates to multi-resolution feature grids using hash tables, computing exact differentiable gradients with respect to inputs [S14, unofficial].

## Sources
[S1] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S2] One Is All: Bridging the Gap between Neural Radiance Fields Architectures with Progressive Volume Distillation, https://doi.org/10.1609/aaai.v37i1.25135, fetched 2026-10-26
[S3] Instant Photorealistic Neural Radiance Fields Stylization, https://doi.org/10.1109/icassp48485.2024.10446082, fetched 2026-10-26
[S4] Optimizing Real-Time Neural Radiance Fields (NeRF) for Dynamic 3D Scene Rendering on Consumer GPUs, https://doi.org/10.5281/zenodo.21889839, fetched 2026-10-26 (unofficial)
[S5] HyperINR: A Fast and Predictive Hypernetwork for Implicit Neural Representations via Knowledge Distillation, https://doi.org/10.48550/arxiv.2304.04188, fetched 2026-10-26 (unofficial)
[S6] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S7] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S8] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S9] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S10] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S11] Progressive Volume Distillation with Active Learning for Efficient NeRF Architecture Conversion, https://doi.org/10.1007/s11263-026-02815-1, fetched 2026-10-26
[S12] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S13] (PDF) Volume Feature Rendering for Fast Neural Radiance Field ..., https://www.researchgate.net/publication/371136390_Volume_Feature_Rendering_for_Fast_Neural_Radiance_Field_Reconstruction, fetched 2026-10-27 (unofficial)
[S14] Fictionarry/DNGaussian, https://github.com/Fictionarry/DNGaussian, fetched 2026-10-27 (unofficial)
[S15] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S16] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S17] DESY-FS-PETRA/HoloINR, https://github.com/DESY-FS-PETRA/HoloINR, fetched 2026-10-27 (unofficial)
[S18] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
[S19] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
[S20] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
