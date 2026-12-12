# Instant Neural Graphics Primitives (InstantNGP) Hash Encoding

Also called: Hash Encodings, HashGrid Encoding, Instant NGP encoding, Instant-NGP Hash Encoding

## Overview
InstantNGP Hash Encoding is a parametric positional encoding method that maps continuous spatial coordinates to high-dimensional feature vectors using a multi-resolution hierarchy of sparse hash tables [S6, unofficial]. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by replacing computationally expensive deep MLP inference with efficient, hardware-optimized hash table lookups and trilinear interpolation [S13, unofficial][S16, unofficial]. It differs from dense voxel methods by its spatial hashing mechanism [S1, unofficial] and from standard NeRF by using a sparse, multi-resolution hash grid for feature storage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A batch of $B$ input coordinates $\mathbf{x} \in \mathbb{R}^D$, where $D$ is typically 3 (spatial position) or 5 (position + viewing direction). Values are expected to be normalized to the range $[0, 1]$ [S14, unofficial][S7, unofficial].
*   **Output:** A concatenated feature vector $\mathbf{y} \in \mathbb{R}^{L \cdot C}$, where $L$ is the number of resolution levels and $C$ is the number of feature channels per level [S8][S14, unofficial].

**Data Structures:**
The encoding relies on a set of $L$ hash tables [S6, unofficial][S18]. The memory layout is optimized for GPU cache usage:
1.  **Embeddings (`grid`):** A flattened 1D array of shape $[sO, C]$, where $sO = \sum_{l=0}^{L-1} \text{hashmap\_size}_l$ is the total capacity. Entries are stored at half precision (2 bytes) for performance, with a master copy in full precision for stable mixed-precision updates [S6, unofficial][S18].
2.  **Offsets (`offsets`):** An integer array of size $L+1$. `offsets[l]` is the starting index in the `grid` array for level $l$. The size of the hash table for level $l$ is `hashmap_size_l = offsets[l+1] - offsets[l]` [S7, unofficial][S14, unofficial].
3.  **Primes:** A static array of unique large primes used for hashing. For $D=3$, the primes are $\pi_1 = 1$, $\pi_2 = 2,654,435,761$, and $\pi_3 = 805,459,861$ [S5, unofficial][S18].

**Parameters:**
*   $L$: Number of resolution levels. Typical value: 16 [S6, unofficial][S18].
*   $T$: Maximum number of entries per level (hash table size). Range: $2^{14}$ to $2^{24}$. This is the primary hyper-parameter for trading parameters for quality [S6, unofficial][S18].
*   $F$ (or $C$): Number of feature dimensions per entry. Typical value: 2 [S6, unofficial][S18]. Supported values: 1, 2, 4, 8 [S14, unofficial][S7, unofficial].
*   $N_{\min}$: Coarsest resolution. Typical value: 16 [S6, unofficial][S18].
*   $N_{\max}$: Finest resolution. Tunable to match finest detail. Typical range: $[512, 524288]$ [S6, unofficial][S18].
*   $H$: Base resolution. Grid size at level 0 is $H$. Higher levels scale by powers of two [S17, unofficial][S14, unofficial].
*   $S$: Scale factor exponent. Controls exponential resolution growth [S14, unofficial][S7, unofficial].

**Numbered Steps:**

1.  **Input Validation:** Check if any input coordinate is outside $[0, 1]$. If so, set outputs to 0 and return (gradients initialized to 0) [S7, unofficial][S14, unofficial].
2.  **Level Iteration:** Iterate over each resolution level $l$ from $0$ to $L-1$ [S6, unofficial].
3.  **Scale Calculation:** Compute the scale factor for the current level:
    $$ \text{scale} = \exp_2(l \cdot S) \cdot H - 1.0 $$
    Alternatively, using geometric progression:
    $$ N_l = \lfloor N_{\min} \cdot b^l \rfloor, \quad \text{where } b = \exp\left(\frac{\ln(N_{\max}) - \ln(N_{\min})}{L - 1}\right) $$
    The resolution is then $R_l = \lceil \text{scale} \rceil + 1$ [S7, unofficial][S14, unofficial][S18].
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
       The final index in the flattened `grid` array for channel $ch$ is:
       $$ \text{index} = (h(\text{pos\_grid\_local}) \times C) + ch $$
       [S7, unofficial][S17, unofficial].
    c. **Feature Lookup and Accumulation:** Fetch the feature vector from `grid[index]` and accumulate into the level's output feature $\text{enc}(\mathbf{x}, l)$ weighted by $w$ [S18][S7, unofficial].
7.  **Concatenation:** Concatenate the interpolated feature vectors from all $L$ levels to form the final encoded input $\mathbf{y}$ [S8][S18].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

def fast_hash(pos_grid, D):
    """
    Computes the spatial hash for a grid coordinate.
    pos_grid: list of D integers
    D: dimensionality
    """
    result = 0
    for i in range(D):
        result ^= pos_grid[i] * PRIMES[i]
    return result

def hash_grid_encode(inputs, offsets, grid, L, C, D, H, S):
    """
    Forward pass for InstantNGP Hash Encoding.
    inputs: list of B vectors, each of size D, values in [0, 1]
    offsets: list of L+1 integers, cumulative hash table sizes
    grid: flattened list of floats, shape [sum(offsets), C]
    L: number of levels
    C: channels per level
    D: input dimensionality
    H: base resolution
    S: scale factor exponent
    """
    B = len(inputs)
    # Output shape: [L, B, C]
    outputs = [[[0.0 for _ in range(C)] for _ in range(B)] for _ in range(L)]
    
    for b in range(B):
        x = inputs[b]
        
        # Check bounds
        if any(val < 0.0 or val > 1.0 for val in x):
            continue
            
        for l in range(L):
            # 1. Calculate scale and resolution
            scale = (2.0 ** (l * S)) * H - 1.0
            hashmap_size = offsets[l+1] - offsets[l]
            
            # 2. Map to grid space
            pos = [0.0] * D
            pos_grid = [0] * D
            for d in range(D):
                pos[d] = x[d] * scale + 0.5
                pos_grid[d] = math.floor(pos[d])
                pos[d] -= pos_grid[d]
            
            # 3. Interpolate over 2^D corners
            level_features = [0.0] * C
            
            for idx in range(1 << D):
                w = 1.0
                pos_grid_local = [0] * D
                
                for d in range(D):
                    if (idx & (1 << d)) == 0:
                        w *= (1.0 - pos[d])
                        pos_grid_local[d] = pos_grid[d]
                    else:
                        w *= pos[d]
                        pos_grid_local[d] = pos_grid[d] + 1
                
                # 4. Hash index
                hash_val = fast_hash(pos_grid_local, D)
                index_base = (hash_val % hashmap_size) * C
                
                # 5. Accumulate features
                for ch in range(C):
                    grid_val = grid[index_base + ch]
                    level_features[ch] += w * grid_val
            
            # 6. Store level features
            for ch in range(C):
                outputs[l][b][ch] = level_features[ch]
                
    return outputs

def hash_grid_encode_backward(inputs, offsets, grid, L, C, D, H, S, grad_outputs):
    """
    Backward pass for InstantNGP Hash Encoding.
    inputs: list of B vectors, each of size D, values in [0, 1]
    offsets: list of L+1 integers, cumulative hash table sizes
    grid: flattened list of floats, shape [sum(offsets), C]
    L: number of levels
    C: channels per level
    D: input dimensionality
    H: base resolution
    S: scale factor exponent
    grad_outputs: list of L lists of B lists of C, gradients of loss w.r.t outputs
    """
    B = len(inputs)
    total_size = offsets[L]
    grad_grid = [0.0] * (total_size * C)
    dy_dx = [[[[0.0] * C for _ in range(D)] for _ in range(L)] for _ in range(B)]
    
    for b in range(B):
        x = inputs[b]
        
        if any(val < 0.0 or val > 1.0 for val in x):
            continue
            
        for l in range(L):
            scale = (2.0 ** (l * S)) * H - 1.0
            hashmap_size = offsets[l+1] - offsets[l]
            
            pos = [0.0] * D
            pos_grid = [0] * D
            for d in range(D):
                pos[d] = x[d] * scale + 0.5
                pos_grid[d] = math.floor(pos[d])
                pos[d] -= pos_grid[d]
            
            for idx in range(1 << D):
                w = 1.0
                pos_grid_local = [0] * D
                for d in range(D):
                    if (idx & (1 << d)) == 0:
                        w *= (1.0 - pos[d])
                        pos_grid_local[d] = pos_grid[d]
                    else:
                        w *= pos[d]
                        pos_grid_local[d] = pos_grid[d] + 1
                
                hash_val = fast_hash(pos_grid_local, D)
                index_base = (hash_val % hashmap_size) * C
                
                # Accumulate gradients into grid
                for ch in range(C):
                    grad_grid[index_base + ch] += w * grad_outputs[l][b][ch]
                
                # Compute input gradient dy_dx
                for d in range(D):
                    for ch in range(C):
                        sign = 1.0 if (idx & (1 << d)) else -1.0
                        dy_dx[b][l][d][ch] += w * scale * sign * grad_outputs[l][b][ch]
                        
    return grad_grid, dy_dx
```

## Subtopics

### [HashNeRF Parameters](3068-hashnerf-parameters.md)
Defines configuration for training NeRFs with HashGrid, balancing quality and speed. Differs from standard NeRF by sparse multi-resolution storage.

### [Progressive Training](9142-progressive-training.md)
Strategy to gradually activate higher resolution levels, solving training instability and view inconsistency.

### [Dense Grid Encoding](9335-dense-grid-encoding.md)
Uses regular dense grids instead of hashing. Larger memory footprint for sparse scenes.

### [ACORN](9336-acorn.md)
Hybrid implicit-explicit representation using adaptive octrees. No additional feature storage for latent codes.

### [Multi-resolution Hash Encoding](10200-multi-resolution-hash-encoding.md)
General learnable feature representation using sparse hash tables. Replaces positional encoding.

### [RHINO](10245-rhino.md)
Regularization framework restoring interpolation quality by adding an analytical coordinate transformation.

### [HollowNeRF Saliency Grid Weighting](10745-hollownerf-saliency-grid-weighting.md)
Collision mitigation technique learning 3D probability distribution to weight features.

### [TetraHashGridEncode](13232-tetrahashgridencode.md)
Uses tetrahedral decomposition for interpolation instead of trilinear.

### [Vanishing Point Aided Hash-Frequency Encoding](13623-vanishing-point-aided-hash-frequency-encoding.md)
Combines hash encoding with deterministic frequency encoding aligned to scene structure.

### [Instant Neural Graphics Primitives with a Hash Encoding](15672-instant-neural-graphics-primitives-with-a-hash-encoding.md)
The core method reducing NeRF training time to minutes.

### [Spatially-Adaptive Hash Encoding](19095-spatially-adaptive-hash-encoding.md)
Dynamically selects encoding basis by masking features based on space.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Lookup is $O(1)$ per level per point, independent of scene complexity, making it suitable for real-time rendering [S6, unofficial]. Performance remains constant as long as hash table sizes fit in GPU L2 cache (e.g., $2 \cdot L \cdot T > 6 \text{ MB}$ on RTX 3090 causes significant drops) [S6, unofficial].
*   **Memory:** Scales with $L \cdot T \cdot F$. Significantly lower than dense grids which scale cubically with resolution [S13, unofficial][S18].

**Measured Performance:**
*   Enables training of high-quality neural graphics primitives in a matter of seconds, and rendering in tens of milliseconds at 1920×1080 [S6, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fast convergence, low memory footprint, adaptive to sparse data, no structural updates needed during training [S6, unofficial].
*   **Limitations:** Hash collisions at fine scales can cause artifacts if table size is too small [S12, unofficial][S1, unofficial]. Performance drops if tables exceed cache limits [S6, unofficial].

**When to Use:**
*   Use for fast training and interactive rendering of neural graphics primitives [S6, unofficial].
*   Avoid for scenes requiring extremely high precision without sufficient hash table capacity, as collisions may introduce noise [S1, unofficial].

## Background
Originated by Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller at NVIDIA in 2022 [S6, unofficial]. The paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" introduced the method to accelerate NeRF training and rendering by replacing positional encoding with multi-resolution hash tables [S6, unofficial]. It is widely used in modern neural rendering frameworks for its efficiency on consumer hardware [S2].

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
