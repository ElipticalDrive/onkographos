# HashNeRF

Also called: Instant Neural Graphics Primitives, Instant Neural Graphics Primitives with a Multiresolution Hash Encoding

## Overview
HashNeRF is a neural radiance field representation that accelerates training and rendering by replacing traditional positional encoding with a multi-resolution hash encoding [S1][S2, unofficial]. It solves the problem of slow convergence in standard NeRFs by mapping 3D coordinates to a high-dimensional feature space via hash tables, allowing a shallow neural network to learn scene geometry and appearance rapidly [S2, unofficial]. It sets itself apart from its parent [Standard Multi-resolution Hash Encoding](13152-standard-multi-resolution-hash-encoding.md) by defining the specific shallow MLP decoder architecture (Density and Color MLPs) and the specific training pipeline used for Neural Radiance Fields [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D position $\mathbf{x} = (x, y, z)$ and a viewing direction $\mathbf{d} = (d_x, d_y, d_z)$.
*   **Output:** Volume density $\sigma$ (in log-space) and view-dependent color $\mathbf{c}$.

**Data Structures:**
*   **Hash Tables:** A list of $L$ hash tables, one for each resolution level $l \in \{0, \dots, L-1\}$ [G].
*   **Table Size:** Each table has a fixed size $T$ (number of entries) [S1].
*   **Feature Vector:** Each entry in the hash table stores a feature vector $\mathbf{f}$ of dimension $D$ [S2, unofficial]. The total encoded dimension is $L \times D$ [G].
*   **Neural Network:** A shallow Multi-Layer Perceptron (MLP) with fully connected layers [S2, unofficial]. It consists of two branches:
    1.  **Density MLP:** Takes the concatenated hash features and outputs log-density [S2, unofficial].
    2.  **Color MLP:** Takes the concatenated hash features to output color variation information [S2, unofficial].

**Numbered Steps:**

1.  **Coordinate Scaling:** For each resolution level $l \in \{0, \dots, L-1\}$, scale the input coordinate $\mathbf{x}$ by $2^l$ to get $\mathbf{x}_l = 2^l \mathbf{x}$ [G].
2.  **Voxel Indexing:** Compute the integer voxel indices $\mathbf{v} = (v_x, v_y, v_z)$ by flooring the scaled coordinates: $v_i = \lfloor (\mathbf{x}_l)_i \rfloor$ for $i \in \{x, y, z\}$ [G].
3.  **Fractional Coordinates:** Compute the fractional parts $\mathbf{u} = (u_x, u_y, u_z)$: $u_i = (\mathbf{x}_l)_i - v_i$ [G].
4.  **Hashing:** For each of the 8 neighboring voxels $\mathbf{v}'$ (where $\mathbf{v}'$ ranges from $(v_x, v_y, v_z)$ to $(v_x+1, v_y+1, v_z+1)$), compute the hash index $i_{l, \mathbf{v}'}$ using the hash function $H_l$ for level $l$:
    $$ i_{l, \mathbf{v}'} = H_l(v'_x, v'_y, v'_z) \pmod T $$
    where $H_l$ is a simple XOR-based hash function [G]. The size $T$ is a hyperparameter limiting the hash index [S1].
5.  **Feature Retrieval:** Retrieve the feature vectors $\mathbf{f}_{l, \mathbf{v}'}$ from the hash table at level $l$ using the computed indices $i_{l, \mathbf{v}'}$ [S1].
6.  **Trilinear Interpolation:** Interpolate the 8 retrieved feature vectors using the fractional coordinates $\mathbf{u}$ to produce a single interpolated feature vector $\hat{\mathbf{f}}_l$ for level $l$:
    $$ \hat{\mathbf{f}}_l = \sum_{\mathbf{v}' \in \text{neighbors}(\mathbf{v}_l)} w(\mathbf{v}') \cdot \mathbf{f}_{l, \mathbf{v}'} $$
    where the weight $w(\mathbf{v}')$ is:
    $$ w(\mathbf{v}') = \prod_{i \in \{x,y,z\}} \begin{cases} u_i & \text{if } v'_i = v_i + 1 \\ 1 - u_i & \text{if } v'_i = v_i \end{cases} $$
    [G].
7.  **Concatenation:** Concatenate the interpolated features from all $L$ levels to form the final input feature vector $\mathbf{F}$:
    $$ \mathbf{F} = [\hat{\mathbf{f}}_0; \hat{\mathbf{f}}_1; \dots; \hat{\mathbf{f}}_{L-1}] $$
    [S1, G].
8.  **Density Prediction:** Pass $\mathbf{F}$ through the **Density MLP** to output the log-density $\log(\sigma)$ [S2, unofficial].
9.  **Color Prediction:** Pass $\mathbf{F}$ through the **Color MLP** to output color variation information [S2, unofficial].

**Parameters:**
*   **$L$ (Number of Levels):** Typically 16 levels are used [S1].
*   **$T$ (Hash Table Size):** A hyperparameter limiting the hash index; specific values depend on implementation but are fixed per level [S1].
*   **$D$ (Feature Dimension):** Dimension of each feature vector in the hash table; not explicitly given in sources, but implied by the shallow network architecture [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Since $T$ is finite, different voxel indices may map to the same table index. Collision resolution is implementation-dependent [G]. The sources do not specify a specific collision resolution strategy (e.g., chaining, probing) beyond the modulo operation [S1].
*   **Precision:** Floating-point precision in coordinate scaling and hashing may affect boundary cases, though standard float32 is typically used [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_function(v_x, v_y, v_z, table_size):
    """
    Simple XOR-based hash function for voxel indices.
    Implementation detail: [G]
    """
    h = v_x ^ (v_y << 16) ^ (v_z << 32)
    h = h & 0xFFFFFFFF
    return h % table_size

def trilinear_interpolation(feature_vectors, u_x, u_y, u_z):
    """
    Interpolate 8 feature vectors based on fractional coordinates.
    feature_vectors: list of 8 vectors corresponding to neighbors
    u_x, u_y, u_z: fractional parts of the scaled coordinate
    """
    w000 = (1 - u_x) * (1 - u_y) * (1 - u_z)
    w100 = u_x * (1 - u_y) * (1 - u_z)
    w010 = (1 - u_x) * u_y * (1 - u_z)
    w110 = u_x * u_y * (1 - u_z)
    w001 = (1 - u_x) * (1 - u_y) * u_z
    w101 = u_x * (1 - u_y) * u_z
    w011 = (1 - u_x) * u_y * u_z
    w111 = u_x * u_y * u_z

    result = [0.0] * len(feature_vectors[0])
    weights = [w000, w100, w010, w110, w001, w101, w011, w111]
    for i, w in enumerate(weights):
        for j, val in enumerate(feature_vectors[i]):
            result[j] += w * val
    return result

def hash_encode(x, y, z, hash_tables, num_levels, table_size):
    """
    Multi-resolution hash encoding.
    x, y, z: float coordinates
    hash_tables: list of L lists, where each list contains feature vectors
    num_levels: number of resolution levels
    table_size: size of each hash table
    """
    concatenated_features = []
    for l in range(num_levels):
        scale = 2 ** l
        x_scaled = x * scale
        y_scaled = y * scale
        z_scaled = z * scale
        
        v_x = math.floor(x_scaled)
        v_y = math.floor(y_scaled)
        v_z = math.floor(z_scaled)
        
        u_x = x_scaled - v_x
        u_y = y_scaled - v_y
        u_z = z_scaled - v_z
        
        table = hash_tables[l]
        
        neighbors = []
        for dx in [0, 1]:
            for dy in [0, 1]:
                for dz in [0, 1]:
                    nx = v_x + dx
                    ny = v_y + dy
                    nz = v_z + dz
                    idx = hash_function(nx, ny, nz, table_size)
                    feature = table[idx]
                    neighbors.append(feature)
        
        interpolated_feature = trilinear_interpolation(neighbors, u_x, u_y, u_z)
        concatenated_features.extend(interpolated_feature)
    return concatenated_features

def hashnerf_forward(x, y, z, direction, hash_tables, num_levels, table_size):
    """
    Forward pass of HashNeRF.
    """
    features = hash_encode(x, y, z, hash_tables, num_levels, table_size)
    
    # Density MLP: Takes concatenated hash features, outputs log-density [S2, unofficial]
    # Architecture not specified in sources [G]
    log_density = 0.0 
    
    # Color MLP: Takes concatenated hash features, outputs color variation information [S2, unofficial]
    # Architecture not specified in sources [G]
    color = [0.0, 0.0, 0.0]
    
    return log_density, color
```

## Subtopics

### [HashNeRF Architectural Variants](8688-hashnerf-architectural-variants.md)
Specific modifications to the shallow MLP decoder (e.g., convolutional layers, residual connections) to optimize accuracy vs. training time. Choose when the standard MLP decoder is insufficient for the desired PSNR.

### [HollowNeRF](10709-hollownerf.md)
A compression method that sparsifies the feature grid using a trainable saliency mask. Choose when memory efficiency and parameter reduction are prioritized over raw training speed.

### [Zip-NeRF Hash Encoding with Gaussian Expectation](11492-zip-nerf-hash-encoding-with-gaussian-expectation.md)
Replaces point sampling with Gaussian expectation to prevent aliasing. Choose when rendering high-frequency details or mip-NeRF 360-style scenes where standard hash encoding suffers from aliasing artifacts.

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than traditional NeRFs due to the shallow network and efficient hash lookups [S1][S2, unofficial]. Convergence occurs in fewer iterations (e.g., 500-1000 iterations) [S2, unofficial].
*   **Memory Complexity:** Memory usage is determined by the total size of the hash tables ($L \times T \times D$) plus the small MLP parameters [S1][S2, unofficial]. It offers excellent memory utilization compared to dense voxel grids [S1].
*   **Measured Performance:** Evaluated on NVIDIA GeForce RTX 3090 Ti GPUs [S2, unofficial]. Trained on datasets with 100 training, 100 validation, and 200 test images (RGB + depth) [S2, unofficial].
*   **Strengths:** Rapid training, low data requirements, generic applicability to various neural graphics primitives [S2, unofficial].
*   **Limitations:** Hash collisions may affect accuracy if $T$ is too small [S1].
*   **When to Use:** When fast training and rendering are critical [G].
*   **When Not to Use:** When memory is extremely constrained and $T$ must be very small, or when high-frequency aliasing is a major issue [G].

## Background
HashNeRF, formally known as "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding," was introduced by Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller in 2022 [S2, unofficial]. It was designed to radically reduce training times for NeRF models by leveraging a hash encoding that maps inputs to a higher-dimensional space, followed by a shallow neural network [S2, unofficial]. The method builds on the principles of multi-resolution hash encoding but applies them specifically to the NeRF architecture, demonstrating that a generic, trainable encoding combined with a shallow network can converge in fewer iterations than traditional NeRFs [S2, unofficial]. It is implemented using the Tiny-CUDA-NN library for efficient CUDA-based computation [S1].

## Sources
[S1] Performance Evaluation and Optimization of 3D Gaussian Splatting in Indoor Scene Generation and Rendering, https://doi.org/10.3390/ijgi14010021, fetched 2026-10-26
[S2] Low-Cost Neural Radiance Fields, https://doi.org/10.48550/arxiv.2605.09312, fetched 2026-10-26 (unofficial)
