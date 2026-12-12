# HashNeRF

Also called: Instant Neural Graphics Primitives, Instant Neural Graphics Primitives with a Multiresolution Hash Encoding

## Overview
HashNeRF is a neural radiance field representation that accelerates training and rendering by replacing traditional positional encoding with a trainable multi-resolution hash grid [S1][S2, unofficial]. It maps 3D coordinates to feature vectors via hash table lookups and trilinear interpolation, feeding these features into a shallow neural network to predict density and color [S2, unofficial]. It sets itself apart from standard NeRF by achieving significant reductions in learning time and convergence iterations through this generic, trainable encoding [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D position $\mathbf{x} = (x, y, z)$ [G].
*   **Output:** Log-space volume density $\sigma$ and color $\mathbf{c}$ [S2, unofficial].

**Data Structures:**
*   **Hash Tables:** $L$ hash tables, one for each resolution level $l \in \{0, \dots, L-1\}$ [S1].
*   **Table Size:** Each table has a fixed size $T$ (number of entries), which limits the hash index [S1].
*   **Feature Dimension:** Each entry stores a feature vector of dimension $D$ [G].
*   **Total Encoded Dimension:** $L \times D$ [G].
*   **Implementation:** Typically implemented using the Tiny-CUDA-NN library for GPU acceleration [S1].

**Algorithm:**
The encoding process maps $\mathbf{x}$ to a feature vector $\mathbf{F}$ by querying $L$ hash tables [G]. For each level $l$:

1.  **Coordinate Scaling:** Scale the input coordinate by $2^l$:
    $$ \mathbf{x}_l = 2^l \mathbf{x} $$
    [G].
2.  **Voxel Indexing:** Compute integer voxel indices $\mathbf{v} = (v_x, v_y, v_z)$ by flooring the scaled coordinates:
    $$ v_i = \lfloor (\mathbf{x}_l)_i \rfloor, \quad i \in \{x, y, z\} $$
    [G].
3.  **Fractional Coordinates:** Compute fractional parts $\mathbf{u} = (u_x, u_y, u_z)$:
    $$ u_i = (\mathbf{x}_l)_i - v_i $$
    [G].
4.  **Hashing:** For each of the 8 neighboring voxels $\mathbf{v}'$ (where $\mathbf{v}'$ ranges from $(v_x, v_y, v_z)$ to $(v_x+1, v_y+1, v_z+1)$), compute the hash index $i_{l, \mathbf{v}'}$ using a hash function $H_l$ for level $l$:
    $$ i_{l, \mathbf{v}'} = H_l(v'_x, v'_y, v'_z) \pmod T $$
    where $H_l$ is typically a simple XOR-based hash function [G]. The size $T$ is a hyperparameter [S1].
5.  **Feature Retrieval:** Retrieve 2D feature vectors $\mathbf{f}_{l, \mathbf{v}'}$ from the hash table at level $l$ using indices $i_{l, \mathbf{v}'}$ [S1].
6.  **Trilinear Interpolation:** Interpolate the 8 retrieved feature vectors using $\mathbf{u}$ to produce $\hat{\mathbf{f}}_l$:
    $$ \hat{\mathbf{f}}_l = \sum_{\mathbf{v}' \in \text{neighbors}(\mathbf{v}_l)} w(\mathbf{v}') \cdot \mathbf{f}_{l, \mathbf{v}'} $$
    where the weight $w(\mathbf{v}')$ is:
    $$ w(\mathbf{v}') = \prod_{i \in \{x,y,z\}} \begin{cases} u_i & \text{if } v'_i = v_i + 1 \\ 1 - u_i & \text{if } v'_i = v_i \end{cases} $$
    [G].
7.  **Concatenation:** Concatenate features from all $L$ levels to form $\mathbf{F}$:
    $$ \mathbf{F} = [\hat{\mathbf{f}}_0; \hat{\mathbf{f}}_1; \dots; \hat{\mathbf{f}}_{L-1}] $$
    [S1, G].

**Neural Network Decoder:**
The encoded feature $\mathbf{F}$ is passed to a shallow neural network consisting of fully connected layers [S2, unofficial]:
1.  **Density MLP:** Outputs log-space density $\sigma$ [S2, unofficial].
2.  **Color MLP:** Outputs color variation $\mathbf{c}$ [S2, unofficial].

**Parameters:**
*   **Levels ($L$):** 16 levels of grid resolutions are used [S1].
*   **Hash Table Size ($T$):** Hyperparameter limiting hash index [S1].
*   **Feature Dimension ($D$):** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_function(coords, table_size):
    """
    Simple XOR-based hash function for voxel coordinates.
    coords: tuple (x, y, z) integer voxel indices
    table_size: int, T
    """
    h = coords[0] ^ coords[1] ^ coords[2]
    return h % table_size

def trilinear_interpolation(features, u):
    """
    Trilinear interpolation of 8 features based on fractional coordinates u.
    features: list of 8 feature vectors (lists of floats)
    u: tuple (u_x, u_y, u_z) fractional coordinates
    """
    result = [0.0] * len(features[0])
    for i in range(8):
        vx = (i >> 2) & 1
        vy = (i >> 1) & 1
        vz = i & 1
        w = 1.0
        if vx == 1: w *= u[0]
        else: w *= (1.0 - u[0])
        if vy == 1: w *= u[1]
        else: w *= (1.0 - u[1])
        if vz == 1: w *= u[2]
        else: w *= (1.0 - u[2])
        for k in range(len(result)):
            result[k] += w * features[i][k]
    return result

def hash_nerf_encode(x, L, T, D, hash_tables):
    """
    Multi-resolution hash encoding.
    x: tuple (x, y, z) float coordinates
    L: int, number of levels (e.g., 16)
    T: int, hash table size
    D: int, feature dimension per level
    hash_tables: list of L lists, each of size T, containing feature vectors of dim D
    """
    encoded_features = []
    for l in range(L):
        x_l = [x[0] * (2 ** l), x[1] * (2 ** l), x[2] * (2 ** l)]
        v = [math.floor(x_l[0]), math.floor(x_l[1]), math.floor(x_l[2])]
        u = [x_l[0] - v[0], x_l[1] - v[1], x_l[2] - v[2]]
        features = []
        for dx in [0, 1]:
            for dy in [0, 1]:
                for dz in [0, 1]:
                    v_prime = (v[0] + dx, v[1] + dy, v[2] + dz)
                    idx = hash_function(v_prime, T)
                    features.append(hash_tables[l][idx])
        f_hat = trilinear_interpolation(features, u)
        encoded_features.extend(f_hat)
    return encoded_features

def hash_nerf_decode(encoded_features, density_mlp, color_mlp):
    """
    Shallow neural network to predict density and color.
    encoded_features: list of floats, length L*D
    density_mlp: function taking encoded_features -> log_density
    color_mlp: function taking encoded_features -> color
    """
    log_density = density_mlp(encoded_features)
    color = color_mlp(encoded_features)
    return log_density, color
```

## Subtopics

### [HashNeRF Architectural Variants](8688-hashnerf-architectural-variants.md)
Specific modifications to the shallow MLP decoder (e.g., convolutional layers, residual connections) to optimize accuracy vs. training time. Choose when standard MLP decoders fail to capture complex color variations without excessive training time.

### [HollowNeRF](10709-hollownerf.md)
A compression method that sparsifies the feature grid using a trainable 3D saliency mask to prune features in empty areas. Choose when memory is constrained and scene geometry is sparse, as it redistributes hash collisions to improve rendering quality with fewer parameters.

### [Zip-NeRF Hash Encoding with Gaussian Expectation](11492-zip-nerf-hash-encoding-with-gaussian-expectation.md)
Replaces point samples with Gaussian expectation approximation to prevent aliasing in sparse hash grids. Choose when rendering high-frequency details or mip-NeRF 360 scenes, as it mitigates aliasing artifacts inherent in sparse grid representations.

## Operating characteristics
*   **Time Complexity:** Training converges in significantly fewer iterations than standard NeRF due to the generic, trainable encoding and shallow network [S2, unofficial].
*   **Memory Complexity:** Memory usage is determined by the total hash table size $L \times T \times D$, achieving excellent memory utilization [S1].
*   **Performance:** On NVIDIA GeForce RTX 3090 Ti GPUs, the model was evaluated at 500 and 1,000 iterations on a dataset of 100 training, 100 validation, and 200 test images [S2, unofficial].
*   **Strengths:** Significant reduction in learning time compared to traditional position encoding; fast convergence; works with various neural graphics primitives [S1][S2, unofficial].
*   **Limitations:** Relies on hash collisions which can cause artifacts if $T$ is too small; performance depends on the choice of $T$ and $L$ [S1].
*   **When to use:** When fast training and rendering of NeRFs are required, and hardware supports GPU-accelerated hash lookups (e.g., via Tiny-CUDA-NN) [S1].

## Background
HashNeRF, formally known as "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding," was introduced by Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller in 2022 [S2, unofficial]. It was designed to address the slow training times of traditional NeRFs by introducing a multi-resolution hash encoding that maps inputs to a higher-dimensional space, followed by a shallow neural network [S2, unofficial]. The method has applications in gigapixel approximation, generating signed distance functions, and neural radiance caching [S2, unofficial].

## Sources
[S1] Performance Evaluation and Optimization of 3D Gaussian Splatting in Indoor Scene Generation and Rendering, https://doi.org/10.3390/ijgi14010021, fetched 2026-10-26
[S2] Low-Cost Neural Radiance Fields, https://doi.org/10.48550/arxiv.2605.09312, fetched 2026-10-26 (unofficial)
