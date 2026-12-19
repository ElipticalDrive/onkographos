# Standard Multi-resolution Hash Encoding

Also called: Grid Encoder, Hash Grid Encoder, InstantNGP Hash Encoding, NGP Hash Encoding

## Overview
Standard Multi-resolution Hash Encoding is a CUDA-accelerated feature encoding method that maps input 3D coordinates to a high-dimensional embedding using a hash grid [S1, unofficial]. It solves the problem of slow convergence and high memory usage in standard Neural Radiance Fields (NeRFs) by replacing traditional positional encoding with a compact, trainable hash table representation [S2]. It sets itself apart from its siblings by providing the foundational mechanism of multi-resolution hash lookups with trilinear interpolation, which other methods like [Grid-NeRF](6871-grid-nerf.md) or [HyRF](19187-hyrf-hybrid-radiance-fields.md) adapt or extend for specific architectural needs [G].

## Shared principles
The method maps a 3D coordinate $\mathbf{x} = (x, y, z)$ to a feature vector by querying $L$ hash tables, one for each resolution level $l \in \{0, \dots, L-1\}$ [G]. Each table stores feature vectors of dimension $C$ [S1, unofficial]. The total encoded dimension is $L \times C$ [G]. The input tensor has shape $[B, D]$ and the output tensor has shape $[B, L \times C]$ [S1, unofficial].

The encoding process for a single level $l$ is as follows:
1. **Coordinate Scaling:** The input coordinate $\mathbf{x}$ is scaled by $2^l$ to get $\mathbf{x}_l = 2^l \mathbf{x}$ [G].
2. **Voxel Indexing:** The integer voxel indices $\mathbf{v} = (v_x, v_y, v_z)$ are computed by flooring the scaled coordinates: $v_i = \lfloor (\mathbf{x}_l)_i \rfloor$ for $i \in \{x, y, z\}$ [G].
3. **Fractional Coordinates:** The fractional parts $\mathbf{u} = (u_x, u_y, u_z)$ are computed: $u_i = (\mathbf{x}_l)_i - v_i$ [G].
4. **Hashing:** For each of the 8 neighboring voxels $\mathbf{v}'$ (where $\mathbf{v}'$ ranges from $(v_x, v_y, v_z)$ to $(v_x+1, v_y+1, v_z+1)$), the hash index $i_{l, \mathbf{v}'}$ is computed using a hash function $H_l$ for level $l$:
   $$ i_{l, \mathbf{v}'} = H_l(v'_x, v'_y, v'_z) \pmod T $$
   where $H_l$ is typically a simple XOR-based hash function and $T$ is the table size [G].
5. **Feature Retrieval:** The feature vectors $\mathbf{f}_{l, \mathbf{v}'}$ are retrieved from the hash table at level $l$ using the computed indices $i_{l, \mathbf{v}'}$ [G].
6. **Trilinear Interpolation:** The 8 retrieved feature vectors are interpolated using the fractional coordinates $\mathbf{u}$ to produce a single interpolated feature vector $\hat{\mathbf{f}}_l$ for level $l$:
   $$ \hat{\mathbf{f}}_l = \sum_{\mathbf{v}' \in \text{neighbors}(\mathbf{v}_l)} w(\mathbf{v}') \cdot \mathbf{f}_{l, \mathbf{v}'} $$
   where the weight $w(\mathbf{v}')$ is:
   $$ w(\mathbf{v}') = \prod_{i \in \{x,y,z\}} \begin{cases} u_i & \text{if } v'_i = v_i + 1 \\ 1 - u_i & \text{if } v'_i = v_i \end{cases} $$
   [G].
7. **Concatenation:** The interpolated features from all $L$ levels are concatenated to form the final input feature vector $\mathbf{F}$:
   $$ \mathbf{F} = [\hat{\mathbf{f}}_0; \hat{\mathbf{f}}_1; \dots; \hat{\mathbf{f}}_{L-1}] $$
   [G].

The hash tables are optimized via stochastic gradient descent [S2]. The method assumes input coordinates are normalized, typically to $[0, 1]$ or within a specific bounding box, before scaling [S1, G, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_function(v_x, v_y, v_z, table_size):
    """Simple XOR-based hash function for voxel indices [G]."""
    h = v_x ^ (v_y << 16) ^ (v_z << 32)
    h = h & 0xFFFFFFFF
    return h % table_size

def trilinear_interpolation(feature_vectors, u_x, u_y, u_z):
    """Interpolate 8 feature vectors based on fractional coordinates [G]."""
    w000 = (1 - u_x) * (1 - u_y) * (1 - u_z)
    w100 = u_x * (1 - u_y) * (1 - u_z)
    w010 = (1 - u_x) * u_y * (1 - u_z)
    w110 = u_x * u_y * (1 - u_z)
    w001 = (1 - u_x) * (1 - u_y) * u_z
    w101 = u_x * (1 - u_y) * u_z
    w011 = (1 - u_x) * u_y * u_z
    w111 = u_x * u_y * u_z
    weights = [w000, w100, w010, w110, w001, w101, w011, w111]
    result = [0.0] * len(feature_vectors[0])
    for i, w in enumerate(weights):
        for j, val in enumerate(feature_vectors[i]):
            result[j] += w * val
    return result

def multi_resolution_hash_encode(x, y, z, hash_tables, num_levels, table_size):
    """Multi-resolution hash encoding [G]."""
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
                    neighbors.append(table[idx])

        interpolated_feature = trilinear_interpolation(neighbors, u_x, u_y, u_z)
        concatenated_features.extend(interpolated_feature)
    return concatenated_features
```

## Subtopics

### [Grid-NeRF](6871-grid-nerf.md)
Combines a compact multi-resolution feature grid with a NeRF to render large-scale urban scenes, solving blurring and noisy artifacts. Choose it when rendering massive urban layouts with limited model capacity.

### [HashNeRF](8678-hashnerf.md)
Accelerates NeRF training and rendering by replacing positional encoding with this encoding and defining specific shallow MLP decoders. Choose it for rapid scene geometry and appearance learning.

### [Surface-Relative Hash Encoding](18178-surface-relative-hash-encoding.md)
Conditions encoding on geometric relationships to a human surface mesh to handle non-rigid deformation. Choose it for pose-dependent human avatars.

### [HyRF (Hybrid Radiance Fields)](19187-hyrf-hybrid-radiance-fields.md)
Combines 3D Gaussian Splatting with this encoding for background modeling, using scene contraction. Choose it for large-scale scenes requiring decoupled geometry and appearance.

### [Neural Pre-integrated Emitters (NEF)](19201-neural-pre-integrated-emitters-nef.md)
Encodes spatial and directional inputs for pre-integrated illumination, making runtime cost independent of emitter complexity. Choose it for real-time shading of emissive objects.

### Instant-NGP Depth Rendering
A scene representation that bounds the scene into an axis-aligned bounding box using a multi-resolution hash table of trainable feature vectors, optimized via stochastic gradient descent [S2]. It renders depth similarly to vanilla NeRF using standard volume rendering equations, as it still uses standard volume rendering [S2].

### UrbanIR Scene Representation
A neural scene representation using two separate multi-scale hash tables for geometry and appearance to improve convergence stability and rendering quality [S3]. For a point $x \in \mathbb{R}^3$, it retrieves and interpolates parameters using hash function $F(x, \theta)$ from tiny-cuda-nn [S3]. It maintains learnable parameters $\theta_g$ for the geometry hash table and $\theta_a$ for the appearance hash table [S3]. The density field $\sigma$ is used not only for volume rendering but also for visibility estimation and normal loss calculation, requiring it to be accurate for multiple purposes [S3].

### Heterogeneous Mixture of Hash Experts (HMoHE)
A set of $n$ hash experts with different grid resolution ranges, forming a pyramid of resolutions from coarse to fine, to capture diverse data distributions in large-scale scenes [S4]. Each expert has different minimum and maximum resolutions for its hash grids; coarser grids capture general distributions, while finer grids capture distinct distributions [S4]. Unlike other Mixture of Experts (MoE) methods that use identical experts, this approach explicitly models scene heterogeneity [S4].

### Dense Multi-Hash Encoding
Maps each Gaussian to multiple hash functions to aggregate richer input features, mitigating hash collisions and reducing blur/ghosting artifacts in dynamic scenes [S5]. It assigns $k$ distinct hash functions to each Gaussian, computes hash indices for all $k$ functions, retrieves features from the hash table for each index, and aggregates the $k$ feature vectors to form a richer input representation for the deformation decoder [S5]. With $k=1$, different Gaussians map to the same hash index, causing blur and ghosting artifacts in regions of fast motion or fine texture, which accumulate over time [S5]. On the `cut_roasted_beef` scene, PSNR improves from 31.37 dB ($k=1$) to 33.38 dB ($k=128$), with the largest gains observed in later frames [S5].

### Parallel Position Encoders for Training
A training architecture where the position encoder (hash encoder and MLP_Density) is divided into two parallel branches for content and style scenes, while keeping other parts unchanged [S6]. It accomplishes position embedding for the content scene using the content branch and for the style scene using the style branch, while direction embedding is accomplished using a shared direction encoder (spherical encoder) [S6].

### Recurrent Composite Encoding
A technique where multiple inputs share a single learnable representation (e.g., a multiresolution hash grid) to halve the footprint of learned weights [S7]. Gradients for repeated inputs are back-propagated through the shared representation during training, and the same data structure is queried by recurrent inputs at inference [S7]. This approach is only possible due to the specific parameterization of inputs (e.g., point-to-point visibility) and cannot be used if visibility is parameterized as a point on the voxel boundary and an associated direction [S7]. Object space encoding for boundary positions provides better results than local voxel space encoding for the visibility network, removing explicit dependency on the level of detail (LoD) [S7].

## Background
The method was introduced by Müller et al. in the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" (InstantNGP) in 2022 [S2]. It was designed to accelerate the training and rendering of Neural Radiance Fields by providing a highly efficient, differentiable, and compact representation of 3D space [G]. The core innovation is the use of a hash grid to store trainable features at multiple resolutions, allowing a shallow neural network to learn complex scene geometry and appearance rapidly [S2]. It has since become a standard component in many neural rendering and graphics pipelines, including [HashNeRF](8678-hashnerf.md), [HyRF](19187-hyrf-hybrid-radiance-fields.md), and [UrbanIR](#urbanir-scene-representation) [G].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
[S3] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
[S4] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
[S5] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
[S6] Instant Photorealistic Neural Radiance Fields Stylization, https://doi.org/10.1109/icassp48485.2024.10446082, fetched 2026-10-26
[S7] Neural Prefiltering for Correlation-Aware Levels of Detail, https://zenodo.org/records/8420313, fetched 2026-10-26
