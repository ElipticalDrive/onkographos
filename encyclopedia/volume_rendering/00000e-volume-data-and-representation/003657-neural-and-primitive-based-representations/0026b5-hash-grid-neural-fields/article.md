# Hash Grid Neural Fields


## Overview
Hash Grid Neural Fields define a continuous scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ by storing learnable feature vectors in a sparse, multi-resolution hierarchy of hash tables, which are interpolated and concatenated before being decoded by a neural network [G]. This method solves the bottleneck of slow convergence and high memory usage in implicit neural representations by replacing computationally expensive deep MLP inference with efficient, hardware-optimized hash table lookups and trilinear interpolation [G]. It distinguishes itself from dense voxel methods by its spatial hashing mechanism and from standard NeRF by using a sparse, multi-resolution hash grid for feature storage [G].

## Shared principles
Builds on [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md) [G]. The family shares a core encoding mechanism: input coordinates are mapped to a multi-resolution grid hierarchy where each level $l$ has a resolution $N_l$. A spatial hash function maps grid coordinates to table indices, handling collisions via chaining or open addressing. Features at the $2^D$ corners of the queried voxel are fetched and combined using trilinear interpolation. The interpolated features from all levels are concatenated and passed to a shared MLP decoder to predict the output signal [G].

**Formulas:**
- Grid coordinate mapping: $\text{pos}[d] = \mathbf{x}[d] \cdot \text{scale} + 0.5$
- Integer and fractional parts: $\text{pos\_grid}[d] = \lfloor \text{pos}[d] \rfloor$, $\text{pos}[d] = \text{pos}[d] - \text{pos\_grid}[d]$
- Hash index: $h = \left( \bigoplus_{i=0}^{D-1} (\text{pos\_grid\_local}[i] \times \pi_i) \right) \pmod{\text{hashmap\_size}}$
- Trilinear interpolation: $\mathbf{f}(\mathbf{x}) = \sum_{v \in \text{corners}} w_v \cdot \mathbf{F}_l[v]$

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

### [Neural Volumes with Multi-Resolution Hash Encoding](1497-neural-volumes-with-multi-resolution-hash-encoding.md)
A method for interactive volume rendering that compresses volumetric data into a neural representation using multi-resolution hash grids, enabling real-time ray tracing on modern GPUs. It distinguishes itself from other neural field methods by supporting three distinct decoding paths—dense 3D texture, sample streaming, and in-shader inference—and by integrating macro-cell acceleration for adaptive empty-space skipping, achieving 10-60fps rendering with high fidelity (PSNR > 30dB) and compact storage (10-1000x smaller than raw data). Unlike [NeuS2 Network Architecture](10215-neus2-network-architecture.md) which focuses on surface reconstruction, this method targets volumetric density and color, and unlike [Instant Neural Graphics Primitives (InstantNGP) Hash Encoding](3866-instant-neural-graphics-primitives-instantngp-hash-encoding.md) which is a general feature extractor, this method provides a complete rendering pipeline optimized for volume data.

### [Lagrangian Hashing](3242-lagrangian-hashing.md)
A hybrid neural field representation that combines the memory efficiency of Eulerian hierarchical hash grids (InstantNGP) with the adaptive density control of Lagrangian point-based representations (3D Gaussian Splatting). It solves the problem of high-frequency detail reconstruction in neural rendering by allowing features to move freely in space, thereby allocating representation budget only where needed. Unlike its siblings, it replaces static feature vectors in high-resolution hash buckets with a mixture of isotropic Gaussians, enabling continuous, position-dependent feature retrieval without requiring careful initialization or heuristic point growth/pruning.

### [Instant Neural Graphics Primitives (InstantNGP) Hash Encoding](3866-instant-neural-graphics-primitives-instantngp-hash-encoding.md)
A parametric positional encoding method that maps continuous spatial coordinates to high-dimensional feature vectors using a multi-resolution hierarchy of sparse hash tables. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by replacing computationally expensive deep MLP inference with efficient, hardware-optimized hash table lookups and trilinear interpolation. It differs from dense voxel methods by its spatial hashing mechanism and from standard NeRF by using a sparse, multi-resolution hash grid for feature storage.

### [Occupancy Evaluation Function](6362-occupancy-evaluation-function.md)
Computes the importance weight (occupancy) at a given position in an occupancy grid, serving as a sampling estimator for volume rendering. It outputs a scalar occupancy probability derived from a learned field, typically used to guide sparse sampling or surface extraction.

### [NeuS2 Network Architecture](10215-neus2-network-architecture.md)
A neural implicit surface reconstruction method that accelerates the original NeuS framework by replacing fully connected coordinate encoding with a multi-resolution hash grid. It solves the problem of slow convergence and limited frequency representation in standard MLP-based SDF regression by explicitly injecting high-frequency positional information alongside learned spatial features. It differs from its sibling [Instant Neural Graphics Primitives (InstantNGP) Hash Encoding](3866-instant-neural-graphics-primitives-instantngp-hash-encoding.md) by using a specific 14-level resolution schedule and a distinct two-network split (SDF vs. RGB).

### [HexPlaneField](16176-hexplanefield.md)
A neural field representation for dynamic scenes that encodes features using multi-scale 2D and 3D planes indexed by coordinate combinations. It builds on [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) and distinguishes itself from standard hash grid methods by explicitly decomposing the input space (e.g., 3D spatial coordinates plus time) into lower-dimensional planar and volumetric features, enabling efficient real-time rendering of dynamic content.

### [Hierarchical Volume Encoding](20354-hierarchical-volume-encoding.md)
A spatial representation technique that uses multiple 3D feature volumes at different resolutions to encode 3D space, optimized jointly with Multi-Layer Perceptrons (MLPs) to improve surface reconstruction quality. It solves the problem of "shape crushing" in neural implicit surface reconstruction by enforcing spatial smoothness through low-resolution voxels, which prevents the MLP from overfitting to high-frequency noise. It sets itself apart from single large-width volume approaches by leveraging the fact that low-resolution voxels represent large spaces with a single code, thereby smoothing the space and preserving 3D shape integrity.

### IRIS Neural Architecture
- [S1] A neural architecture for IRIS that uses Ray-Coherent Aggregation (RCA) and a multi-resolution Hash Grid for feature initialization, followed by implicit geometry and color decoding MLPs.
- [S1] Feature initialization is performed using a multi-resolution Hash Grid with 16 levels, spanning a resolution range from N_min = 16 to N_max = 8192 with a geometric growth factor.
- [S1] Implicit geometry decoder: Shallow MLP with 2 hidden layers of 64 units and ReLU activations. Accepts 32-dimensional aggregated feature input and produces 16-dimensional output vector [S1].
- [S1] RGB network: Shares identical architecture with geometry decoder (2 layers, 64 hidden units). Predicts final 3-channel color value based on concatenation of geometric latent embedding and view direction [S1].
- [S1] View direction encoding: Encoded via Spherical Harmonics (SH).
- [S1] RCA window size: N = 2.
- [S1] Hash Grid: 16 levels, resolution range N_min=16 to N_max=8192, geometric growth factor, 2 feature dimensions per level, hash map size 2^21.
- [S1] Geometry decoder output: 16-dimensional vector, where the first channel is raw density σ, and the remaining 15 channels are the latent embedding for color decoding.

### Neural Light Field Probes
- [S2] A scene representation that models the light field as a set of local feature probes, each parameterized by a 3D position and multi-channel 2D spherical feature maps, enabling multi-scale rendering and efficient large-scale reconstruction without global scene contraction.
- [S2] Decompose global scene coordinates into local coordinates based on the camera trajectory to create flexible, scale-agnostic modeling.
- [S2] Index point features on camera-adjacent probes rather than point-adjacent probes to leverage local spherical projections.
- [S2] Store a 3D point across different probes as a multi-scale pyramid (mipmaps) where nearby areas use higher resolution and distant areas use lower resolution, conforming to perspective projection.
- [S2] K: The number of neighboring feature probes selected for querying, determined by the distance between the target camera center and the probe centers.
- [S2] Differs from scene contraction [6] by relaxing the single scene center assumption and retaining multiple representation centers for local encoding. Differs from standard grid-based methods by indexing on camera-adjacent probes instead of point-adjacent probes, avoiding cone tracing or multiple samples [S2].

## Background
Hash Grid Neural Fields originated from the need to accelerate the training and inference of neural implicit representations [G]. The core concept of multi-resolution hash encoding was introduced in the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" by Müller et al. in 2022 [G]. This work demonstrated that sparse hash tables could replace dense positional encoding or deep MLPs, drastically reducing memory footprint and computation time while maintaining high-frequency detail reconstruction capabilities [G]. The method has since become a standard component in many modern neural rendering pipelines, including [NeuS2](10215-neus2-network-architecture.md) for surface reconstruction and [Neural Volumes](1497-neural-volumes-with-multi-resolution-hash-encoding.md) for volume rendering [G]. Variants like [Lagrangian Hashing](3242-lagrangian-hashing.md) and [HexPlaneField](16176-hexplanefield.md) have extended the concept to handle dynamic scenes and adaptive feature distributions [G].

## Sources
[S1] IRIS: Intersection-aware Ray-based Implicit Editable Scenes, https://doi.org/10.48550/arXiv.2603.15368, fetched 2026-10-29
[S2] NeLF-Pro: Neural Light Field Probes for Multi-Scale Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01875, fetched 2026-10-27
