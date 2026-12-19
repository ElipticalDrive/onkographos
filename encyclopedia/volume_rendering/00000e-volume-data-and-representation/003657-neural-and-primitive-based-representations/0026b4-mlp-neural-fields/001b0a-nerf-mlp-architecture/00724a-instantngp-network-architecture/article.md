# InstantNGP Network Architecture

Also called: Instant Neural Graphics Primitives, Instant Neural Graphics Primitives Network, Instant Neural Graphics Primitives Network Architecture, InstantNGP MLP, InstantNGP MLP Architecture

## Overview
InstantNGP is a neural field architecture designed to train Neural Radiance Fields (NeRF) in approximately 5 seconds by combining multiresolution hash encoding with customized hardware optimizations [S3, unofficial]. It sets itself apart from its parent [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by replacing the computationally expensive positional encoding with a learnable, sparse multiresolution hash grid, enabling interactive training speeds while maintaining high-quality reconstruction [S2, S3, unofficial]. Unlike standard NeRF MLPs which require hundreds of thousands of iterations, InstantNGP achieves convergence in roughly 20,000 iterations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in \mathbb{R}^3$ [G].
*   **Output:** Volume density $\sigma$ and emitted color $\mathbf{c}$ [G].

**Data Structures:**
The core data structure is the multiresolution hash grid [S2, unofficial]. It consists of $L=16$ levels [S1]. Each level $l \in \{0, \dots, 15\}$ has a resolution $R_l$ ranging from $32^3$ to $2048^3$ [S1]. A global hash dictionary of size $2^{22}$ maps coordinates to feature vectors [S1]. Each entry stores a feature vector of dimension $F=8$ [S1]. Input coordinates are mapped to the hash grid using a bounding box scale parameter [G].

**Numbered Steps:**
1.  **Positional Encoding (Hash Grid):** For each level $l$ from $0$ to $15$: scale input $\mathbf{x}$ by $R_l$ and compute integer grid indices $\mathbf{i}_l = \lfloor \mathbf{x} \cdot R_l \rfloor$ [G]. Hash $\mathbf{i}_l$ into the global hash table to retrieve a base index [G]. Perform trilinear interpolation between the 8 neighboring grid points to obtain a feature vector $\mathbf{f}_l \in \mathbb{R}^8$ [G]. Concatenate all $\mathbf{f}_l$ to form the encoded position vector $\mathbf{e}_x \in \mathbb{R}^{128}$ [G].
2.  **Directional Encoding (Spherical Harmonics):** Encode viewing direction $\mathbf{d}$ using spherical harmonics of degree 3 [S1]. This produces a feature vector $\mathbf{e}_d \in \mathbb{R}^9$ [G].
3.  **Density Network (SDF/RGB Network):** Concatenate $\mathbf{e}_x$ and $\mathbf{e}_d$ [G]. Pass through an MLP with 1 hidden layer of 256 units and softplus activation [S1]. Output density $\sigma$ [G].
4.  **Color Network (RGB Network):** Concatenate $\mathbf{e}_x$ and $\mathbf{e}_d$ [G]. Pass through an MLP with 4 hidden layers of 256 units and ReLU activation [S1]. Output color $\mathbf{c}$ [G].
5.  **Rendering:** Use the predicted $\sigma$ and $\mathbf{c}$ in a standard volume rendering integral along the ray [G].

**Formulas:**
*   Not given in the sources. Standard implementations for coordinate hashing and trilinear interpolation are provided in the pseudocode [G].

**Parameters:**
*   **Hash Levels ($L$):** 16 [S1].
*   **Feature Dimension ($F$):** 8 [S1].
*   **Hash Table Size:** $2^{22}$ [S1].
*   **Optimizer:** Adam [S2, unofficial].
*   **Learning Rate Schedule:** $10^{-2} \to 10^{-4}$ [S2, unofficial].
*   **Iterations:** 20,000 [S2, unofficial].
*   **Loss Function:** Huber Loss with $\delta=0.1$ [S3, unofficial].
*   **Sampler:** DensityGridSampler with update density frequency of 16 [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision/Implementation:** The original implementation is written entirely in CUDA for extreme efficiency, making it difficult to modify or use in Python frameworks without significant coupling issues [S3, unofficial].
*   **Boundaries:** The hash encoding assumes inputs are within a normalized range, requiring scaling via a bounding box parameter for unbounded scenes [G].
*   **Degenerate Input:** Sparse point clouds (e.g., downsampled to 2 million points) can be handled, but performance depends on the robustness of the hash grid initialization [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_function(coords):
    # Standard polynomial hash mapping 3D integer coordinates to [0, 2^22)
    # Not given in the sources [G]
    h = 0
    for c in coords:
        h = (h * 73856093 + c) & 0x3FFFFF
    return h

def get_neighbors(grid_coords):
    # Returns the 8 corner integer coordinates surrounding the fractional position
    # Not given in the sources [G]
    return [
        (grid_coords[0], grid_coords[1], grid_coords[2]),
        (grid_coords[0] + 1, grid_coords[1], grid_coords[2]),
        (grid_coords[0], grid_coords[1] + 1, grid_coords[2]),
        (grid_coords[0] + 1, grid_coords[1] + 1, grid_coords[2]),
        (grid_coords[0], grid_coords[1], grid_coords[2] + 1),
        (grid_coords[0] + 1, grid_coords[1], grid_coords[2] + 1),
        (grid_coords[0], grid_coords[1] + 1, grid_coords[2] + 1),
        (grid_coords[0] + 1, grid_coords[1] + 1, grid_coords[2] + 1),
    ]

def get_trilinear_weights(frac_coords, grid_coords):
    # Computes interpolation weights for the 8 corners based on fractional distance
    # Not given in the sources [G]
    w = []
    for i in range(8):
        wx = 1.0 if (i & 1) == 0 else frac_coords[0] - grid_coords[0]
        wy = 1.0 if (i & 2) == 0 else frac_coords[1] - grid_coords[1]
        wz = 1.0 if (i & 4) == 0 else frac_coords[2] - grid_coords[2]
        w.append(wx * wy * wz)
    return w

def gather_features(hash_table, neighbors):
    # Fetches feature vectors from the hash table using the neighbor indices
    # Not given in the sources [G]
    return [hash_table[hash_function(n)] for n in neighbors]

def spherical_harmonics_3(d):
    # Computes 9 spherical harmonic coefficients for degree 3
    # Not given in the sources [G]
    x, y, z = d
    return [
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        -1.092548 * y * z,
        0.315392 * (3 * z * z - 1),
        -1.092548 * x * z,
        0.546274 * (x * x - y * y)
    ]

def linear(x, y, weight, bias):
    # Standard linear combination
    # Not given in the sources [G]
    return [weight[i] * x[i] + y[i] for i in range(len(x))]

def softplus(x):
    # Softplus activation function
    # Not given in the sources [G]
    return [math.log(1 + math.exp(v)) for v in x]

def relu(x):
    # ReLU activation function
    # Not given in the sources [G]
    return [max(0, v) for v in x]

def instantngp_forward(x, d, hash_table, levels=16, resolutions=None, feature_dim=8):
    """
    x: list of 3 floats, 3D position
    d: list of 3 floats, viewing direction
    hash_table: dict, hash dictionary of size 2^22
    levels: int, number of hash levels (16)
    resolutions: list of int, resolutions for each level [32, 64, ..., 2048]
    """
    if resolutions is None:
        resolutions = [32 * (2 ** i) for i in range(levels)]
        
    encoded_features = []
    
    # Step 1: Multiresolution Hash Encoding
    for l in range(levels):
        res = resolutions[l]
        # Scale and truncate to integer grid indices
        grid_coords = [int(math.floor(v * res)) for v in x]
        
        # Hash the coordinates to find the base index in the hash table
        base_idx = hash_function(grid_coords)
        
        # Retrieve features from the 8 neighboring vertices
        neighbors = get_neighbors(grid_coords)
        weights = get_trilinear_weights([v * res for v in x], grid_coords)
        
        # Gather features from hash table
        neighbor_features = gather_features(hash_table, neighbors)
        
        # Interpolate
        f_l = [sum(w * feat[i] for w, feat in zip(weights, neighbor_features)) for i in range(feature_dim)]
        encoded_features.extend(f_l)
        
    # Concatenate features from all levels
    e_x = encoded_features  # Shape: (levels * feature_dim,)
    
    # Step 2: Spherical Harmonics Encoding for Direction
    # Degree 3 SH produces 9 coefficients
    e_d = spherical_harmonics_3(d)
    
    # Step 3: Density Network (Small MLP)
    # 1 hidden layer, 256 units, Softplus
    # Weights and biases are assumed to be initialized elsewhere [G]
    h = softplus(linear(e_x + e_d, weight1, bias1))
    sigma = linear(h, weight2, bias2)[0] # Output scalar
    
    # Step 4: Color Network (Large MLP)
    # 4 hidden layers, 256 units, ReLU
    h = relu(linear(e_x + e_d, w1, b1))
    h = relu(linear(h, w2, b2))
    h = relu(linear(h, w3, b3))
    h = relu(linear(h, w4, b4))
    color = linear(h, w5, b5) # Output vector (3,)
    
    return sigma, color
```

## Subtopics

### [Tiny MLP for Density and Color Estimation](8555-tiny-mlp-for-density-and-color-estimation.md)
A small Multi-Layer Perceptron (MLP) that nonlinearly maps the Ripmap-Encoding feature vector and the view direction to the density and color of a sampled sphere. It sets itself apart from its parent [InstantNGP Network Architecture](5049-instantngp-network-architecture.md) by using a fixed, narrow width (128) and a specific two-stage architecture that separates density estimation from view-dependent color prediction, optimized for fused half-precision operations via tiny-cuda-nn.

### [HyperINR](10461-hyperinr.md)
HyperINR is a hypernetwork architecture that directly predicts the weights of a compact Implicit Neural Representation (INR) conditioned on scene parameters, enabling interactive volumetric path tracing with inference times less than 1ms. It differs from standard INRs, which require millions of operations per forward pass and are too slow for interactive visualization, and from data interpolation methods, which operate on data values rather than network weights and are less accurate for unseen parameters. By using a shared synthesis function and interpolating encoding weights via an ensemble of multi-resolution hash encoders organized in a KD-tree, HyperINR achieves up to 100× faster inference than teacher models like CoordNet while maintaining high reconstruction quality.

### [Hybrid Fourier-Hash Encoding](13021-hybrid-fourier-hash-encoding.md)
Hybrid Fourier-Hash Encoding is a neural geometry representation technique that combines low-dimensional Fourier positional encoding with learnable multi-scale hash features to improve the continuity of the signed distance function (SDF) and satisfy eikonal constraints. It addresses the non-smooth solutions and poor gradient continuity produced by hash encoding alone, which arises from the discontinuous nature of features on discrete grids. Unlike the baseline InstantNGP architecture which uses only hash encoding, this method decouples geometry from appearance by extracting features from an intermediate connected layer, ensuring hash encoding encodes only geometry.

### [INGP-NeRF](13366-ingp-nerf.md)
INGP-NeRF is a spike-based neural radiance field implementation that integrates the Instant Neural Graphics Primitives (InstantNGP) multiresolution hash-grid encoding with Leaky Integrate-and-Fire (LIF) neuron dynamics for density and color estimation. It distinguishes itself from standard NeRF MLPs by replacing continuous activations with spiking neurons to accumulate temporal estimates of radiance, enabling adaptive time-step training for enhanced reconstruction quality.

### [Unbounded Hash-Grid with Negative Integer Mapping](13889-unbounded-hash-grid-with-negative-integer-mapping.md)
This method extends the Instant-NGP hash-grid encoding to support unbounded input domains by modifying the hash function to handle negative integers without structured collisions. It solves the problem of applying neural field representations, originally designed for normalized $[0, 1]^d$ inputs, to large-scale scenes with arbitrary coordinate ranges. It differs from its parent [InstantNGP Network Architecture](5049-instantngp-network-architecture.md) by replacing the bounded hash lookup with a negative-integer-aware mapping and by computing positional gradients directly from interpolation weights rather than assuming non-differentiable sample positions.

### [INGeo](15132-ingeo.md)
INGeo is a method that accelerates 3D scene reconstruction training by leveraging noisy geometry priors (e.g., from RGB-D sensors or COLMAP) converted into an occupancy grid, aiming for instant reconstruction on edge devices. It builds on [InstantNGP Network Architecture](5049-instantngp-network-architecture.md) by initializing the occupancy grid with prior geometry and applying density scaling to ensure rays terminate quickly at the surface, addressing the slow convergence of randomly initialized weights.

### [Scene Scale Consistency Scoring](15618-scene-scale-consistency-scoring.md)
Scene Scale Consistency Scoring (SSCS) is a post-processing heuristic that detects and removes floating artifacts in neural radiance fields by comparing occupancy grids from models trained with different bounding box scales. It distinguishes itself from sibling methods like Occupancy Clustering by exploiting the geometric invariance of real scene structures against the scale-dependent manifestation of artifacts, thereby filtering out inconsistent density before clustering is applied.

### [Unrestricted Color Network (UCN) Distillation](16596-unrestricted-color-network-ucn-distillation.md)
Unrestricted Color Network (UCN) Distillation is a knowledge distillation method that trains a student network to replicate the diffuse color output of a Palette Color Network (PCN) teacher model without enforcing palette constraints, enabling Non-Photorealistic Style Editing (NPSE). Unlike traditional NeRF stylization that discards view-dependent color to maintain consistency, UCN optimizes diffuse color during training and combines it with specular color during inference to preserve lighting effects.

### [Instant-NGP AABB Scale Parameter](22604-instant-ngp-aabb-scale-parameter.md)
The `aabb_scale` parameter controls the spatial extent of the axis-aligned bounding box (AABB) used for spatial hashing and grid construction in Instant-NGP. It scales the scene so that camera positions average 1 unit from the origin when set to 1. Unlike standard SfM-MVS pipelines where mesh definition is highly detailed, Instant-NGP models show lower definition but remain comparable when `aabb_scale` is optimized to 8 or 16.

### Flash Cache Implementation
*   **Parameters:** Maximum grid resolution for the fast cache NGP is 256 [S5]. The MLP architecture uses a 4-layer 128-hidden-unit MLP [S5]. The number of sample-point distances predicted ($S$) is 8 [S5]. The hash map size for all NGPs is $2^{19}$ [S5].

### Upsampling Activations
*   **Definition:** An extension that reduces processing time by computing intermediate network activations at a lower resolution and upsampling them to full resolution before density proposal [S6].
*   **Steps:** Record intermediate activations $A^{(\ell)}$ at a reduced resolution of $w/2 \times h/2 \times N_c/2 \times N_h$. Upsample the reduced-resolution activations to full resolution using nearest neighbor interpolation [S6].
*   **Parameters:** Layer index $\ell$ is best set to 1 [S6]. Function configuration $f2$ performed best for Blender and LLFF datasets [S6].
*   **Performance:** On the Blender dataset with $\ell=1$ and $f2$, the method achieves PSNR 23.69, SSIM 0.704, LPIPS 0.267 with a 44% speedup over the baseline [S6].
*   **Comparison:** Differs from full-resolution activation extraction by trading negligible visual quality loss for significant speedup, whereas DONeRF filters along depth and neighboring rays for smoothing [S6].
*   **Usage:** Applied to NeRF and Mip-NeRF architectures on Blender and LLFF datasets to reduce processing time [S6].

### Instant-NGP adapted NeuS
*   **Definition:** An adaptation of the NeuS implicit SDF geometry learning method optimized with Instant-NGP for efficient training [S7].
*   **Parameters:** Trained using the default configuration of Instant-NGP [S7].

## Operating characteristics
*   **Time Complexity:** Training is extremely fast, approximately 133 iterations per second [S3, unofficial]. Total training time is around 5 seconds for convergence [S3, unofficial].
*   **Memory Complexity:** The hash grid consumes significant memory. With 16 levels, feature dimension 8, and hash table size $2^{22}$, the memory footprint is substantial but sparse [S1]. Total parameters are approximately 374M [S1].
*   **Measured Performance:** JNeRF successfully reproduced the speed and point count of the original Instant-NGP paper, achieving ~133 iter/s [S3, unofficial]. Other frameworks showed gaps in both metrics [S3, unofficial].
*   **Scaling:** Performance scales with GPU memory for the hash table size. The original CUDA implementation is highly optimized for NVIDIA hardware [S3, unofficial].
*   **Strengths:** Extremely fast training and rendering; high-quality results; efficient memory usage via sparse hashing [S2, S3, unofficial].
*   **Limitations:** Difficult to modify due to tight CUDA coupling [S3, unofficial].
*   **When to Use:** When rapid prototyping or interactive training is required [G].
*   **When Not to Use:** Not given in the sources.

## Background
InstantNGP was introduced by Müller et al. in 2022 [S3, unofficial]. It gained significant attention in both academia and industry, with the GitHub repository receiving over 7,000 stars [S3, unofficial]. The method was designed to address the slow training times of traditional NeRFs by leveraging multiresolution hash encoding and hardware-specific optimizations [S3, unofficial]. It has since inspired numerous variants and adaptations, including those for SDF reconstruction, inverse rendering, and dynamic scenes [S1, S5, S7].

## Sources
[S1] Spatially-Adaptive Hash Encodings for Neural Surface Reconstruction, https://doi.org/10.1109/wacv61041.2025.00293, fetched 2026-10-26
[S2] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
[S3] Jittor开源: JNeRF带你5秒训好NeRF, https://cg.cs.tsinghua.edu.cn/jittor/news/2022-06-01-12-52-00-00-jnerf/, fetched 2026-10-30 (unofficial)
[S4] Point-NeuS: Point-Guided Neural Implicit Surface Reconstruction by Volume Rendering, https://doi.org/10.48550/arXiv.2310.07997, fetched 2026-10-30 (unofficial)
[S5] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S6] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
[S7] Dynamic Mesh-Aware Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00042, fetched 2026-10-26
