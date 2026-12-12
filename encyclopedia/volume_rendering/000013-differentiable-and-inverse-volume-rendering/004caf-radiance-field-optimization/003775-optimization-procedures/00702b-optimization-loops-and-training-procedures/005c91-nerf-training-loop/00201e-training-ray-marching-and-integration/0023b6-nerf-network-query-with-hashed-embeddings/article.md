# NeRF Network Query with Hashed Embeddings

Also called: NeRF with Multiresolution Hash Encoding, NeRF with Hash Encoding, Instant-NGP NeRF, HashNeRF query

## Overview
This method queries a neural radiance field using a multiresolution hash encoding to map 3D spatial coordinates and 2D view directions to feature vectors, enabling fast training and rendering of volumetric scenes [S4]. It sets itself apart from standard NeRF by replacing expensive positional encoding with a learnable, sparse hash grid that allows for high-frequency detail capture with significantly reduced training time and memory overhead [S4]. It builds on [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md) by providing the efficient feature extraction step required for the differentiable ray marcher [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D query positions $\mathbf{x} \in \mathbb{R}^3$ and view directions $\mathbf{d} \in \mathbb{R}^3$ (unit vectors) [G].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and RGB color $\mathbf{c} \in \mathbb{R}^3$ [G].

**Data Structures:**
The core data structure is a set of $L$ resolution levels for the hash grid [G].
*   **Hash Table:** A global hash table of size $2^{21}$ (2 million) entries maps hashed coordinates to feature vectors [S4].
*   **Feature Vectors:** Each entry stores a feature vector of dimension $F=2$ [S4].
*   **Resolutions:** For each level $l \in \{0, \dots, L-1\}$, a resolution $N_l$ defines the grid size. The coordinates are scaled by $N_l$ before hashing [G]. Typical resolutions follow a geometric progression (e.g., $2^7, 2^8, \dots, 2^{19}$) [S4].
*   **MLP Weights:** Two MLPs store the trainable parameters:
    1.  **Density MLP:** 1 hidden layer, 64 neurons [S4].
    2.  **Color MLP:** 2 hidden layers, 64 neurons each [S4].

**Numbered Steps:**

1.  **Ray Sampling:** Generate a batch of rays $\mathbf{r}_i(t) = \mathbf{o}_i + t\mathbf{d}_i$ from camera poses. Sample $N$ points along each ray at positions $\mathbf{x}_j$ [S1, unofficial][S2].
2.  **Position Embedding:** For each query position $\mathbf{x}_j$:
    a.  For each resolution level $l$, scale the position: $\mathbf{x}'_j = \mathbf{x}_j \cdot N_l$ [G].
    b.  Hash the integer coordinates of $\mathbf{x}'_j$ to an index in the global hash table using a simple hash function (e.g., XOR folding) [G].
    c.  Retrieve the feature vector $\mathbf{f}_{j,l}$ from the hash table at the computed index [G].
    d.  Concatenate the feature vectors from all $L$ levels: $\mathbf{y}_j = [\mathbf{f}_{j,0}; \mathbf{f}_{j,1}; \dots; \mathbf{f}_{j,L-1}]$ [G]. The dimension of $\mathbf{y}_j$ is $L \times F$ [G].
    *   *Note:* Concatenation is preferred over reduction (summing) to preserve dimensionality and allow parallel processing of resolutions [S4].
3.  **Direction Embedding:** Project the view direction $\mathbf{d}_j$ onto the first 16 coefficients of the spherical harmonics basis (up to degree 4) to obtain $\mathbf{d}_{SH} \in \mathbb{R}^{16}$ [S4].
4.  **Density Prediction:** Pass $\mathbf{y}_j$ through the Density MLP:
    $$ \mathbf{h}_j = \text{MLP}_{\text{density}}(\mathbf{y}_j) $$
    The first element of $\mathbf{h}_j$ is treated as the log-space density: $\log(\sigma_j) = \mathbf{h}_j[0]$ [S4]. Thus, $\sigma_j = \exp(\mathbf{h}_j[0])$ [S4].
5.  **Color Prediction:** Concatenate the output of the Density MLP (all 16 values) with the spherical harmonics direction encoding [S4].
    $$ \mathbf{z}_j = [\mathbf{h}_j; \mathbf{d}_{SH}] $$
    $$ \mathbf{c}_j = \text{MLP}_{\text{color}}(\mathbf{z}_j) $$
    Apply a sigmoid activation if training on low dynamic-range (sRGB) data, or an exponential activation for high dynamic-range (linear HDR) data [S4].
6.  **Batching:** To avoid Out-Of-Memory (OOM) errors, process the queries in batches of size `netchunk` (default $1024 \times 64$) [S3, unofficial].
7.  **Invalid Point Handling:** If a point is sampled outside the valid voxel set $V$ (i.e., $\mathbf{x}_j \notin V$), set $\sigma_j = 0$ to avoid unnecessary queries and NaNs [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class HashGrid:
    def __init__(self, num_levels=16, level_size=2**19, base_resolution=16, feature_dim=2):
        self.num_levels = num_levels
        self.level_size = level_size
        self.base_resolution = base_resolution
        self.feature_dim = feature_dim
        # Global hash table: (num_levels, level_size, feature_dim)
        self.embeddings = nn.Parameter(torch.randn(num_levels, level_size, feature_dim))

    def forward(self, x):
        """
        x: (N, 3) tensor of 3D coordinates
        Returns: (N, num_levels * feature_dim) concatenated features
        """
        N = x.shape[0]
        all_features = []
        
        for l in range(self.num_levels):
            # Calculate resolution for this level
            resolution = self.base_resolution * (2 ** l)
            
            # Scale coordinates to grid
            x_scaled = x * resolution
            
            # Convert to integer coordinates
            x_int = torch.floor(x_scaled).long()
            
            # Hashing: XOR folding of coordinates
            hash_idx = (x_int[:, 0] ^ x_int[:, 1]) ^ x_int[:, 2]
            
            # Modulo to fit in table size
            hash_idx = hash_idx % self.level_size
            
            # Gather features
            features = self.embeddings[l, hash_idx] # (N, feature_dim)
            all_features.append(features)
            
        # Concatenate features from all levels
        return torch.cat(all_features, dim=1)

class NeRFQuery(nn.Module):
    def __init__(self, num_levels=16, feature_dim=2, hidden_dim=64):
        super().__init__()
        self.grid = HashGrid(num_levels=num_levels, feature_dim=feature_dim)
        
        # Density MLP: 1 hidden layer
        self.density_mlp = nn.Sequential(
            nn.Linear(num_levels * feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 16) # Output 16 values
        )
        
        # Color MLP: 2 hidden layers
        # Input: 16 (from density MLP) + 16 (SH direction) = 32
        self.color_mlp = nn.Sequential(
            nn.Linear(16 + 16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3) # RGB output
        )
        
        self.use_sigmoid = True # Or False for HDR

    def spherical_harmonics(self, d, degree=4):
        """
        Project direction d onto SH basis up to degree 4 (16 coefficients).
        Standard SH projection implementation [G].
        """
        # Standard spherical harmonics projection up to degree 3 (16 coefficients)
        # Implementation omitted; uses standard SH basis functions [G]
        return torch.zeros(d.shape[0], 16, device=d.device)

    def forward(self, positions, directions):
        """
        positions: (N, 3)
        directions: (N, 3)
        Returns: sigma (N,), color (N, 3)
        """
        # 1. Hash Encoding
        y = self.grid(positions) # (N, L*F)
        
        # 2. Density MLP
        h = self.density_mlp(y) # (N, 16)
        sigma = torch.exp(h[:, 0]) # (N,)
        
        # 3. Direction Encoding
        d_sh = self.spherical_harmonics(directions) # (N, 16)
        
        # 4. Color MLP
        # Concatenate density MLP output (all 16 values) with SH direction
        z = torch.cat([h, d_sh], dim=1) # (N, 32)
        color = self.color_mlp(z) # (N, 3)
        
        if self.use_sigmoid:
            color = torch.sigmoid(color)
        else:
            color = torch.exp(color) # For HDR
            
        return sigma, color
```

**Parameters:**
*   `num_levels`: Number of resolution levels (e.g., 16) [S4].
*   `level_size`: Size of the hash table (e.g., $2^{21}$) [S4].
*   `feature_dim`: Dimension of feature vectors per level (typically 2) [S4].
*   `netchunk`: Batch size for network evaluation (e.g., 1024*64) [S3, unofficial].
*   `max_iteration`: 1,000,000 for some variants like VaxNeRF [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Different coordinates may map to the same hash index, causing "grainy" microstructure artifacts. The MLP cannot fully compensate for this [S4].
*   **Out-of-Bounds Points:** Points sampled outside the defined voxel set must be handled (e.g., by setting density to 0) to prevent NaNs and wasted computation [S1, unofficial].
*   **Precision:** Floating-point precision in hashing and coordinate scaling can affect high-frequency detail capture [S4].

## Subtopics

### [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md)
HybridNeRF combines coarse-level learnable positional encoding with fine-level multi-resolution hash encoding. It sets itself apart by replacing fixed positional encoding at coarse levels with learnable weights modulated by cone-tracing features, and using a larger coarsest resolution $N_{min}$ with fewer fine levels to reduce parameters while maintaining quality. Choose it when balancing high-frequency detail capture with training efficiency and parameter count is critical. See [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md).

### [MVS Network Query](7517-mvs-network-query.md)
MVS Network Query prepares inputs for a neural network by embedding points and view directions, then applies the network in batches. It differs by explicitly handling multi-view geometric consistency through angle and point features derived from camera poses and depth candidates. Choose it when multi-view geometric consistency is required. See [MVS Network Query](7517-mvs-network-query.md).

### [SqueezeNeRF](8704-squeezenerf.md)
SqueezeNeRF factorizes the position-dependent MLP into three separate 2D networks operating on coordinate pairs $(x,y)$, $(y,z)$, and $(z,x)$. It sets itself apart by replacing the dense 3D position cache with 2D caches, reducing memory complexity from $O(n^3)$ to $O(n^2)$. Choose it for real-time inference with significantly lower memory overhead. See [SqueezeNeRF](8704-squeezenerf.md).

### [VoxNeRF](8865-voxnerf.md)
VoxNeRF integrates explicit scene geometry priors (mesh, point cloud, or depth map) with implicit radiance field representation. It sets itself apart by using a Sparse Voxel Octree (SVO) to model geometric uncertainty, guiding a hybrid sampling strategy that concentrates samples near the estimated surface. Choose it to improve sampling efficiency and reconstruction accuracy in ill-posed geometry recovery. See [VoxNeRF](8865-voxnerf.md).

### [Deformation Field Integration for Telepresence](10866-deformation-field-integration-for-telepresence.md)
This method extends FastNeRF to support dynamic, expression-driven head avatars by integrating a learnable deformation field network ($F_{deform}$) and a non-trainable skeletal deformation field ($F_{bone}$). It sets itself apart by warping sample positions based on an expression vector before querying the radiance field, handling temporal expression parameters explicitly. Choose it for animatable 3D heads from static multi-view images. See [Deformation Field Integration for Telepresence](10866-deformation-field-integration-for-telepresence.md).

### [HDR-HexPlane](13548-hdr-hexplane.md)
HDR-HexPlane is a framework for dynamic scenes that learns 3D scene representations from dynamic 2D images captured with various exposures. It sets itself apart by explicitly separating the modeling of dynamic scene geometry/radiance from the learning of scene illumination (exposure) and incorporating temporal information (timestamp $t$) into the HexPlane representation. Choose it for novel view synthesis with adjustable exposure levels in dynamic scenes. See [HDR-HexPlane](13548-hdr-hexplane.md).

### [Multi-scale PointNeRF++ Feature Aggregation](13651-multi-scale-pointnerf-feature-aggregation.md)
Multi-scale PointNeRF++ obtains radiance and density for a query point by operating on a sparse, hierarchical point cloud representation at multiple granularity levels. It sets itself apart by naturally filling empty regions by averaging feature embeddings over valid scale levels where neighbors exist, avoiding failure-prone region-growing heuristics. Choose it for rendering in empty regions without relying on heuristics. See [Multi-scale PointNeRF++ Feature Aggregation](13651-multi-scale-pointnerf-feature-aggregation.md).

### [FourieRF](15185-fourierf.md)
FourieRF is a few-shot NeRF estimation method that prevents high-frequency artifacts and catastrophic overfitting by parameterizing grid-based features with a Fourier Transform prior. It sets itself apart by using an explicit curriculum training procedure to progressively increase the maximum learnable Fourier frequency, ensuring stable convergence on sparse data. Choose it for few-shot NeRF estimation with frequency control. See [FourieRF](15185-fourierf.md).

### [Appearance Matching](15579-appearance-matching.md)
Appearance matching is a post-training optimization procedure used in multi-block neural radiance field frameworks to ensure visual consistency across block boundaries. It sets itself apart by freezing network weights and optimizing only latent codes or specific appearance parameters, whereas siblings integrate appearance handling into the primary forward pass. Choose it to fix appearance discontinuities in Block-NeRFs. See [Appearance Matching](15579-appearance-matching.md).

### [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md)
This family of methods addresses high-frequency aliasing artifacts (floaters, noise) and overfitting inherent in multi-resolution hash-encoded NeRFs. It sets itself apart by explicitly modifying the training objective or network inputs to suppress high-frequency discontinuities, either through dual-model depth consistency, scale-space variance injection, or statistical down-weighting of hash queries. Choose it when training on sparse or unstructured input data. See [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md).

### [NeRF-W](15666-nerf-w.md)
NeRF-W extends NeRF to handle unconstrained internet photo collections by modeling temporal modifications, specifically variable illuminations and transient objects. It sets itself apart by introducing per-image appearance embeddings and a secondary transient MLP head to model dynamic content. Choose it for scenes with significant temporal changes and transient objects. See [NeRF-W](15666-nerf-w.md).

### [UniSDF-based Latent NeRF](17022-unisdf-based-latent-nerf.md)
UniSDF-based Latent NeRF utilizes UniSDF, a signed distance function (SDF) based volume rendering approach, to decouple geometry from appearance. It sets itself apart by explicitly leveraging SDF-based mesh extraction to compute physically-based shading normals and radiance cues, rather than relying solely on differentiable volume rendering. Choose it for generating relightable 3D assets. See [UniSDF-based Latent NeRF](17022-unisdf-based-latent-nerf.md).

### [RawNeRF](17244-rawnerf.md)
RawNeRF is a method for High Dynamic Range (HDR) view synthesis and denoising that adapts Mip-NeRF to train directly on raw linear images. It sets itself apart by optimizing the neural radiance field in the linear raw domain, allowing it to recover correct colors in dark regions and unclipped highlights lost in standard camera pipelines. Choose it for HDR view synthesis and denoising. See [RawNeRF](17244-rawnerf.md).

### [Neural Duplex Radiance Field](17643-neural-duplex-radiance-field.md)
The Neural Duplex Radiance Field is a real-time view synthesis method that replaces dense volumetric ray marching with a two-surface proxy representation. It sets itself apart by abandoning per-point MLP queries in favor of vertex-attached features interpolated via hardware rasterization, relying on explicit mesh proxies rather than hybrid voxel/grid structures. Choose it for real-time view synthesis where computational bottleneck of deep MLPs is critical. See [Neural Duplex Radiance Field](17643-neural-duplex-radiance-field.md).

### [NeuRay Occlusion-Aware Parameterization](18695-neuray-occlusion-aware-parameterization.md)
NeuRay parameterizes visibility and hitting probability directly using an occlusion probability function $t(z)$, rather than deriving them from volume density. It sets itself apart by computing visibility directly from $t(z)$ as $v_i = 1 - t(z_i)$, allowing efficient computation without multiple network forward passes per sample. Choose it for efficient visibility computation. See [NeuRay Occlusion-Aware Parameterization](18695-neuray-occlusion-aware-parameterization.md).

### [SHINE-Mapping](20278-shine-mapping.md)
SHINE-Mapping is a large-scale incremental 3D mapping system that represents the environment as a continuous Signed Distance Field (SDF) using sparse hierarchical implicit neural representations. It sets itself apart by using a sparse hash-table-based octree with feature update regularization to prevent catastrophic forgetting while maintaining limited memory usage, supporting incremental extension without pre-allocated memory. Choose it for memory-efficient, real-time mapping for autonomous robots. See [SHINE-Mapping](20278-shine-mapping.md).

### [NeRF-LiDAR](20283-nerf-lidar.md)
NeRF-LiDAR generates realistic LiDAR point clouds and semantic labels by leveraging real-world images and sparse LiDAR data to learn an implicit neural radiance field representation. It sets itself apart from physics-based simulators and reconstruction-based methods by using multi-view images and sparse LiDAR signals to implicitly reconstruct the scene and avoid domain gaps. Choose it for generating realistic LiDAR point clouds and semantic labels from sparse data. See [NeRF-LiDAR](20283-nerf-lidar.md).

### [DINER (Disorder-Invariant Implicit Neural Representation)](21718-diner-disorder-invariant-implicit-neural-representation.md)
DINER is an Implicit Neural Representation (INR) technique that augments a traditional INR backbone with a learnable full-resolution hash-table to map input coordinates. It sets itself apart by rearranging the coordinate order to modulate the signal's frequency spectrum, increasing low-frequency components to alleviate spectral bias, and being disorder-invariant. Choose it to improve expressive power of INRs by breaking the paired relationship between input coordinates and output attributes. See [DINER (Disorder-Invariant Implicit Neural Representation)](21718-diner-disorder-invariant-implicit-neural-representation.md).

### [Generative Radiance Fields (GRAF)](21722-generative-radiance-fields-graf.md)
Generative Radiance Fields (GRAF) is a method for 3D-aware image synthesis and shape estimation from unposed images, enabling volume reconstruction without explicit camera pose information. It sets itself apart by using an adversarial training scheme where a generator conditioned on pose, shape, and appearance codes learns to synthesize images that fool a patch-based discriminator. Choose it for 3D-aware synthesis from unposed images. See [Generative Radiance Fields (GRAF)](21722-generative-radiance-fields-graf.md).

### [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md)
Instant NGP-based Surface Rendering repurposes the Instant NGP ray-marching infrastructure for explicit surface reconstruction by treating the radiance field as an occupancy field. It sets itself apart by returning the color of the first sample where the occupancy value exceeds a threshold, resulting in a 2.4× average speedup in FPS compared to the baseline on MipNeRF360 scenes. Choose it for fast explicit surface reconstruction. See [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md).

### [NeuralLift-360](24449-neurallift-360.md)
NeuralLift-360 lifts a single in-the-wild 2D photo to a 3D object with 360° views by combining a depth-aware neural radiance representation (NeRF) with denoising diffusion models. It sets itself apart by integrating a diffusion-based prior distillation loss and CLIP-guided sampling instead of relying solely on multi-view consistency or explicit geometry supervision. Choose it for single-image 3D reconstruction. See [NeuralLift-360](24449-neurallift-360.md).

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to standard NeRF. For example, 5 seconds to accumulate 128 samples at 1080p on a single RTX 3090 GPU for a modular synthesizer scene [S4].
*   **Memory Complexity:** The hash table size is fixed (e.g., $2^{21}$ entries), making memory usage predictable and sparse, unlike dense voxel grids [S4].
*   **Measured Performance:** Rendering performance of 10 frames per second on an RTX 3090 GPU for a large natural 360 scene [S4].
*   **Scaling:** Performance scales well with resolution due to the efficient hash lookup and MLP structure [S4].
*   **Strengths:** Fast training, high rendering speed, ability to capture high-frequency details, and efficient memory usage [S4].
*   **Limitations:** Hash collisions can cause grainy artifacts, which the MLP cannot fully compensate for [S4]. Replacing the MLP with a single linear matrix multiplication compromises quality significantly, failing to capture specular effects and resolve hash collisions [S4].
*   **When to Use:** When fast training and high-quality rendering are required, especially for large scenes or real-time applications [S4].
*   **When Not to Use:** When memory is extremely constrained and hash table size cannot be reduced, or when hash collision artifacts are unacceptable without further regularization [S4].

## Background
The method was introduced by Müller et al. in the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" [S4]. It represents a significant advancement in neural radiance fields by enabling fast and efficient generation of 3D models through the use of multiresolution hash encoding [S13]. The approach has been adopted in various neural rendering frameworks, including VaxNeRF [S1, unofficial] and Instant-NGP [S4].

## Sources
[S1] VaxNeRF: Revisiting the Classic for Voxel-Accelerated Neural Radiance Field, https://doi.org/10.48550/arxiv.2111.13112, fetched 2026-10-26 (unofficial)
[S2] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
[S3] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S4] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
[S5] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S6] AIM 2024 Sparse Neural Rendering Challenge: Methods and Results, https://doi.org/10.1007/978-3-031-91856-8_2, fetched 2026-10-27
[S7] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
[S8] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
[S9] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S10] Conditional-Flow NeRF: Accurate 3D Modelling with Reliable Uncertainty Quantification, https://doi.org/10.1007/978-3-031-20062-5_31, fetched 2026-10-30
[S11] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26
[S12] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26
[S13] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S14] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28
