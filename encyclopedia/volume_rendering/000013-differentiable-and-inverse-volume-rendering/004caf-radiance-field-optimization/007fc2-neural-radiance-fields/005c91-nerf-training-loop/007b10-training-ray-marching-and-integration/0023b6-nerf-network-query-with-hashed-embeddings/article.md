# NeRF Network Query with Hashed Embeddings

Also called: NeRF with Multiresolution Hash Encoding, NeRF with Hash Encoding, Instant-NGP NeRF, HashNeRF query

## Overview
This method accelerates Neural Radiance Field (NeRF) training and rendering by replacing the expensive positional encoding of the original NeRF with a learnable multiresolution hash encoding [S4]. It solves the bottleneck of querying a dense MLP for every sample point by mapping 3D coordinates to a sparse, high-dimensional feature grid, allowing for real-time performance on consumer hardware [S4]. It sets itself apart from standard NeRF by using a hash table for feature storage and from direct voxel lookups by retaining a small MLP to resolve hash collisions and capture view-dependent specularities [S4].

## How it works
**Inputs:**
- Camera rays defined by origin $o$ and direction $d$ [S2].
- Ground truth RGB images $C_i$ and camera poses [S4].
- Hash table parameters: number of resolutions $L$, base table size $T$, and feature dimension per resolution $F$ (typically $F=2$) [S4].

**Outputs:**
- Rendered RGB color $C$ for each pixel.
- Gradients for MLP weights $\theta_c, \theta_f$ [S1, unofficial].

**Data Structures:**
1. **Hash Table:** A flat array of size $T \times L \times F$ [S4]. Each entry stores a feature vector of size $F$ [S4]. The table is indexed by a hash function mapping a 3D coordinate $x$ and resolution level $l$ to an integer index in $[0, T-1]$ [S4].
2. **MLPs:** 
   - **Density MLP:** 1 hidden layer, 64 neurons [S4]. Input: hash-encoded position $y$. Output: 16 values (first is log-density) [S4].
   - **Color MLP:** 2 hidden layers, 64 neurons [S4]. Input: concatenation of Density MLP output and spherical harmonic direction encoding [S4]. Output: RGB color [S4].

**Numbered Steps:**
1. **Ray Sampling:** For each training ray $r(t) = o + td$, sample $N$ points $x_j$ along the ray [S2]. In large scenes, use an occupancy grid to concentrate samples near surfaces and distribute them exponentially [S4].
2. **Hash Encoding:** For each sample point $x_j$, iterate through $L$ resolutions $l \in \{0, \dots, L-1\}$ [S4]. Compute the hash index, retrieve the feature vector $v_{j,l}$, and concatenate all $v_{j,l}$ to form the encoded position $y_j$ [S4]. Concatenation is preferred over reduction (e.g., summing) to preserve dimensionality and allow parallel processing [S4].
3. **Density Prediction:** Pass $y_j$ through the Density MLP to get 16 values [S4]. The first value is treated as log-space density [S4].
4. **Direction Encoding:** Project the view direction $d$ onto the first 16 coefficients of the spherical harmonics basis (up to degree 4) to get $d_{sh}$ [S4].
5. **Color Prediction:** Concatenate the 16 outputs of the Density MLP with $d_{sh}$ [S4]. Pass through the Color MLP to get RGB color $c_j$ [S4]. Apply Sigmoid activation for sRGB data or Exponential for HDR data [S4].
6. **Volume Rendering:** Compute the pixel color $C_{RF}(o, d)$ using alpha compositing [S2]:
   $$T_j = \exp\left(-\sum_{q=1}^{j-1} \sigma_q \delta_q\right)$$
   $$C_{RF}(o, d) = \sum_{j=1}^N T_j (1 - \exp(-\sigma_j \delta_j)) c_j$$
   where $\delta_q$ is the step size between samples [S2].
7. **Loss and Update:** Compute the per-pixel loss $L_c = \sum |C_i - \hat{C}_i|^2$ and $L_f = \sum |C_i - \hat{C}_i|^2$, then update parameters $\theta_c, \theta_f$ using gradient descent [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hash_encode(points, table, T, L, F):
    # points: (N, 3) array of 3D coordinates
    # table: (T, L, F) array of learnable feature vectors
    # T: base table size, L: number of resolutions, F: feature dimension per resolution
    N = points.shape[0]
    all_features = []
    for l in range(L):
        # Scale coordinates for resolution l
        scaled_points = points * (2 ** l)
        # Compute hash indices in [0, T-1] using a standard integer hash [G]
        indices = np.abs((scaled_points[:, 0].astype(np.int32) * 73856093 ^
                          scaled_points[:, 1].astype(np.int32) * 19349663 ^
                          scaled_points[:, 2].astype(np.int32) * 83492791) % T)
        # Gather features for this resolution
        res_features = table[indices, l, :]
        all_features.append(res_features)
    # Concatenate features from all resolutions -> (N, L*F)
    return np.concatenate(all_features, axis=1)

def density_mlp(y, W1_d, b1_d, W2_d, b2_d):
    # y: (N, L*F) encoded positions
    # 1 hidden layer, 64 neurons
    h = np.maximum(0, y @ W1_d + b1_d) # ReLU activation
    return h @ W2_d + b2_d # Output: (N, 16)

def color_mlp(density_out, d_sh, W1_c, b1_c, W2_c, b2_c, W3_c, b3_c):
    # density_out: (N, 16) from density MLP
    # d_sh: (N, 16) spherical harmonics direction encoding
    x = np.concatenate([density_out, d_sh], axis=1) # (N, 32)
    # 2 hidden layers, 64 neurons
    h1 = np.maximum(0, x @ W1_c + b1_c)
    h2 = np.maximum(0, h1 @ W2_c + b2_c)
    rgb = h2 @ W3_c + b3_c
    # Activation: Sigmoid for sRGB, Exponential for HDR [S4]
    return np.exp(rgb)

def spherical_harmonics_encode(direction, degree=4):
    # Standard SH projection up to degree 4 [G]
    return np.zeros((direction.shape[0], 16))

def render_ray(o, d, near, far, N, table, T, L, F, W1_d, b1_d, W2_d, b2_d, W1_c, b1_c, W2_c, b2_c, W3_c, b3_c):
    # Sample N points along ray
    t_vals = np.linspace(near, far, N)
    points = o + d * t_vals[:, np.newaxis]
    deltas = np.diff(np.append(t_vals, far))
    deltas = np.maximum(deltas, 1e-8) # Prevent division by zero

    # Hash encode positions
    y = hash_encode(points, table, T, L, F)

    # Density MLP
    density_out = density_mlp(y, W1_d, b1_d, W2_d, b2_d)
    log_sigma = density_out[:, 0]
    sigma = np.exp(log_sigma)

    # Direction encoding
    d_sh = spherical_harmonics_encode(d[np.newaxis, :], degree=4)

    # Color MLP
    rgb = color_mlp(density_out, d_sh, W1_c, b1_c, W2_c, b2_c, W3_c, b3_c)

    # Volume Rendering: T_j = exp(-sum_{q=1}^{j-1} sigma_q * delta_q)
    sigma_delta = sigma * deltas
    transmittance = np.exp(-np.cumsum(sigma_delta))
    transmittance = np.concatenate([[1.0], transmittance[:-1]])

    # C = sum_{j=1}^N T_j * (1 - exp(-sigma_j * delta_j)) * c_j
    alpha = 1.0 - np.exp(-sigma_delta)
    contribution = transmittance[:, np.newaxis] * alpha[:, np.newaxis] * rgb
    color = np.sum(contribution, axis=0)

    return color, sigma, alpha

def train_step(rays, gt_colors, table, T, L, F, W1_d, b1_d, W2_d, b2_d, W1_c, b1_c, W2_c, b2_c, W3_c, b3_c):
    # rays: (N_rays, 8) origins, directions, near, far
    # gt_colors: (N_rays, 3)
    rendered_colors = []
    for i in range(rays.shape[0]):
        o, d, n, f = rays[i, :3], rays[i, 3:6], rays[i, 6], rays[i, 7]
        c, _, _ = render_ray(o, d, n, f, 128, table, T, L, F,
                             W1_d, b1_d, W2_d, b2_d, W1_c, b1_c, W2_c, b2_c, W3_c, b3_c)
        rendered_colors.append(c)
    rendered_colors = np.array(rendered_colors)

    # Loss: L = sum |C_i - C_hat_i|^2 [S1, unofficial]
    loss = np.mean((rendered_colors - gt_colors) ** 2)

    # Backpropagate to update parameters theta_c, theta_f [S1, unofficial]
    return loss
```

**Parameters:**
- $T$: Base table size. Not given in the sources.
- $L$: Number of resolutions. Not given in the sources.
- $F$: Feature dimension per resolution. Typically 2 [S4].
- $N$: Number of sample points per ray. Not given in the sources.
- MLP Width: 64 neurons [S4].
- MLP Depth: Density MLP has 1 hidden layer; Color MLP has 2 hidden layers [S4].

**Edge Cases and Pitfalls:**
- **Hash Collisions:** Different coordinates may map to the same hash index, causing "grainy" microstructure artifacts. The MLP helps compensate but cannot fully eliminate this [S4].
- **Out-of-Bounds Points:** Points sampled outside the valid voxel set must be handled to avoid NaNs. Density is clamped to 0 for invalid points [S1, unofficial].
- **Dimensionality Reduction:** Reducing features (e.g., summing) across resolutions is discouraged as it may result in insufficient dimensionality to encode useful information [S4].

## Subtopics

### [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md)
HybridNeRF combines coarse-level learnable positional features with fine-level multi-resolution hash feature grids. It sets itself apart by introducing a learnable modulation of positional encoding at coarse levels, driven by fine-level hash features and cone-tracing geometry, which eliminates aliasing artifacts and improves convergence compared to fixed positional encodings.

### [MVS Network Query](7517-mvs-network-query.md)
MVS Network Query prepares inputs for a neural network by embedding points and view directions, then applies the network in batches. It differs from standard NeRF queries by explicitly handling multi-view geometric consistency through the generation of angle and point features derived from camera poses and depth candidates.

### [SqueezeNeRF](8704-squeezenerf.md)
SqueezeNeRF reduces memory complexity from $O(n^3)$ to $O(n^2)$ by factorizing the position-dependent MLP into three separate 2D networks operating on coordinate pairs $(x,y)$, $(y,z)$, and $(z,x)$. It replaces the dense 3D position cache with 2D caches, enabling real-time inference with lower memory overhead.

### [VoxNeRF](8865-voxnerf.md)
VoxNeRF integrates explicit scene geometry priors (mesh, point cloud, or depth map) with implicit radiance field representation. It uses a Sparse Voxel Octree (SVO) to model geometric uncertainty, guiding a hybrid sampling strategy that concentrates samples near the estimated surface while maintaining coverage of free space.

### [Deformation Field Integration for Telepresence](10866-deformation-field-integration-for-telepresence.md)
This method extends FastNeRF to support dynamic, expression-driven head avatars by integrating a learnable deformation field network ($F_{deform}$) and a non-trainable skeletal deformation field ($F_{bone}$). It warps sample positions based on an expression vector before querying the radiance field, handling temporal expression parameters explicitly.

### [HDR-HexPlane](13548-hdr-hexplane.md)
HDR-HexPlane is a framework for dynamic scenes that learns 3D scene representations from dynamic 2D images captured with various exposures. It explicitly separates the modeling of dynamic scene geometry/radiance from the learning of scene illumination (exposure) and incorporates temporal information (timestamp $t$) into the HexPlane representation.

### [Multi-scale PointNeRF++ Feature Aggregation](13651-multi-scale-pointnerf-feature-aggregation.md)
Multi-scale PointNeRF++ obtains radiance and density for a query point by operating on a sparse, hierarchical point cloud representation at multiple granularity levels. It solves the problem of rendering in empty regions by averaging feature embeddings over valid scale levels where neighbors exist, replacing hash grids with a point cloud hierarchy.

### [FourieRF](15185-fourierf.md)
FourieRF prevents high-frequency artifacts and catastrophic overfitting in few-shot NeRF estimation by parameterizing grid-based features with a Fourier Transform prior. It uses an explicit curriculum training procedure to progressively increase the maximum learnable Fourier frequency, applying frequency control to the feature grids of grid-based NeRFs.

### [Appearance Matching](15579-appearance-matching.md)
Appearance matching is a post-training optimization procedure used in multi-block neural radiance field frameworks to ensure visual consistency across block boundaries. It solves appearance discontinuities by freezing network weights and optimizing only latent codes or specific appearance parameters, rather than integrating appearance handling into the primary forward pass.

### [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md)
This family of methods addresses high-frequency aliasing artifacts (floaters, noise) and overfitting in multi-resolution hash-encoded NeRFs. It sets itself apart by explicitly modifying the training objective or network inputs to suppress high-frequency discontinuities, either through dual-model depth consistency, scale-space variance injection, or statistical down-weighting of hash queries.

### [NeRF-W](15666-nerf-w.md)
NeRF-W extends NeRF to handle unconstrained internet photo collections by modeling temporal modifications, specifically variable illuminations and transient objects. It introduces per-image appearance embeddings to handle photometric variations and a secondary transient MLP head to model dynamic content.

### [UniSDF-based Latent NeRF](17022-unisdf-based-latent-nerf.md)
UniSDF-based Latent NeRF utilizes a Signed Distance Function (SDF) based volume rendering approach to decouple geometry from appearance. It solves the problem of generating relightable 3D assets by extracting a mesh from the SDF for radiance cue computation via a standard rendering engine, while optimizing a latent NeRF for appearance.

### [RawNeRF](17244-rawnerf.md)
RawNeRF is a method for High Dynamic Range (HDR) view synthesis and denoising that adapts Mip-NeRF to train directly on raw linear images. It preserves the scene's full dynamic range, enabling correct color recovery in dark regions and unclipped highlights that are lost in standard camera pipelines.

### [Neural Duplex Radiance Field](17643-neural-duplex-radiance-field.md)
The Neural Duplex Radiance Field replaces dense volumetric ray marching with a two-surface proxy representation. It solves the computational bottleneck of evaluating deep MLPs for every sample point by learning to map the two endpoints of a ray segment (defined by intersections with inner and outer meshes) and the view direction to the final pixel color.

### [NeuRay Occlusion-Aware Parameterization](18695-neuray-occlusion-aware-parameterization.md)
NeuRay parameterizes visibility and hitting probability directly using an occlusion probability function $t(z)$, rather than deriving them from volume density. This allows for efficient computation of visibility without requiring multiple network forward passes for each sample point.

### [SHINE-Mapping](20278-shine-mapping.md)
SHINE-Mapping is a large-scale incremental 3D mapping system that represents the environment as a continuous Signed Distance Field (SDF) using sparse hierarchical implicit neural representations. It uses a sparse hash-table-based octree with feature update regularization to prevent catastrophic forgetting while maintaining limited memory usage.

### [NeRF-LiDAR](20283-nerf-lidar.md)
NeRF-LiDAR generates realistic LiDAR point clouds and semantic labels by leveraging real-world images and sparse LiDAR data to learn an implicit neural radiance field representation of driving scenes. It avoids domain gaps by implicitly reconstructing the scene rather than relying on dense LiDAR scans or manually constructed 3D virtual worlds.

### [DINER (Disorder-Invariant Implicit Neural Representation)](21718-diner-disorder-invariant-implicit-neural-representation.md)
DINER is an Implicit Neural Representation (INR) technique that augments a traditional INR backbone with a learnable full-resolution hash-table to map input coordinates. This mapping rearranges the coordinate order to modulate the signal's frequency spectrum, increasing low-frequency components to alleviate spectral bias and improve expressive power.

### [Generative Radiance Fields (GRAF)](21722-generative-radiance-fields-graf.md)
Generative Radiance Fields (GRAF) is a method for 3D-aware image synthesis and shape estimation from unposed images. It uses an adversarial training scheme where a generator conditioned on pose, shape, and appearance codes learns to synthesize images that fool a patch-based discriminator, handling datasets where relative camera positions are unknown.

### [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md)
Instant NGP-based Surface Rendering repurposes the Instant NGP ray-marching infrastructure for explicit surface reconstruction by treating the radiance field as an occupancy field. It terminates rays at the first surface intersection, resulting in a 2.4× average speedup in frames per second (FPS) compared to the baseline on MipNeRF360 scenes.

### [NeuralLift-360](24449-neurallift-360.md)
NeuralLift-360 lifts a single in-the-wild 2D photo to a 3D object with 360° views by combining a depth-aware neural radiance representation (NeRF) with denoising diffusion models. It solves single-image 3D reconstruction ambiguity by using a generative prior to hallucinate unseen views while a ranking loss on rough depth estimates mitigates geometric errors.

### [NeRFBlendShape](24578-nerfblendshape.md)
NeRFBlendShape is a 3D human face NeRF model that accelerates rendering by using a multilevel hash table to associate expression coefficients with sampled ray points. It addresses the long rendering duration typical of previous NeRF-based face parametric models by avoiding frequent MLP querying for static features.

## Operating characteristics
- **Time Complexity:** The hash encoding lookup is $O(1)$ per resolution per point, making the query significantly faster than the trigonometric computations of positional encoding [G]. The MLP is small (64 neurons), adding minimal overhead [S4]. Training time is reported as 5 seconds to accumulate 128 samples at 1080p on a single RTX 3090 GPU for a modular synthesizer scene [S4].
- **Memory Complexity:** The memory usage is dominated by the hash table size $T \times L \times F$ [G]. This is generally much smaller than the dense feature grids used in some other methods, but larger than the original NeRF's MLP parameters alone [G].
- **Measured Performance:** Rendering performance is reported at 10 frames per second on an RTX 3090 GPU for a large natural 360 scene [S4].
- **Strengths:** Extremely fast training and rendering times compared to original NeRF. Enables real-time interactive applications [S4].
- **Limitations:** Hash collisions can cause "grainy" artifacts, especially in learned signed distance functions. The quality is significantly compromised if the MLP is replaced by a single linear matrix multiplication, as the MLP is necessary to resolve hash collisions and capture specular effects [S4].
- **When to use:** When real-time or near-real-time training and rendering are required, and hardware resources are limited [G].
- **When not to use:** When maximum possible visual fidelity is required and training time is not a constraint, or when hash collision artifacts are unacceptable without further regularization [G].

## Background
The method was introduced by Müller et al. in the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" [S4]. It builds on the original NeRF framework but replaces the positional encoding with a learnable hash grid [S4]. This approach was developed to address the computational bottleneck of querying dense MLPs for every sample point, enabling fast and efficient generation of 3D models [S4]. It has since become a standard component in many modern neural rendering pipelines, including Instant-NGP [S4].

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
[S15] Semantic Communications for 3D Human Face Transmission with Neural Radiance Fields, https://doi.org/10.1109/ISWCS61526.2024.10639144, fetched 2026-10-27
