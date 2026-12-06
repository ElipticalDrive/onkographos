# NeRF Network Query with Hashed Embeddings

Also called: NeRF with Multiresolution Hash Encoding, NeRF with Hash Encoding, Instant-NGP NeRF, HashNeRF query

## Overview
This method accelerates Neural Radiance Field (NeRF) training and rendering by replacing expensive positional encoding with a learnable multiresolution hash encoding, mapping 3D coordinates to feature vectors via a hash table [S4]. It solves the bottleneck of evaluating deep Multi-Layer Perceptrons (MLPs) for every sample point by enabling cache-friendly, parallel lookups of spatial features, allowing for real-time training and rendering on consumer hardware [S4]. It sets itself apart from standard NeRF [Mildenhall et al. 2020] by using a sparse, learnable grid structure instead of fixed Fourier features, and from [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md) by retaining the volumetric radiance field formulation rather than repurposing the infrastructure for explicit surface reconstruction.

## How it works
**Inputs:**
- Camera rays defined by origin $o$ and direction $d$.
- Ground truth RGB images $C_i$ and camera poses.
- Hash table parameters: number of resolutions $L$, base table size $T$, and feature dimension $F$ per resolution [S4].

**Outputs:**
- Rendered RGB pixel color $\hat{C}_i$.
- Gradients for hash table entries and MLP weights.

**Data Structures:**
- **Hash Table:** A flat array of size $T \times F$ (or $T \times L \times F$ if not interleaved, but Instant-NGP uses interleaved or separate tables per resolution). Each entry stores a feature vector of dimension $F$ [S4].
- **MLP:** Two concatenated networks:
  1. **Density MLP:** 1 hidden layer, 64 neurons. Input: concatenated hash features. Output: 16 values (first is log-density) [S4].
  2. **Color MLP:** 2 hidden layers, 64 neurons. Input: Density MLP output + view direction encoding. Output: RGB color [S4].

**Steps:**

1. **Ray Sampling:**
   Generate coarse sampling points $x_i$ along each ray $r(t) = o + td$ using uniform or stratified sampling [S1, unofficial][S9]. For accelerated marching, use an occupancy grid to concentrate samples near surfaces [S4].

2. **Hash Encoding:**
   For each sample point $x$, compute its hash index for each resolution $l \in \{0, \dots, L-1\}$:
   $$ h_l(x) = (x \cdot 2654435761) \mod T $$
   Retrieve the feature vector $v_l$ from the hash table at index $h_l(x)$ [S4]. Concatenate the $L$ feature vectors to form the input embedding $y = [v_0; v_1; \dots; v_{L-1}]$ [S4].

3. **Density Prediction:**
   Pass $y$ through the Density MLP to get 16 values. The first value is treated as log-space density $\log(\sigma)$ [S4].

4. **View Direction Encoding:**
   Project the view direction $d$ onto the first 16 coefficients of the spherical harmonics basis (up to degree 4) [S4].

5. **Color Prediction:**
   Concatenate the 16 Density MLP outputs with the 16 spherical harmonic coefficients. Pass this through the Color MLP to get an RGB triplet [S4]. Apply Sigmoid activation for sRGB data or Exponential for HDR data [S4].

6. **Volume Rendering:**
   Compute transmittance $T_j$ and opacity $\alpha_j$ for each sample $j$:
   $$ \alpha_j = 1 - \exp(-\sigma_j \delta_j) $$
   $$ T_j = \exp\left(-\sum_{q=1}^{j-1} \sigma_q \delta_q\right) $$
   Compute pixel color:
   $$ \hat{C} = \sum_{j=1}^N T_j \alpha_j c_j $$
   where $c_j$ is the predicted color [S2].

7. **Loss and Update:**
   Compute per-pixel loss $L_c = \sum |C_i - \hat{C}_i|^2$ [S1, unofficial]. Backpropagate through the differentiable ray marcher and hash lookups to update hash table entries and MLP weights [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_encode(positions, hash_table, table_size, num_resolutions, feature_dim):
    """
    Encodes 3D positions using multiresolution hash encoding.
    positions: Tensor of shape [N, 3]
    hash_table: Tensor of shape [num_resolutions, table_size, feature_dim]
    table_size: int
    num_resolutions: int
    feature_dim: int
    Returns: Tensor of shape [N, num_resolutions * feature_dim]
    """
    N = positions.shape[0]
    encoded_features = []
    
    for l in range(num_resolutions):
        # Compute hash indices for this resolution
        # Using a simple prime multiplication hash as per Instant-NGP
        # x * 2654435761 mod table_size
        # Note: In practice, this is done efficiently on GPU
        indices = (positions * 2654435761).sum(dim=1) % table_size
        
        # Gather features from the hash table
        # hash_table[l] is [table_size, feature_dim]
        features = hash_table[l][indices] # Shape: [N, feature_dim]
        encoded_features.append(features)
        
    # Concatenate features from all resolutions
    # Shape: [N, num_resolutions * feature_dim]
    return torch.cat(encoded_features, dim=1)

def density_mlp(x, weights, biases):
    """
    Density MLP: 1 hidden layer, 64 neurons.
    x: [N, D_in]
    weights: [2, 64, D_in] (w1, w2)
    biases: [2, 64] (b1, b2)
    Returns: [N, 16]
    """
    # Layer 1
    h = torch.relu(torch.matmul(x, weights[0].T) + biases[0])
    # Layer 2
    out = torch.matmul(h, weights[1].T) + biases[1]
    return out

def color_mlp(x, weights, biases):
    """
    Color MLP: 2 hidden layers, 64 neurons.
    x: [N, D_in]
    weights: [3, 64, D_in] (w1, w2, w3)
    biases: [3, 64] (b1, b2, b3)
    Returns: [N, 3]
    """
    # Layer 1
    h1 = torch.relu(torch.matmul(x, weights[0].T) + biases[0])
    # Layer 2
    h2 = torch.relu(torch.matmul(h1, weights[1].T) + biases[1])
    # Layer 3
    out = torch.matmul(h2, weights[2].T) + biases[2]
    return out

def spherical_harmonic_encode(direction, degree=4):
    """
    Encodes view direction using spherical harmonics up to degree 4.
    Returns 16 coefficients.
    """
    # Implementation of SH basis functions for degree 4
    # This is a standard mathematical transformation
    # For brevity, assuming a function that returns 16 floats per direction
    pass

def volume_render(samples, hash_table, table_size, num_res, feat_dim, 
                  density_weights, density_biases, 
                  color_weights, color_biases, 
                  near, far, num_samples):
    """
    Performs one forward pass of ray marching with hash encoding.
    """
    # 1. Sample points along ray
    t_vals = torch.linspace(near, far, num_samples)
    points = samples.origin + samples.direction.unsqueeze(1) * t_vals.unsqueeze(2)
    
    # 2. Hash Encode
    # Flatten points for encoding
    flat_points = points.reshape(-1, 3)
    encoded = hash_encode(flat_points, hash_table, table_size, num_res, feat_dim)
    encoded = encoded.reshape(num_samples, -1, num_res * feat_dim)
    
    # 3. Density Prediction
    density_out = density_mlp(encoded, density_weights, density_biases)
    log_density = density_out[:, :, 0] # First value is log density
    sigma = torch.exp(log_density)
    
    # 4. View Direction Encoding
    # Assuming direction is constant for the ray
    dir_enc = spherical_harmonic_encode(samples.direction)
    dir_enc = dir_enc.unsqueeze(0).unsqueeze(0).expand(num_samples, -1, -1)
    
    # 5. Color Prediction
    # Concatenate density output (16 values) and direction encoding (16 values)
    # Density MLP output is 16 values, we take all 16 for color MLP input
    density_all = density_out # [N, 16]
    color_input = torch.cat([density_all, dir_enc], dim=2)
    color_out = color_mlp(color_input, color_weights, color_biases)
    
    # 6. Volume Rendering
    deltas = t_vals[:, 1:] - t_vals[:, :-1]
    deltas = torch.cat([deltas, torch.tensor([0.0])], dim=1) # Last delta
    
    alpha = 1.0 - torch.exp(-sigma * deltas)
    transmittance = torch.cumprod(torch.exp(-torch.cat([torch.zeros_like(alpha[:, :1]), sigma[:, :-1] * deltas[:, :-1]]), dim=1), dim=1)
    
    weights = alpha * transmittance
    color = torch.sum(weights.unsqueeze(2) * color_out, dim=1)
    
    return color

def train_step(rays, gt_colors, hash_table, table_size, num_res, feat_dim, 
               density_weights, density_biases, 
               color_weights, color_biases, optimizer):
    optimizer.zero_grad()
    
    rendered_colors = volume_render(rays, hash_table, table_size, num_res, feat_dim,
                                    density_weights, density_biases,
                                    color_weights, color_biases,
                                    near=2.0, far=6.0, num_samples=128)
    
    loss = torch.mean((rendered_colors - gt_colors) ** 2)
    loss.backward()
    optimizer.step()
    
    return loss.item()
```

**Parameters:**
- `num_resolutions` ($L$): Typically 16 [S4].
- `table_size` ($T$): Typically $2^{19}$ or $2^{20}$ [S4].
- `feature_dim` ($F$): Typically 2 [S4].
- `density_mlp_layers`: 1 hidden layer, 64 neurons [S4].
- `color_mlp_layers`: 2 hidden layers, 64 neurons [S4].
- `max_iterations`: 1,000,000 for JaxNeRF/VaxNeRF [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Hash Collisions:** Cause "grainy" microstructure artifacts, especially in SDFs. The MLP cannot fully compensate for this [S4].
- **Out-of-Bounds Points:** Points sampled outside the voxel set $V$ must be handled to avoid NaNs. Clamp density to 0 for these points [S1, unofficial].
- **Concatenation vs. Reduction:** Concatenating features from each resolution is preferred over reduction (e.g., summing) to maintain dimensionality and allow parallel processing [S4].

## Subtopics

### [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md)
HybridNeRF combines coarse-level learnable positional encoding with fine-level multi-resolution hash encoding. It sets itself apart from standard HashNeRF by replacing fixed positional encoding at coarse levels with learnable weights modulated by cone-tracing features, and by using a larger coarsest resolution $N_{min}$ with fewer fine levels to reduce trainable parameters while maintaining quality. Choose it when balancing high-frequency detail capture with training efficiency and parameter count is critical.

### [MVS Network Query](7517-mvs-network-query.md)
MVS Network Query prepares inputs for a neural network by embedding points and view directions, then applies the network in batches. It differs from standard NeRF queries by explicitly handling multi-view geometric consistency through the generation of angle and point features derived from camera poses and depth candidates. Choose it when multi-view geometric consistency is required.

### SqueezeNeRF
SqueezeNeRF factorizes the position-dependent MLP into three separate 2D networks operating on coordinate pairs $(x,y)$, $(y,z)$, and $(z,x)$ to reduce cache size complexity from $O(n^3)$ to $O(n^2)$ [S1, unofficial]. It sets itself apart by replacing the dense 3D position cache with 2D caches, enabling real-time inference with significantly lower memory overhead than FastNeRF or NeRF-SH [S1, unofficial]. Choose it for memory-constrained real-time applications [S1, unofficial].

### VoxNeRF
VoxNeRF integrates explicit scene geometry priors (mesh, point cloud, or depth map) with implicit radiance field representation [S1, unofficial]. It sets itself apart by using a Sparse Voxel Octree (SVO) to model geometric uncertainty, guiding a hybrid sampling strategy that concentrates samples near the estimated surface [S1, unofficial]. Choose it when explicit geometry priors are available to improve sampling efficiency [S1, unofficial].

### [Deformation Field Integration for Telepresence](10866-deformation-field-integration-for-telepresence.md)
This method extends FastNeRF to support dynamic, expression-driven head avatars by integrating a learnable deformation field network ($F_{deform}$) and a non-trainable skeletal deformation field ($F_{bone}$). It sets itself apart by explicitly handling temporal expression parameters and warping sample positions before querying the radiance field. Choose it for animatable 3D head avatars from static multi-view images.

### [HDR-HexPlane](13548-hdr-hexplane.md)
HDR-HexPlane is a framework for dynamic scenes that learns 3D scene representations from dynamic 2D images captured with various exposures. It sets itself apart by explicitly separating the modeling of dynamic scene geometry/radiance from the learning of scene illumination (exposure) and incorporating temporal information (timestamp $t$) into the HexPlane representation. Choose it for dynamic HDR novel view synthesis.

### [Multi-scale PointNeRF++ Feature Aggregation](13651-multi-scale-pointnerf-feature-aggregation.md)
Multi-scale PointNeRF++ obtains radiance and density for a query point by operating on a sparse, hierarchical point cloud representation at multiple granularity levels. It sets itself apart by naturally filling empty regions by averaging feature embeddings over valid scale levels where neighbors exist, unlike PointNeRF. Choose it for rendering in empty regions without region-growing heuristics.

### FourieRF
FourieRF prevents high-frequency artifacts and catastrophic overfitting by parameterizing grid-based features with a Fourier Transform prior [S1, unofficial]. It sets itself apart by using an explicit curriculum training procedure to progressively increase the maximum learnable Fourier frequency, ensuring stable convergence on sparse data [S1, unofficial]. Choose it for few-shot NeRF estimation on sparse data [S1, unofficial].

### [Appearance Matching](15579-appearance-matching.md)
Appearance matching is a post-training optimization procedure used in multi-block neural radiance field frameworks to ensure visual consistency across block boundaries. It sets itself apart by freezing network weights and optimizing only latent codes or specific appearance parameters, whereas siblings integrate appearance handling into the primary forward pass. Choose it to fix appearance discontinuities in block-based NeRFs.

### [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md)
This family of methods addresses high-frequency aliasing artifacts (floaters, noise) and overfitting inherent in multi-resolution hash-encoded NeRFs. It sets itself apart by explicitly modifying the training objective or network inputs to suppress high-frequency discontinuities, either through dual-model depth consistency, scale-space variance injection, or statistical down-weighting of hash queries. Choose it when training on sparse or unstructured data.

### [NeRF-W](15666-nerf-w.md)
NeRF-W extends NeRF to handle unconstrained internet photo collections by modeling temporal modifications, specifically variable illuminations and transient objects. It sets itself apart by introducing per-image appearance embeddings and a secondary transient MLP head to model dynamic content. Choose it for internet photo collections with changing scenes.

### [UniSDF-based Latent NeRF](17022-unisdf-based-latent-nerf.md)
UniSDF-based Latent NeRF utilizes UniSDF, a signed distance function (SDF) based volume rendering approach, to decouple geometry from appearance. It sets itself apart by explicitly leveraging SDF-based mesh extraction to compute physically-based shading normals and radiance cues, rather than relying solely on differentiable volume rendering. Choose it for generating relightable 3D assets.

### RawNeRF
RawNeRF adapts Mip-NeRF to train directly on raw linear images, preserving the scene's full dynamic range [S1, unofficial][S2]. It sets itself apart by optimizing the neural radiance field in the linear raw domain, allowing it to recover correct colors in dark regions and unclipped highlights lost in standard camera pipelines [S2]. Choose it for HDR view synthesis and denoising [S1, unofficial][S2].

### [Neural Duplex Radiance Field](17643-neural-duplex-radiance-field.md)
The Neural Duplex Radiance Field replaces dense volumetric ray marching with a two-surface proxy representation. It sets itself apart by abandoning per-point MLP queries in favor of vertex-attached features interpolated via hardware rasterization, and from siblings like HybridNeRF by relying on explicit mesh proxies. Choose it for real-time view synthesis with explicit geometry.

### [NeuRay Occlusion-Aware Parameterization](18695-neuray-occlusion-aware-parameterization.md)
NeuRay parameterizes visibility and hitting probability directly using an occlusion probability function $t(z)$, rather than deriving them from volume density. It sets itself apart from NeRF by computing visibility directly from $t(z)$ as $v_i = 1 - t(z_i)$, allowing efficient computation without multiple network forward passes. Choose it for efficient visibility computation.

### [SHINE-Mapping](20278-shine-mapping.md)
SHINE-Mapping is a large-scale incremental 3D mapping system that represents the environment as a continuous Signed Distance Field (SDF) using sparse hierarchical implicit neural representations. It sets itself apart by using a sparse hash-table-based octree with feature update regularization to prevent catastrophic forgetting while maintaining limited memory usage. Choose it for memory-efficient, real-time mapping for autonomous robots.

### [NeRF-LiDAR](20283-nerf-lidar.md)
NeRF-LiDAR generates realistic LiDAR point clouds and semantic labels by leveraging real-world images and sparse LiDAR data. It sets itself apart from physics-based simulators and reconstruction-based methods by using multi-view images and sparse LiDAR signals to implicitly reconstruct the scene and avoid domain gaps. Choose it for generating realistic LiDAR data from images.

### [DINER (Disorder-Invariant Implicit Neural Representation)](21718-diner-disorder-invariant-implicit-neural-representation.md)
DINER augments a traditional INR backbone with a learnable full-resolution hash-table to map input coordinates. It sets itself apart by being disorder-invariant: signals with the same histogram of attributes but different spatial arrangements share the same optimized network parameters. Choose it to alleviate spectral bias and improve expressive power in INRs.

### [Generative Radiance Fields (GRAF)](21722-generative-radiance-fields-graf.md)
GRAF is a method for 3D-aware image synthesis and shape estimation from unposed images, enabling volume reconstruction without explicit camera pose information. It sets itself apart by using an adversarial training scheme where a generator conditioned on pose, shape, and appearance codes learns to synthesize images that fool a patch-based discriminator. Choose it for 3D-aware synthesis from unposed images.

### [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md)
Instant NGP-based Surface Rendering repurposes the Instant NGP ray-marching infrastructure for explicit surface reconstruction by treating the radiance field as an occupancy field. It sets itself apart from standard NeRF by returning the color of the first sample where the occupancy value exceeds a threshold, resulting in a 2.4× average speedup in FPS. Choose it for fast explicit surface reconstruction.

## Operating characteristics
- **Time Complexity:** $O(N \cdot L \cdot F)$ per sample, where $N$ is the number of samples, $L$ is the number of resolutions, and $F$ is the feature dimension. The hash lookup is $O(1)$ [S4].
- **Memory Complexity:** $O(L \cdot T \cdot F)$ for the hash table, where $T$ is the table size [S4].
- **Measured Performance:** 5 seconds to accumulate 128 samples at 1080p on a single RTX 3090 GPU for a modular synthesizer scene [S4]. Rendering performance of 10 frames per second on an RTX 3090 GPU for a large natural 360 scene [S4].
- **Scaling:** Performance scales well with GPU memory due to the sparse nature of the hash table. Training speed is two orders of magnitude faster than original NeRF for explicit representations like DVGO, but HashNeRF retains the MLP for quality [S4, S14].
- **Strengths:** Fast training and rendering, high quality, supports HDR, efficient memory usage compared to dense grids.
- **Limitations:** Hash collisions can cause artifacts, requires careful tuning of hash table size and feature dimension.
- **When to use:** When real-time training and rendering are required, and high-quality view synthesis is needed.
- **When not to use:** When memory is extremely constrained and hash table size cannot be reduced, or when explicit geometry is preferred over implicit radiance fields.

## Background
Originated by Müller et al. in 2022 with the paper "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" [S4]. It was developed to address the computational bottleneck of original NeRF [Mildenhall et al. 2020], which relies on expensive positional encoding and deep MLPs. The method uses a learnable hash table to map 3D coordinates to feature vectors, enabling fast and efficient generation of 3D models [S13]. It is widely used in real-time neural rendering applications, including SLAM and dynamic scene reconstruction [S14].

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
