# HybridNeRF Model Architecture

Also called: Hyb-NeRF

## Overview
HybridNeRF is a neural rendering model for photo-realistic novel view synthesis that uses a multi-resolution hybrid encoding for position $x$, combining coarse-level learnable positional encoding and fine-level multi-resolution hash encoding [S1]. It solves the problem of balancing high-frequency detail capture with training efficiency and parameter count in neural radiance fields [S1]. It sets itself apart from its siblings, such as [Instant NGP-based Surface Rendering](22798-instant-ngp-based-surface-rendering.md) and [NeRF Network Query with Hashed Embeddings](3107-nerf-network-query-with-hashed-embeddings.md), by replacing fixed positional encoding at coarse levels with learnable weights modulated by cone-tracing features, and by using a larger coarsest resolution $N_{min}$ with fewer fine levels to reduce trainable parameters while maintaining or improving rendering quality [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D position $x \in \mathbb{R}^3$, viewing direction $d \in \mathbb{R}^3$, camera parameters (origin $o$, direction $d$) for ray casting [S1].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and color $c \in \mathbb{R}^3$ for the position $x$ and direction $d$ [S1].

**Data Structures:**
1.  **Hash Grids ($\gamma_{fine}$):** Multi-resolution feature grids storing trainable parameters $\vartheta$ [S1].
    *   **Levels:** $L_f$ levels [S1].
    *   **Resolution at level $l$ ($N_l$):** $N_l = \lfloor N_{min} b^l \rfloor$, where $b = \exp\left(\frac{\ln N_{max} - \ln N_{min}}{L_f - 1}\right)$ [S1].
    *   **Hash Table:** Length $T = 2^{19}$ [S1].
    *   **Feature Dimension:** $F = 2$ per level [S1].
    *   **Coarsest Resolution ($N_{min}$):** 180 [S1].
    *   **Finest Resolution ($N_{max}$):** Not specified in the sources [S1].
2.  **Learnable Weights ($\alpha$):** Vector of weights for coarse-level positional encoding, output of MLP $F_{w_p}$ [S1].
3.  **MLPs:**
    *   $F_{w_p}$: Single-layer MLP mapping hash features and cone features to $\alpha$ [S1].
    *   $F_{w_\theta}$: Density MLP, single-hidden-layer, 64 channels [S1].
    *   $F_{w_\phi}$: Color MLP, two-hidden-layer, 64 channels per layer [S1].

**Numbered Steps:**

1.  **Compute Cone Tracing Features:**
    *   Calculate the covariance matrix $\Sigma$ of the conical frustum at $x$ along ray direction $d$:
        $$ \Sigma = \sigma_t^2 (d d^T) + \sigma_r^2 \left(I - \frac{d d^T}{\|d\|_2^2}\right) $$
        where $\sigma_t^2$ and $\sigma_r^2$ are variances along and perpendicular to the ray, respectively [S1].
    *   Extract upper triangular elements of $\Sigma$: $f(x) = \text{triu}(\Sigma)$ [S1].
    *   Apply fixed positional encoding $\gamma_p$ to $f(x)$:
        $$ \gamma_p(z) = [\sin(z), \cos(z), \dots, \sin(2^{L_c-1}z), \cos(2^{L_c-1}z)] $$
        where $L_c$ is the number of frequency bands [S1].
    *   Result: Cone tracing-based Fourier features $\gamma_p(f(x))$ [S1].
2.  **Compute Fine-Level Hash Encoding:**
    *   For each level $l \in \{0, \dots, L_f-1\}$, hash position $x$ to index $i_l$ in the hash table of size $T$ [S1].
    *   Fetch $K=4$ feature vectors (dimension $F=2$) from the hash table at index $i_l$ using trilinear interpolation [S2].
    *   Concatenate features from all $L_f$ levels to form $\gamma_{fine}(x; \vartheta)$ [S1].
3.  **Compute Coarse-Level Learnable Positional Encoding:**
    *   Input to $F_{w_p}$: Concatenation of $\gamma_{fine}(x; \vartheta)$ and $\gamma_p(f(x))$ [S1].
    *   Compute learnable weights $\alpha = F_{w_p}([\gamma_{fine}(x; \vartheta), \gamma_p(f(x))])$ [S1].
    *   Compute fixed positional encoding of $x$: $\gamma_p(x)$ [S1].
    *   Compute coarse-level embedding: $\gamma_{coarse}(x; \alpha) = \gamma_p(x) \otimes \alpha$, where $\otimes$ is element-wise multiplication [S1].
    *   Constraint: $N_{min} \leq 2^{L_c}$ [S1].
4.  **Form Hybrid Position Encoding:**
    *   Concatenate coarse and fine encodings:
        $$ \gamma_{hyb}(x; \alpha, \vartheta) = [\gamma_{coarse}(x; \alpha), \gamma_{fine}(x; \vartheta)] $$
    *   Resulting dimension: $2L_c + L_f \times K \times F$ [S1].
5.  **Compute Direction Encoding:**
    *   Transform viewing direction $d$ into spherical harmonic features $\xi(d)$ [S1].
    *   Note: [S2] specifies encoding direction through spherical harmonics up to the 4th degree as an auxiliary input to the color MLP.
6.  **Predict Density and Color:**
    *   Pass $\gamma_{hyb}(x; \alpha, \vartheta)$ through density MLP $F_{w_\theta}$ to get density $\sigma$ and intermediate features $e$:
        $$ (\sigma, e) = F_{w_\theta}(\gamma_{hyb}(x; \alpha, \vartheta)) $$
    *   Pass $e$ and $\xi(d)$ through color MLP $F_{w_\phi}$ to get color $c$:
        $$ c = F_{w_\phi}(e, \xi(d)) $$
    *   [S1]
7.  **Volume Rendering:**
    *   Cast ray $r = o + td$.
    *   Sample $N$ points along the ray.
    *   Compute pixel color $\hat{C}(r)$:
        $$ \hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
        $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
        where $\delta_i$ is the distance between adjacent samples [S1].
8.  **Optimization:**
    *   Minimize loss $\mathcal{L} = \|C(r) - \hat{C}(r)\|_2^2$, where $C(r)$ is ground truth [S1].
    *   Optimizer: Adam ($\beta_1=0.9, \beta_2=0.99$). Learning rate: $5 \times 10^{-3}$. Batch size: 256K samples [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fixed_pos_enc(x, L_c):
    """Fixed positional encoding per coordinate: [sin(x), cos(x), ..., sin(2^{L_c-1}x), cos(2^{L_c-1}x)]."""
    freq_bands = np.arange(L_c)
    scales = np.power(2, freq_bands)
    # x shape: (N, 3)
    scaled_x = np.einsum('ij,k->ikj', x, scales)
    sin_vals = np.sin(scaled_x)
    cos_vals = np.cos(scaled_x)
    return np.concatenate([sin_vals, cos_vals], axis=-1).reshape(x.shape[0], -1)

def get_cone_features(x, d, sigma_t2, sigma_r2, L_c):
    """Cone tracing-based Fourier features."""
    d_norm = d / np.linalg.norm(d)
    outer_dd = np.outer(d_norm, d_norm)
    I = np.eye(3)
    Sigma = sigma_t2 * outer_dd + sigma_r2 * (I - outer_dd)
    f_x = np.triu(Sigma).flatten()
    # Apply fixed PE to each element of f_x
    cone_feats = fixed_pos_enc(f_x.reshape(1, -1), L_c)
    return cone_feats[0]

def hash_encode(x, hash_tables, L_f, N_min, N_max, K=4, F=2):
    """Multi-resolution hash encoding."""
    b = np.exp((np.log(N_max) - np.log(N_min)) / (L_f - 1))
    features = []
    for l in range(L_f):
        N_l = np.floor(N_min * (b ** l))
        # Simple spatial hash for pseudocode
        idx = hash((int(x[0]*1000), int(x[1]*1000), int(x[2]*1000), l)) % hash_tables[l].shape[0]
        feat = hash_tables[l][idx]
        features.append(feat)
    return np.concatenate(features)

def train_hybridnerf(scene_data, L_c=8, L_f=16, N_min=180, T=2**19, F=2, sigma_t2=1.0, sigma_r2=1.0):
    """Training loop for HybridNeRF."""
    hash_tables = [np.random.rand(T, K * F) for _ in range(L_f)]
    # Density MLP: 1 hidden layer, 64 channels
    W1_theta = np.random.randn(2*L_c + L_f*K*F, 64)
    W2_theta = np.random.randn(64, 2) # sigma, e_dim
    # Color MLP: 2 hidden layers, 64 channels
    e_dim = 64
    W1_phi = np.random.randn(e_dim + 2*L_c, 64)
    W2_phi = np.random.randn(64, 64)
    W3_phi = np.random.randn(64, 3) # color
    # Weight MLP for alpha
    W1_wp = np.random.randn(L_f*K*F + 9*L_c, 64)
    W2_wp = np.random.randn(64, 2*L_c)

    lr = 5e-3
    batch_size = 256000

    for iteration in range(40000):
        rays = scene_data.sample_rays(batch_size)
        losses = []
        for ray in rays:
            o, d = ray.origin, ray.direction
            t_samples = np.linspace(0.0, 2.0, 48)
            points = o + d * t_samples[:, None]
            deltas = np.diff(t_samples)

            sigma_list = []
            c_list = []
            for i in range(len(points)):
                x = points[i]
                cone_feats = get_cone_features(x, d, sigma_t2, sigma_r2, L_c)
                hash_feats = hash_encode(x, hash_tables, L_f, N_min, N_max, K, F)
                alpha = np.tanh(np.dot(np.concatenate([hash_feats, cone_feats]), np.vstack([W1_wp, W2_wp])))
                coarse_pe = fixed_pos_enc(x.reshape(1, -1), L_c)
                coarse_enc = coarse_pe * alpha
                hybrid_enc = np.concatenate([coarse_enc, hash_feats])
                # Direction encoding via spherical harmonics [G]
                dir_enc = np.sin(d) 
                out_theta = np.tanh(np.dot(hybrid_enc, W1_theta))
                sigma, e = np.dot(out_theta, W2_theta)
                out_phi1 = np.tanh(np.dot(np.concatenate([e, dir_enc]), W1_phi))
                out_phi2 = np.tanh(np.dot(out_phi1, W2_phi))
                c = np.dot(out_phi2, W3_phi)
                sigma_list.append(sigma)
                c_list.append(c)

            sigma_arr = np.array(sigma_list)
            c_arr = np.array(c_list)
            Ts = np.exp(-np.cumsum(deltas * sigma_arr[:-1]))
            alpha_render = 1.0 - np.exp(-deltas * sigma_arr)
            C_hat = np.sum(Ts[:, None] * alpha_render[:, None] * c_arr, axis=0)
            C_gt = ray.get_ground_truth_color()
            loss = np.sum((C_hat - C_gt)**2)
            losses.append(loss)
        # Backpropagate gradients and update parameters using Adam optimizer with lr=5e-3
```

**Parameters:**
*   $L_c$: Number of frequency bands for coarse-level positional encoding. Typical value: 8 [S1].
*   $N_{min}$: Coarsest resolution for hash grids. Typical value: 180 [S1].
*   $L_f$: Number of fine-level hash encoding levels. Typical values: 8 or 16 [S1].
*   $T$: Hash table length. Typical value: $2^{19}$ [S1].
*   $F$: Dimension of feature vectors at each hash level. Typical value: 2 [S1].
*   $K$: Features fetched per level. Typical value: 4 [S2].
*   Optimizer: Adam with $\beta_1=0.9, \beta_2=0.99$. Learning rate: $5 \times 10^{-3}$. Batch size: 256K samples [S1].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Handled by the multi-resolution feature grid and cone-tracing features, which eliminate aliasing artifacts compared to fixed PE variants [S1, S2].
*   **Precision:** The use of learnable weights $\alpha$ modulating fixed PE helps prevent the performance bottleneck of shallow MLPs with fixed features [S1].
*   **Boundary Conditions:** The hash encoding relies on trilinear interpolation within voxel boundaries defined by $N_l$ [S2].

## Subtopics

### [SeaThru-NeRF](11884-seathru-nerf.md)
Extends HybridNeRF by incorporating scattering physics for subaquatic/foggy scenes.

### [FastSR-NeRF](16574-fastsr-nerf.md)
Combines lightweight NeRF with CNN super-resolution for efficient high-res rendering.

### [NeRFCodec](16590-nerfcodec.md)
Compresses plane-based hybrid NeRFs using neural image codecs.

### [LU-NeRF](17657-lu-nerf.md)
Few-shot local unposed NeRF using local-to-global learning.

### [Knowledge NeRF](17854-knowledge-nerf.md)
Few-shot synthesis using a pretrained NeRF as a knowledge base.

### [Relighting and Shading](17925-relighting-and-shading.md)
Models lighting interactions for physically plausible relighting [G].

### [View Synthesis and Morphing](17926-view-synthesis-and-morphing.md)
Focuses on interpolation and morphing between views [G].

### [Sparsesat-NeRF](17972-sparsesat-nerf.md)
Sparse-view satellite imagery using dense depth supervision.

### [StegaNeRF](18122-steganerf.md)
Steganographic information embedding in NeRFs.

### [MapNeRF](18146-mapnerf.md)
Incorporates map priors for driving scenes.

### [Radiance Field Decoding with Hybrid Features](18187-radiance-field-decoding-with-hybrid-features.md)
Uses triplanes and local residuals for decoding.

### [Depth and Geometry Priors](18223-depth-and-geometry-priors.md)
Incorporates explicit depth information for geometric accuracy [G].

### [NAN (Noise-Aware NeRFs for Burst-Denoising)](20287-nan-noise-aware-nerfs-for-burst-denoising.md)
Burst denoising in 3D space.

### [JacobiNeRF Label Propagation](20307-jacobinerf-label-propagation.md)
Test-time label propagation via mutual information.

### [UNISURF](20328-unisurf.md)
Hybrid volume/surface rendering for sharp geometry.

### [Deformation and Dynamic Modeling](21915-deformation-and-dynamic-modeling.md)
Handles temporal changes in scenes.

### [Hierarchical and Local Scene Decomposition](22843-hierarchical-and-local-scene-decomposition.md)
Decomposes scenes into local representations [G].

### [Activation-based Density Estimation for NeRF Acceleration](23005-activation-based-density-estimation-for-nerf-acceleration.md)
Accelerates inference using intermediate activations.

### [Event-based and Spiking Neural Network Inputs](23025-event-based-and-spiking-neural-network-inputs.md)
Uses event cameras as input [G].

### [Hierarchical Neural Representation for Sparse-View Stylization](24048-hierarchical-neural-representation-for-sparse-view-stylizati.md)
Stylization from sparse views.

### Geometry Composition by Segmented Sampling
A method for rendering scenes with object insertions [S3]. It transforms sampling points from scene coordinates to object coordinates using inserting position (translation and rotation) [S3]. It composites density by taking the normalized sum of densities of corresponding points from scene and object at the same position [S3]. Composite reflectance is a weighted sum of reflectance values, where weights are the densities of the voxel particles [S3]. The final image is rendered using composited density, reflectance, and shading [S3].

### Neural Proxy Rendering with Mixed Samplers
A rendering pipeline that mixes a neural proxy sampler $S_p$ for animated objects and a neural scene sampler $S_c$ for static elements, using a neural texture for local surface appearance [S4, unofficial]. It separates the particle set $X$ into proxy set $X_p$ and scene set $X_c$ [S4, unofficial]. For each ray $r$, it finds the convex set $X_r$ bounded by the closest and farthest intersection points with the proxy mesh $M$ using triangle intersection methods [S4, unofficial]. It computes Barycentric coordinates to sample the neural texture [S4, unofficial]. The model is trained with photometric loss [S4, unofficial]. Offset parameters $\epsilon, \epsilon^-$ adjust the proxy volume [S4, unofficial].

### StructNeRF
A NeRF technique for indoor settings enhancing new view creation from limited inputs using structural indicators [S5]. It integrates structural indicators into self-guided depth estimation by limiting textured area shapes via patch-based multi-view coherent photometric loss [S5]. It applies planar coherence loss to untextured areas to maintain three-dimensional coherent planes [S5]. It implements progressive training to reduce noise from limited depth point cloud in structure-from-motion (SfM) [S5].

### SHERF
A generalizable human NeRF model for recovering animatable 3D humans from a single input image [S5]. It uses conditional implicit maximum likelihood estimation (cIMLE) to address intrinsic uncertainty in single-eye depth estimation [S5]. It presents a spatial sculpting loss technique to merge various theoretical depth maps across perspectives and distill them into a unified geometry aligning with all views [S5].

### IR-NeRF
A NeRF training method without camera poses that improves the robustness of pose estimation on real images by introducing implicit pose regularization [S5]. It constructs a scene codebook that implicitly captures the scene-specific camera pose distribution as a priori [S5]. It consistently outperforms GNeRF in terms of image quality metrics (PSNR, SSIM, and LPIPS) [S5].

### BOF-NeRF
A neural radiance field method that incorporates bidirectional optical flow to supervise and guide the network to learn scene structure and synthesize novel views under fewer input views [S6]. It estimates camera parameters using COLMAP, calculates forward and backward optical flow using RAFT, determines effective optical flow area, and constructs an optical flow loss combined with photometric error loss [S6]. It applies view-enhanced fusion to refine novel view details [S6].

### Low-Resolution Feature Upsampling
A technique to approximate high-resolution feature maps by upsampling low-resolution feature maps, allowing computationally expensive volume rendering to only generate a low-resolution feature map [S7, unofficial]. It introduces multi-view inconsistency because pixel-space operations like upsampling compromise 3D consistency and capture spurious correlations in 2D observations, especially with unstructured single-view images [S7, unofficial].

### Hybrid Neural Rendering Model
A hybrid neural rendering approach that combines image-based representation and neural 3D representation to render high-quality, view-consistent images for large-scale scenes [S8]. It extracts multiscale image features from nearby views using a lightweight CNN [S8]. It projects query points to nearby views to retrieve features, constructs image-based features, and obtains neural 3D features by interpolating descriptors from k-nearest neighboring points [S8]. It aggregates these using a 3D-guided neural feature fusion module [S8]. It applies a random feature drop strategy during training to prevent optimization from being dominated by one modality [S8].

### URF
A method that exploits additional LIDAR data to supervise the depth prediction in large-scale scenarios [S9, unofficial].

### SDF-induced Volume Rendering
A method where surface normal $n(r)$ at the intersection point is computed as the gradient of the implicit function $f$: $n(r) = \nabla f(o + d(r)v)$ [S10].

### Stereo Radiance Fields
A method that extracts features from several context views and leverages learned correspondence matching between pairwise features across context images to aggregate features [S9, unofficial].

### DeRF
A method that decomposes the scene into 'soft Voronoi diagrams' to take advantage of accelerator memory architectures [S11, unofficial].

### Ha-NeRF
A method that extends NeRF in the Wild to hallucinate novel appearances [S9, unofficial].

### PS-NeRF
A fusion-based approach that combines NeRF with photometric stereo methods to improve mesh resolution [S12].

### NeRF Re-animation
A method that establishes a canonical space using NeRF representation, constructs a neural deformation field constrained by SMPL, feeds the deformation field output into a position encoder, and converts the position encoder output into shape features and volume density via a density model to serve as NeRF inputs [S13].

## Operating characteristics
*   **Time and Memory Complexity:** HybridNeRF uses a larger $N_{min}$ (180 vs 16) and smaller $L_f$ (8 or 16 vs 16 or 32) compared to Instant NGP, resulting in fewer trainable parameters (8.4M/16.8M vs 12.6M/24.4M) [S1]. This reduces memory footprint and training time.
*   **Measured Performance:** On the Blender dataset, Hyb-NeRF (early-stop, 8.4M params) achieves PSNR 33.28 dB and SSIM 0.960, trained in 4 minutes with 40k iterations. Hyb-NeRF (fully-trained, 16.8M params) achieves PSNR 33.94 dB and SSIM 0.964, trained in 9 minutes with 40k iterations [S1].
*   **Scaling:** The method scales well with the number of hash levels $L_f$ and the hash table size $T$, but increasing $L_f$ increases parameter count and memory usage [S1].
*   **Strengths:** High-quality rendering with fewer parameters and faster training compared to Instant NGP. The learnable positional encoding with cone tracing eliminates aliasing artifacts [S1].
*   **Limitations:** Requires careful tuning of $N_{min}$ and $L_f$. The use of hash grids may introduce aliasing if not properly handled, though HybridNeRF mitigates this with cone tracing [S1, S2].
*   **When to use:** When high-quality novel view synthesis is required with limited computational resources and training time.
*   **When not to use:** When extreme high-frequency details are required that might necessitate more hash levels or larger $N_{min}$, potentially increasing memory usage beyond available limits.

## Background
HybridNeRF builds on the Instant NGP architecture but introduces learnable positional encoding at coarse levels and cone-tracing features to improve efficiency and quality [S1]. The method was presented in 2024 [S1].

## Sources
[S1] Hyb-NeRF: A Multiresolution Hybrid Encoding for Neural Radiance Fields, https://doi.org/10.1109/wacv57701.2024.00365, fetched 2026-10-26
[S2] HybridNeRF: Efficient Neural Rendering via Adaptive Volumetric Surfaces, https://doi.org/10.1109/cvpr52733.2024.01858, fetched 2026-10-26
[S3] Relighting Scenes With Object Insertions in Neural Radiance Fields, https://doi.org/10.1109/TCSVT.2025.3535599, fetched 2026-10-29
[S4] Neural Proxy: Empowering Neural Volume Rendering for Animation, https://doi.org/10.2312/pg.20211384, fetched 2026-10-26 (unofficial)
[S5] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S6] Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views, https://doi.org/10.1609/aaai.v37i1.25109, fetched 2026-10-29
[S7] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S8] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
[S9] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S10] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S11] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S12] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S13] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
