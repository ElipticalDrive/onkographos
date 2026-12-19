# HybridNeRF Model Architecture

Also called: Hyb-NeRF

## Overview
HybridNeRF is a neural scene representation that maps 3D coordinates to a hybrid encoding combining coarse-level learnable positional features and fine-level multi-resolution hash feature grids, optimized end-to-end for high-quality and fast novel view synthesis [S1]. It sets itself apart from its parent [NeRF Network Query with Hashed Embeddings](3107-nerf-network-query-with-hashed-embeddings.md) by introducing a learnable modulation of positional encoding at coarse levels, driven by fine-level hash features and cone-tracing geometry, which eliminates aliasing artifacts and improves convergence compared to fixed positional encodings or direct concatenation strategies [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D position $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in \mathbb{R}^3$, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$) for ray casting [S1].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and view-dependent color $\mathbf{c} \in \mathbb{R}^3$ [S1].

**Data Structures:**
1.  **Hash Feature Grids ($\gamma_{fine}$):**
    *   Layout: $L_f$ levels. Level $l$ has resolution $N_l$.
    *   Resolution formula: $N_l = \lfloor N_{min} b^l \rfloor$, where $b = \exp\left(\frac{\ln N_{max} - \ln N_{min}}{L_f - 1}\right)$ [S1].
    *   Parameters: Hash table length $T = 2^{19}$, feature dimension $F = 2$ per level [S1].
    *   Storage: Trainable vectors indexed by hashed coordinates.
2.  **Learnable Weights ($\alpha$):**
    *   Layout: Vector of size $2L_c$ (matching the output dimension of fixed positional encoding).
    *   Source: Output of MLP $F_{w_p}$.
3.  **MLPs:**
    *   Density MLP $F_{w_\theta}$: Single hidden layer, 64 channels [S1].
    *   Color MLP $F_{w_\phi}$: Two hidden layers, 64 channels each [S1].
    *   Weight MLP $F_{w_p}$: Single layer generating $\alpha$ from $\gamma_{fine}$ and $\gamma_p$ [S1].

**Numbered Steps:**

1.  **Compute Fixed Positional Encoding (IPE):**
    Map $\mathbf{x}$ to $2L_c$ dimensions using sinusoidal activations:
    $$ \gamma_p(\mathbf{x}) = [\sin(\mathbf{x}), \cos(\mathbf{x}), \dots, \sin(2^{L_c-1}\mathbf{x}), \cos(2^{L_c-1}\mathbf{x})] $$
    Constraint: $N_{min} \leq 2^{L_c}$ [S1].

2.  **Compute Cone-Tracing Features:**
    a. Calculate covariance matrix $\mathbf{\Sigma}$ for the cone traced from the pixel:
    $$ \mathbf{\Sigma} = \sigma_t^2 (\mathbf{d}\mathbf{d}^T) + \sigma_r^2 \left(\mathbf{I} - \frac{\mathbf{d}\mathbf{d}^T}{\|\mathbf{d}\|_2^2}\right) $$
    where $\sigma_t^2$ and $\sigma_r^2$ are variances along and perpendicular to the ray [S1].
    b. Extract upper triangular elements: $f(\mathbf{x}) = \text{triu}(\mathbf{\Sigma})$ [S1].
    c. Apply fixed positional encoding to $f(\mathbf{x})$ to get $\gamma_p(f(\mathbf{x}))$ [S1].

3.  **Compute Fine-Level Hash Encoding:**
    For each level $l \in \{0, \dots, L_f-1\}$:
    a. Hash coordinate $\mathbf{x}$ to index in grid of resolution $N_l$ [S1].
    b. Fetch $K=4$ features via trilinear interpolation [S2].
    c. Concatenate features across all $L_f$ levels to form $\gamma_{fine}(\mathbf{x}; \vartheta)$ [S1].

4.  **Compute Learnable Coarse-Level Encoding:**
    a. Compute modulation weights $\alpha$ using MLP $F_{w_p}$:
    $$ \alpha = F_{w_p}([\gamma_{fine}(\mathbf{x}; \vartheta), \gamma_p(f(\mathbf{x}))]) $$
    The MLP uses tanh activation [S1].
    b. Compute coarse encoding via element-wise multiplication:
    $$ \gamma_{coarse}(\mathbf{x}, \alpha) = \gamma_p(\mathbf{x}) \otimes \alpha $$
    [S1].

5.  **Form Hybrid Position Encoding:**
    Concatenate coarse and fine encodings:
    $$ \gamma_{hyb}(\mathbf{x}; \alpha, \vartheta) = [\gamma_{coarse}(\mathbf{x}, \alpha), \gamma_{fine}(\mathbf{x}; \vartheta)] $$
    [S1].

6.  **Encode Viewing Direction:**
    Transform $\mathbf{d}$ into spherical harmonic features $\xi(\mathbf{d})$ [S1]. [S2] specifies encoding direction through spherical harmonics up to the 4th degree as an auxiliary input to the color MLP.

7.  **Predict Density and Color:**
    a. Pass $\gamma_{hyb}$ through Density MLP $F_{w_\theta}$ to get density $\sigma$ and intermediate feature vector $\mathbf{e}$:
    $$ (\sigma, \mathbf{e}) = F_{w_\theta}(\gamma_{hyb}) $$
    [S1].
    b. Pass $\mathbf{e}$ and $\xi(\mathbf{d})$ through Color MLP $F_{w_\phi}$ to get color $\mathbf{c}$:
    $$ \mathbf{c} = F_{w_\phi}(\mathbf{e}, \xi(\mathbf{d})) $$
    [S1].

8.  **Volume Rendering:**
    Cast ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1]. Sample $N$ points. Compute pixel color $\hat{C}(\mathbf{r})$:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    where $\delta_i$ is the distance between adjacent samples [S1].

9.  **Optimization:**
    Minimize L2 loss: $\mathcal{L} = \|\mathbf{C}(\mathbf{r}) - \hat{C}(\mathbf{r})\|_2^2$ [S1].
    Optimizer: Adam ($\beta_1=0.9, \beta_2=0.99$), LR $5 \times 10^{-3}$, Batch size 256K samples [S1].

**Parameters:**
*   $L_c$: Number of frequency bands for coarse-level PE. Typical: 8 [S1].
*   $N_{min}$: Coarsest hash resolution. Typical: 180 [S1].
*   $L_f$: Number of hash levels. Typical: 8 or 16 [S1].
*   $T$: Hash table length. Typical: $2^{19}$ [S1].
*   $F$: Feature dimension per hash level. Typical: 2 [S1].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Without cone-tracing features, aliasing artifacts occur. The inclusion of $\gamma_p(f(\mathbf{x}))$ in the weight prediction eliminates these [S1].
*   **Convergence:** Fixed positional encoding at coarse levels guarantees convergence, whereas purely trainable grids may suffer from representation bottlenecks in shallow MLPs [S1].
*   **Resolution Scaling:** The resolution $N_l$ grows exponentially with level $l$ [S1]. Ensure $N_{max}$ is defined to bound the finest level.

## Subtopics

### Geometry Composition by Segmented Sampling
A variant where sampling points are transformed from scene to object coordinates using insertion position (translation/rotation) [S3]. Density is composited as a normalized sum of densities from scene and object points at the same position [S3]. Reflectance is a weighted sum based on voxel particle densities [S3]. Final rendering uses composited density and reflectance [S3].

### Neural Proxy Rendering with Mixed Samplers
A pipeline mixing a neural proxy sampler $S_p$ for animated objects and a neural scene sampler $S_c$ for static elements [S4, unofficial]. Rays are split into proxy set $X_p$ (within convex hull of proxy mesh $M$) and scene set $X_c$ [S4, unofficial]. For proxy rays, triangle intersection $f_\delta$ yields Barycentric coordinates to sample a neural texture for local appearance [S4, unofficial]. Scene rays use global NeRF sampling. Loss is photometric [S4, unofficial].

### StructNeRF
Technique for indoor settings using structural indicators [S5]. Integrates structural indicators into self-guided depth estimation via patch-based multi-view coherent photometric loss for textured areas and planar coherence loss for untextured areas [S5]. Uses progressive training to reduce noise from limited SfM depth point clouds [S5].

### SHERF
Generalizable human NeRF for single-image animatable 3D humans [S5]. Uses conditional implicit maximum likelihood estimation (cIMLE) to handle single-eye depth uncertainty [S5]. Applies spatial sculpting loss to merge theoretical depth maps across perspectives into unified geometry [S5].

### IR-NeRF
Pose-free NeRF training method. Constructs a scene codebook to implicitly capture scene-specific camera pose distribution as a priori [S5]. Improves robustness of pose estimation on real images, outperforming GNeRF in PSNR, SSIM, and LPIPS [S5].

### BOF-NeRF
Incorporates bidirectional optical flow (RAFT) to supervise network learning under fewer views [S6]. Determines effective optical flow area using camera intrinsics and target view color [S6]. Constructs optical flow loss combined with photometric error [S6]. Uses view-enhanced fusion for novel view details [S6].

### Low-Resolution Feature Upsampling
Approximates high-resolution features by upsampling low-resolution feature maps [S7, unofficial]. Formula: $\phi_{n,n_w}(A(R_H)) \approx \text{Upsample}(\phi_{n,n_w}(A(R_L)))$. Pitfall: Introduces multi-view inconsistency as pixel-space operations compromise 3D consistency [S7, unofficial].

### Hybrid Neural Rendering Model
Combines image-based and neural 3D representations [S8]. Extracts multiscale image features from nearby views via CNN [S8]. Projects query point to nearby views to retrieve image-based features $g_i$ [S8]. Interpolates neural 3D features $r_i$ from k-nearest neighbors [S8]. Aggregates $r_i$ and $g_i$ using 3D-guided fusion module [S8]. Applies random feature drop during training [S8].

### URF
Exploits additional LIDAR data to supervise depth prediction in large-scale scenarios [S9, unofficial].

### Stereo Radiance Fields
Extracts features from context views and leverages learned correspondence matching between pairwise features across context images to aggregate features [S9, unofficial].

### DeRF
Decomposes scene into 'soft Voronoi diagrams' to take advantage of accelerator memory architectures [S10, unofficial].

### Ha-NeRF
Extends NeRF in the Wild to hallucinate novel appearances [S9, unofficial].

### PS-NeRF
Fusion-based approach combining NeRF with photometric stereo methods to improve mesh resolution [S11].

### NeRF Re-animation
Establishes canonical space using NeRF. Constructs neural deformation field constrained by SMPL [S12]. Feeds deformation output into position encoder, then into density model for NeRF inputs [S12].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than standard NeRF [S1]. On Blender dataset, fully-trained model (16.8M params) takes 9 minutes (40k iterations) [S1]. Early-stop (8.4M params) takes 4 minutes [S1].
*   **Memory Complexity:** Fewer trainable parameters than Instant NGP due to larger $N_{min}$ (180 vs 16) and smaller $L_f$ (8/16 vs 16/32). 8.4M to 16.8M parameters [S1].
*   **Performance:** On Blender, Hyb-NeRF (fully-trained) achieves PSNR 33.94 dB and SSIM 0.964 [S1]. Outperforms JNGP (Instant NGP reimplementation) and fixed PE variants [S1].
*   **Strengths:** Fast training, high quality, fewer parameters than comparable hash-based methods, elimination of aliasing via cone-tracing [S1].
*   **Limitations:** Requires careful tuning of $N_{min}$ and $L_f$. Relies on Adam optimizer with specific learning rate schedule [S1].

## Background
HybridNeRF was proposed to address the limitations of fixed positional encoding (limited representation power) and pure hash encoding (aliasing, high parameter count) by combining learnable positional features at coarse levels with multi-resolution hash grids at fine levels [S1]. It builds on the architecture of Instant NGP but modifies the encoding strategy to reduce parameters and improve quality [S1].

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
[S10] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S11] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S12] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
