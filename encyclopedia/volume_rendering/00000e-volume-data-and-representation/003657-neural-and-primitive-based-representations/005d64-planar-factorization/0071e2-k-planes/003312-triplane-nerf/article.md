# TriPlane NeRF

Also called: PPNG-2 (Tri-plane decomposition), Tri-Plane representation, Tri-Planes, Tri-plane factorization, Tri-planes and K-planes, Triplane Features

## Overview
TriPlane NeRF is a hybrid explicit-implicit neural field representation that encodes a 3D scene using three orthogonal 2D feature planes ($P_{xy}, P_{xz}, P_{yz}$) and a lightweight decoder MLP [S2, S5]. It solves the scaling limitations of dense 3D voxel grids by projecting 3D query points onto these 2D planes, aggregating the interpolated features, and decoding them into density and color [S1, S5]. Unlike its sibling [4D Hybrid Planar-Grid Representation](18692-4d-hybrid-planar-grid-representation.md) which may use more complex hybrid structures, TriPlane NeRF relies on a simple sum or concatenation of three axis-aligned projections, offering a compact representation that scales as $O(N^2)$ rather than $O(N^3)$ [S1]. It is distinct from pure implicit fields (like vanilla NeRF) by using explicit feature storage, and from pure explicit grids by requiring a neural decoder [S1, S5].

## How it works
**Inputs:**
- A 3D query point $\mathbf{x} = (x, y, z) \in \mathbb{R}^3$ [S1, S5].
- A viewing direction $\mathbf{d} \in \mathbb{R}^3$ (optional, for view-dependent color) [S4, S6].
- Three 2D feature planes $P = \{P_{xy}, P_{xz}, P_{yz}\}$, where each $P_{ax} \in \mathbb{R}^{N \times N \times C}$ with spatial resolution $N \times N$ and channel dimension $C$ [S2, S5].
- A decoder MLP with parameters $\phi$ [S2].
- (Optional) A 3D density grid $D \in \mathbb{R}^{D_y \times D_x \times D_z}$ for explicit density sampling [S4].

**Outputs:**
- Density $\sigma$ and color $\mathbf{c}$ for the query point [S4, S5].

**Data Structures:**
- **Feature Planes:** Three tensors of shape $(N, N, C)$ [S2]. Initialized from a normal distribution with standard deviation 0.1 [S2] or randomly [S6]. Typical resolution $N$ is 128 [S2], 256 [S11], or 512 [S6]. Typical channel count $C$ is 32 [S2], 8 [S6], or varies by implementation [S2, S6].
- **Decoder MLP:** A small multi-layer perceptron [S2]. Commonly consists of a Fourier feature mapping layer followed by fully connected layers (e.g., width 128, depth 3) [S2]. In some variants, separate "Base" and "Color" MLPs are used [S6].

**Steps:**
1. **Projection:** Project the 3D point $\mathbf{x}$ onto the three orthogonal planes [S6]. The 2D coordinates for each plane are derived by dropping the corresponding axis: $P_{xy}$: $(x, y)$, $P_{xz}$: $(x, z)$, $P_{yz}$: $(y, z)$ [S1, S5].
2. **Sampling:** Retrieve feature vectors from each plane at the projected 2D coordinates using bilinear interpolation [S5]. Let $f_{xy}, f_{xz}, f_{yz}$ be the resulting vectors in $\mathbb{R}^C$ [S6].
   $$f_{ax} = \text{bilinear}(P_{ax}, \text{coords}_{ax})$$
3. **Aggregation:** Combine the three feature vectors via summation [S5]. The most common method is summation [S2, S5][S7, unofficial], though concatenation [S6] is also used.
   - Summation: $\mathbf{f}_{agg} = f_{xy} + f_{xz} + f_{yz}$ [S2]
   - Concatenation: $\mathbf{f}_{tri} = \text{concat}(f_{xy}, f_{xz}, f_{yz})$ [S6]
4. **Density Sampling (Optional):** If an explicit density grid $D$ is used, sample the density feature $s(\mathbf{x})$ using trilinear interpolation:
   $$s(\mathbf{x}) = \text{trilinear}(D, \mathbf{x})$$ [S4]
5. **Decoding:** Pass the aggregated features (and optionally the density feature and viewing direction) through the decoder MLP to predict density $\sigma$ and color $\mathbf{c}$ [S4, S6].
   - With sum aggregation and no explicit density grid:
     $$NF(\mathbf{x}) = \text{MLP}_\phi(f_{xy}(\mathbf{x}) + f_{yz}(\mathbf{x}) + f_{xz}(\mathbf{x}))$$
     where $NF(\mathbf{x})$ outputs a binary occupancy value for $M=1$ or features for $\mathbf{c}$ [S2].
   - With concatenation and explicit density:
     $$\mathbf{f}_{base} = \Phi_{base}(\mathbf{f}_{tri}, s(\mathbf{x}))$$
     $$\mathbf{c} = \Phi_{color}(\mathbf{f}_{base}, \text{SH}(\mathbf{d}))$$
     where $\text{SH}(\mathbf{d})$ is the spherical harmonic encoding of the viewing direction [S6].
6. **Rendering:** Use the predicted $\sigma$ and $\mathbf{c}$ in standard volume rendering (alpha compositing) along camera rays [S4, S5].
   $$T_k = \exp\left(-\sum_{j<k} \sigma_j \Delta_j\right), \quad \mathbf{C} = \sum_{k=1}^{K} T_k \alpha_k \mathbf{c}_k$$
   where $\alpha_k = 1 - \exp(-\sigma_k \Delta_k)$ and $\Delta_k = t_{k+1} - t_k$ [S4].

**Parameters:**
- **Resolution ($N$):** 128 [S2], 256 [S11], 512 [S6]. Higher resolution improves quality but increases memory [S2].
- **Channels ($C$):** 8 [S6], 32 [S2].
- **MLP Depth/Width:** 3 layers of 128 units [S2]; or Base MLP (depth 2, width 128) and Color MLP (depth 4, width 128) [S6].
- **Initialization:** Normal distribution $\mathcal{N}(0, 0.1)$ [S2] or random [S6].

**Edge Cases and Pitfalls:**
- **Empty Space:** Empty regions in 3D space result in empty patches in the 2D planes, leading to inefficient space usage compared to adaptive structures like octrees [S1].
- **Boundary Handling:** Points outside the triplane boundaries must be handled [S11]. Positional embeddings can help the network output constant features for out-of-bounds regions [S11].
- **Occlusion/Far-view:** Using only local features (from source views) can fail for occlusions and far-away views, while using only global features can cause hallucinations [S9]. Combining both mitigates this [S9].

## Subtopics

### MultiPlaneGAN
MultiPlaneGAN is a GAN-based 3D generation framework that synthesizes 3D objects by replacing the tri-plane representation of EG3D with a MultiPlane 3D representation consisting of 32 planes posed on a sphere [S1]. It differs from its parent [TriPlane NeRF](6932-triplane-nerf.md) and the baseline EG3D by using a spherical distribution of feature planes rather than axis-aligned orthogonal planes, while retaining the EG3D decoder, super-resolution module, and discriminator architecture [S1].

### [Platonic Solid Projection](8518-platonic-solid-projection.md)
Platonic Solid Projection is a 3D space factorization method that projects 3D areas onto the faces of a Platonic solid, allowing anisotropic 3D areas to be represented on 2D planes with distinguishable characterization. It reduces memory consumption from $O(n^3)$ to $O(n^2)$ by replacing 3D volumes with 2D feature grids. Unlike the orthogonal tri-plane representation (derived from a regular hexahedron/cube), this method uses various Platonic solids to provide a flexible trade-off between rendering quality and efficiency by selecting solids with different numbers of faces.

### [Spatial Planes](9808-spatial-planes.md)
Spatial Planes is a 3D representation variant evaluated as an ablation of HexPlane. It utilizes three axis-aligned feature planes ($P_{XY}$, $P_{XZ}$, $P_{YZ}$) to encode scene information. By breaking the symmetry of HexPlane's full set of coordinate planes, it serves as a baseline to measure the contribution of spatial-temporal projections. It cannot represent dynamic scenes on its own due to the absence of temporal dimensions.

### [Tri-Mip Encoding](11551-tri-mip-encoding.md)
Tri-Mip Encoding is a method to model the pre-filtered 3D feature space by factorizing it into three orthogonal 2D mipmaps, enabling efficient area sampling for anti-aliased rendering. It decomposes 3D space into three axis-aligned planes (XY, XZ, YZ) and represents each with a mipmap structure, allowing queries to adaptively select resolution based on the sampling area size. Unlike [TriPlane NeRF](6932-triplane-nerf.md), which uses static feature planes, Tri-Mip Encoding uses mipmaps to explicitly model pre-filtered features, ensuring coherence across different viewing distances and resolutions.

### [Tri-plane Spatial Encoding with Sigma/Color MLPs](15264-tri-plane-spatial-encoding-with-sigma-color-mlps.md)
This method is the spatial representation component of the KFD-NeRF pipeline, designed to encode canonical 3D points for dynamic neural radiance fields. It solves the problem of balancing high-fidelity 3D reconstruction with computational efficiency and model size, which are critical for dynamic scenes. It sets itself apart from pure MLPs by avoiding convergence difficulties and from multi-scale voxel grids by achieving significantly smaller memory footprints while maintaining comparable or superior rendering quality. It builds on the TriPlane NeRF representation by adding a specific multi-scale feature aggregation strategy and a two-MLP decoding architecture (Sigma and Color). It differs from sibling methods such as [MultiPlaneGAN](7441-multiplanegan.md), [Platonic Solid Projection](8518-platonic-solid-projection.md), [Spatial Planes](9808-spatial-planes.md), [Tri-Mip Encoding](11551-tri-mip-encoding.md), [Tri-Plane NeuS](17499-tri-plane-neus.md), and [TK-Planes](20850-tk-planes.md) by explicitly multiplying features across three axis-aligned planes per scale and concatenating them across four resolutions before decoding.

### [Tri-Plane NeuS](17499-tri-plane-neus.md)
Tri-Plane NeuS is a neural surface reconstruction method that models the Signed Distance Function (SDF) using tri-plane features and a multi-layer perceptron (MLP). It serves as the baseline for the PET-NeuS framework.

### [TK-Planes](20850-tk-planes.md)
TK-Planes is a neural rendering architecture for dynamic scenes that extends K-Planes by storing tiered abstract feature vectors in explicit grids rather than direct RGB or density values. It solves the fidelity issue of high-interest dynamic objects (e.g., people) across varying poses and time-slices by decoupling volumetric feature accumulation from image synthesis. Unlike its siblings which typically output RGB directly or use complex proposal sampling, TK-Planes outputs low-resolution feature maps that are decoded into final RGB images via a multi-stage convolutional neural network, allowing for significant reductions in ray casting and sampling requirements while improving training and inference speed.

### HexPlane-Swap
HexPlane-Swap variant groups planes with repeated axes like $P_{XY}, P_{XT}$ [S8]. It achieves inferior results because its axes are not complementary, losing features from the particular axis [S8]. On D-NeRF dataset, HexPlane-Swap achieves PSNR 28.562, SSIM 0.954, LPIPS 0.056, Training Time 11m 44s [S8].

### HexPlane-SH
HexPlane-SH is a pure explicit model without MLPs on D-NeRF dataset [S8]. It stores spherical harmonics (SH) as appearance features and directly regresses RGB from it rather than MLPs [S8]. On D-NeRF dataset, HexPlane-SH achieves PSNR 29.284, SSIM 0.952, LPIPS 0.056, Training Time 10m 42s [S8].

### Deep Residual Local Features
Local features $\mathbf{f}_r$ used as a residual connection into the rendering MLP, obtained by projecting the world point $\mathbf{x}$ into source views and extracting features via bilinear interpolation [S9]. The method projects the world point $\mathbf{x}$ into source views using camera parameters $\gamma_i$ and $K_i$, then extracts features at the projected pixel locations from $F_I$ through bilinear interpolation [S9]. Using only local features leads to ineffective performance for occlusions and faraway 360° views; using only global features leads to hallucinations [S9]. The method combines both to mitigate these issues [S9].

### SDF-based 3D GAN with Spatially-Varying Surface Tightness
The method uses an implicit surface representation based on VolSDF, leveraging a spatially-varying parameter similar to Adaptive Shells to control the softness of the surface [S10]. The network uses a StyleGAN-like architecture to map from a Gaussian prior noise vector $\mathbf{z}$ to a triplane representation $T$ [S10]. The noise vector $\mathbf{z}$ has dimension $\mathbb{R}^{512}$ [S10]. The triplane $T$ is conditioned by $\mathbf{w} = \text{Mapping}(\mathbf{z})$ and has dimensions $T(\mathbf{w}) \in \mathbb{R}^{3 \times 32 \times 512 \times 512}$, corresponding to three axis-aligned 2D feature grids ($f_{xy}, f_{xz}, f_{yz}$) [S10]. Previous radiance field representations lack a concrete definition for surface geometry, resulting in bumpy surfaces; SDFs resolve this by providing an implicit surface definition [S10]. Unlike StyleSDF which lacks spatial-variance and leads to over-smoothed geometry, this method uses spatially-varying surface tightness to handle both hard boundaries (skin, eyes) and soft volumetric representations (hair) [S10].

### Micro-Macro Tri-Planes
A decomposition of scene representations into globally shared 'Macro' components and per-scene 'Micro' components to reduce model complexity and memory cost [S7, unofficial]. The method trains $M$ globally shared representations (Macro) that learn common information across scenes, and for each scene, learns only the specific differences (Micro) on top of the shared Macro representation [S7, unofficial]. $M$ is the number of globally shared representations trained across the dataset [S7, unofficial].

### Triplane renderer
Renders a triplane representation into images using explicit volumetric rendering [S11]. The method samples points along the ray, queries a 2-layer fully-connected neural network to output color and density at each sample point, computes 32-dimensional sum-pooled interpolations of triplane features at the sample location, and concatenates or combines the sum-pooled features with a positional embedding of the 3D sample position [S11]. Triplane resolution $N$ is 256 for ShapeNet experiments, 32 for CLEVR1 experiments [S11]. Input image resolution $M$ is 64 for ShapeNet, 32 for CLEVR1 [S11]. Ground plane geometry extending beyond the triplane boundaries is handled by the positional embedding, allowing the network to output a single constant feature for out-of-bounds regions [S11]. Differs from EG3D by using explicit volumetric ray sampling and a 2-layer FC network instead of EG3D's rendering approach [S11].

## Operating characteristics
**Time and Memory Complexity:**
- Memory complexity scales as $O(N^2)$ for the feature planes, compared to $O(N^3)$ for dense voxel grids [S1].
- For PPNG-2 (a variant using tri-plane decomposition), memory complexity is $Q^2 \times 3 \times R \times D$ per volume, where $Q$ is quantization size, $R$ is the number of triplet components, and $D$ is feature dimension [S3].
- Model size for PPNG-2 is 2.45MB using half-precision floating points (including shallow MLP weights) [S3].

**Measured Performance:**
- Higher triplane resolutions guarantee lower degradation of decoded ground truth meshes but increase time and memory constraints [S2].

**Scaling:**
- Allows higher resolutions than dense voxel grids due to $O(N^2)$ scaling [S1].
- Can be produced by CNNs like StyleGAN or diffusion models, or calculated with gradient-based optimization [S5].

**Strengths and Limitations:**
- **Strengths:** Compact representation, efficient evaluation, compatibility with 2D generator architectures (StyleGAN, Diffusion), explicit feature storage allows direct access and editing [S1, S2, S5].
- **Limitations:** Empty space in 3D translates to empty patches in the planes, leading to inefficient space usage [S1]. Requires a decoder MLP, adding computational overhead compared to pure explicit methods [S1].

**When to Use:**
- Use when memory efficiency is critical and the scene has significant empty space or when integrating with 2D generative models [S1, S2].
- Use when a compact, editable representation is needed [S1].

**When Not to Use:**
- Avoid if the scene is extremely dense with no empty space, as the 2D planes may not utilize space efficiently [S1].
- Avoid if strict real-time performance without any neural decoding is required [S1].

## Background
TriPlane NeRF originates from the work on planar factorization for neural radiance fields [S5]. It was introduced as a way to represent 3D scenes using three orthogonal 2D feature planes, enabling efficient querying and rendering [S2, S5]. The method builds on the idea of mapping multidimensional data into lower-dimensional grids, specifically projecting 3D positions onto three orthogonal 2D planes to store and retrieve attributes [S1]. It has been widely adopted in 3D generation (e.g., EG3D, Triplane Diffusion) and compression (e.g., PPNG-2, 3DGS compression) due to its compatibility with standard image codecs and 2D neural networks [S1, S2, S3, S4].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S2] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S3] Plenoptic PNG: Real-Time Neural Radiance Fields in 150 KB, https://doi.org/10.1109/3dv66043.2025.00051, fetched 2026-10-26
[S4] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S5] MultiPlaneNeRF: Neural radiance field with non-trainable representation, https://doi.org/10.1016/j.eswa.2025.127350, fetched 2026-10-29
[S6] TriDF: Triplane-Accelerated Density Fields for Few-Shot Remote Sensing Novel View Synthesis, https://doi.org/10.1109/tgrs.2025.3643432, fetched 2026-10-30
[S7] Exploring 3D-aware Latent Spaces for Efficiently Learning Numerous Scenes, https://doi.org/10.48550/arXiv.2403.11678, fetched 2026-10-29 (unofficial)
[S8] HexPlane: A Fast Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.00021, fetched 2026-10-26
[S9] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S10] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
[S11] RenderDiffusion: Image Diffusion for 3D Reconstruction, Inpainting and Generation, https://doi.org/10.1109/cvpr52729.2023.01213, fetched 2026-10-30
