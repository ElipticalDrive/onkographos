# Transformer-based Architectures
## Overview
Transformer-based architectures apply self-attention mechanisms to aggregate features across spatial, temporal, or view dimensions in volume rendering and tomographic reconstruction [S1][S4]. They set themselves apart from sibling methods by explicitly modeling long-range dependencies and cross-view correlations to enable generalizable synthesis and robust sparse-view reconstruction [S1][S4].
## Shared principles
Not given in the sources.
## Subtopics

### [Generalizable Radiance Fields via Transformer Attention](8996-generalizable-radiance-fields-via-transformer-attention.md)
A pure, unified transformer-based architecture that efficiently reconstructs Neural Radiance Fields (NeRFs) on the fly from source views without per-scene optimization. It sets itself apart from siblings by aggregating multi-view image features via a view transformer and composing them along rays via a ray transformer, distinguishing itself from standard NeRF methods that overfit to a single scene. Choose it when cross-scene generalization in novel view synthesis is required.

### [Transformers and Vision Transformers (ViT)](10441-transformers-and-vision-transformers-vit.md)
Transformers compute pairwise attention over input tokens to capture long-range dependencies that local convolutions miss. The Vision Transformer (ViT) adapts this architecture for image data by treating fixed-size patches as tokens. It sets itself apart from siblings by operating on patch-level tokens for global context aggregation. Choose it for super-resolution and denoising tasks where recovering large-scale structures across the full spatial extent of a subvolume is necessary.

### [Line Segment-based Transformer (Lineformer)](19786-line-segment-based-transformer-lineformer.md)
A neural architecture designed for sparse-view X-ray 3D reconstruction, serving as the backbone for Structure-Aware X-ray Neural Radiodensity Fields (SAX-NeRF). It sets itself apart from siblings by computing self-attention locally within line segments of an X-ray rather than globally across all sampled points. Choose it when capturing internal 3D structural dependencies in X-ray projections is required while maintaining linear computational complexity relative to input points.

### [Volume Slot Attention](20094-volume-slot-attention.md)
Extracts a fixed set of $K$ object-centric slot features from volumetric scene representations by iteratively refining attention between input features and persistent slot states. It sets itself apart from siblings by maintaining slot states across iterations and timestamps, enabling the decomposition of a 3D scene into distinct components for dynamic rendering. Choose it when explicit object decomposition and temporal consistency in dynamic volumetric scenes are needed.

### [Sparse-view Tomographic Reconstruction](24333-sparse-view-tomographic-reconstruction.md)
Reconstructs 3D volumes from a limited number of 2D projections, addressing severe artifacts and resolution loss caused by insufficient angular sampling [1409-dudotrans.md]. It sets itself apart from siblings by focusing on volumetric density fields derived from X-ray physics rather than radiance fields, and by encompassing architectures that handle variable view counts and windowed attention mechanisms [13077-x-ray-reconstruction-transformer.md][1409-dudotrans.md]. Choose it when reconstructing medical/computed tomography data from sparse angular sampling is required [13077-x-ray-reconstruction-transformer.md][1409-dudotrans.md].

### Depth-Encoded Ray Transformer (DERT)
- **Definition**: A transformer architecture that infers volume density by incorporating relative depth differences as position encoding, rather than absolute positions [S1].
- **Steps**: 1. Sample $M$ points $p_m$ on ray $r$ with depths $t_m$ [S1]. 2. Calculate relative depth encoding $E_m$ for each point using $\delta_m$ [S1]. 3. Element-wise add $E_m$ to point feature $f_m$ [S1]. 4. Pass through self-attention and feed-forward network to predict volume density $\sigma_m$ [S1].
- **Parameters**: $K$: Length of the position encoding feature vector [S1].
- **Formulas**: 
  $$ \delta_m = \frac{t_m - d}{u(t_{far} - t_{near})} $$
  $$ E_m = \begin{cases} \sin(\omega_k \delta_m) & \text{if } k = 2i \\ \cos(\omega_k \delta_m) & \text{if } k = 2i + 1 \end{cases} $$
  $$ \omega_k = \frac{1}{10000^{2i/K}} $$
  where $d$ is the estimated depth, $t_{near}$ and $t_{far}$ are the near and far plane depths, $u$ is a hyperparameter controlling the range of $\delta_m$, and $\omega_k$ is the frequency coefficient [S1].

### Transformer Proposer Architecture
- **Definition**: A proposer network constrained to reduce computational cost, using a single transformer block for encoder and decoder with a single attention head [S2, unofficial].
- **Layout**: Features projected to 16-D. Single transformer block for encoder. Single transformer block for decoder. Single attention head [S2, unofficial].

### Masked Auto Encoder (MAE) for Generalizable NeRF
- **Definition**: Using Masked Auto Encoder combined with a 3D transformer-based architecture to learn a generalized representation capable of reconstructing unseen scenes [S3].

### NeRFormer
- **Definition**: A model using Transformers for volume rendering, processing ray-depth-ordered feature sequences from multiple source views [S4].
- **Steps**: Processes ray-depth-ordered feature sequences from multiple source views [S4]. Uses alternating pooling and ray-wise attention layers [S4]. Enables effective joint feature aggregation and ray marching [S4].

### Ray Direction Masking
- **Definition**: A technique to enable transformers to model volumetric rendering by implicitly encoding uni-directional ray information, preventing the model from rendering inaccurate surfaces due to bidirectional ray assumptions [S5].
- **Steps**: Include masks in the transformer input to distinguish between frontal and rear points along a camera ray, ensuring the network mimics a volumetric rendering strategy [S5].
- **Pitfalls**: Without masking, a bidirectional ray is implied, causing the network to have difficulty rendering the object’s surface accurately [S5].
- **Comparison**: Appending a volume’s position on a ray to introduce uni-directional ray information is ineffective compared to the original masking strategy [S5].

## Background
The application of attention mechanisms to cross-view aggregation and sparse-view tomography emerged as methods to handle data scarcity and computational complexity in 3D reconstruction [S1][S4]. NeRFormer processes ray-depth-ordered feature sequences from multiple source views using alternating pooling and ray-wise attention layers to enable effective joint feature aggregation and ray marching [S4]. Masked Auto Encoder (MAE) combined with a 3D transformer-based architecture was proposed to learn a generalized representation capable of reconstructing unseen scenes [S3]. Ray direction masking enables transformers to model volumetric rendering by implicitly encoding uni-directional ray information, preventing inaccurate surface rendering caused by bidirectional ray assumptions [S5].

## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S2] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S4] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S5] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
