# Transformer-based Architectures


## Overview
Transformer-based architectures apply self-attention mechanisms to volumetric data, sinograms, or ray samples to capture long-range spatial dependencies [G]. This family solves the ill-conditioning of tomographic reconstruction and enables generalizable reconstruction from sparse views by learning cross-scene geometric priors without per-scene optimization [S2, unofficial][S4]. It distinguishes itself from iterative optimization hybrids by relying purely on deep learning mappings from projection space to volume space [G].

## Shared principles
The family shares the fundamental goal of learning a mapping $f: \mathcal{P} \rightarrow \mathcal{V}$, where $\mathcal{P}$ is the space of sinograms/projections and $\mathcal{V}$ is the space of reconstructed volumes [G]. All methods rely on the differentiability of the forward projection operator $\mathcal{P}$ (or its approximation) to enable gradient-based optimization, either during training (supervised) or inference (unsupervised/implicit) [G]. The core challenge addressed is the ill-conditioning of the Radon transform, which amplifies noise and artifacts in sparse or noisy data [G]. Architectures typically employ convolutional neural networks (CNNs) or transformers to encode spatial hierarchies, often utilizing skip connections to preserve high-frequency details lost during downsampling or projection [G].

## Subtopics

### [Generalizable Radiance Fields via Transformer Attention](8996-generalizable-radiance-fields-via-transformer-attention.md)
Generalizable NeRF Transformer (GNT) is a pure transformer architecture that reconstructs Neural Radiance Fields on the fly from source views without per-scene optimization. It aggregates multi-view features via a view transformer and composes them along rays via a ray transformer, distinguishing itself from standard NeRF methods that overfit to single scenes. Choose it for cross-scene generalization in novel view synthesis from sparse inputs.

### [Transformers and Vision Transformers (ViT)](10441-transformers-and-vision-transformers-vit.md)
ViT computes pairwise attention over input tokens to capture long-range dependencies, addressing limitations of local convolutions in volume super-resolution and denoising. It adapts the Transformer for image-like data by treating fixed-size patches as tokens, enabling attention across the full spatial extent of a subvolume. Choose it when modeling large-scale structures in volume data.

### [Line Segment-based Transformer (Lineformer)](19786-line-segment-based-transformer-lineformer.md)
Lineformer is designed for sparse-view X-ray 3D reconstruction as the backbone for SAX-NeRF. It partitions rays into line segments to compute self-attention locally, avoiding the quadratic cost of global attention and achieving linear complexity with respect to input points. Choose it for capturing internal 3D structural dependencies in X-ray imaging efficiently.

### [Volume Slot Attention](20094-volume-slot-attention.md)
Volume Slot Attention maps input features to a fixed set of $K$ latent "slots" that compete to explain the input. It uses a permutation-invariant, iterative attention mechanism with a GRU update, ensuring slots converge to stable object-centric features rather than aggregating global context. Choose it for object-centric representation in dynamic or static scenes.

### [Sparse-view Tomographic Reconstruction](24333-sparse-view-tomographic-reconstruction.md)
This method addresses the ill-posed inverse problem of reconstructing 3D data from limited 2D projections, where traditional methods produce severe streak artifacts [G]. It leverages Transformers to model global dependencies across sparse views, enabling robust reconstruction from arbitrary view counts [G]. Choose it for sparse-view tomography requiring purely deep learning-based mappings.

#### Depth-Encoded Ray Transformer (DERT)
- **Definition**: A transformer architecture that infers volume density by incorporating relative depth differences as position encoding, rather than absolute positions [S1].
- **Steps**:
    1. Sample $M$ points $p_m$ on ray $r$ with depths $t_m$ [S1].
    2. Calculate relative depth encoding $E_m$ for each point using $\delta_m$ [S1].
    3. Element-wise add $E_m$ to point feature $f_m$ [S1].
    4. Pass through self-attention and feed-forward network to predict volume density $\sigma_m$ [S1].
- **Parameters**:
    - $K$: Length of the position encoding feature vector [S1].
    - $\delta_m = \frac{t_m - d}{t_{far} - t_{near}} \cdot u$, where $d$ is estimated depth, $t_{near}/t_{far}$ are plane depths, and $u$ is a hyperparameter [S1].
    - $\omega_k = \frac{1}{10000^{2i/K}}$ for frequency coefficients [S1].

#### Transformer Proposer Architecture
- **Definition**: A proposer network constrained to reduce computational cost, using a single transformer block for encoder and decoder with a single attention head [S2, unofficial].
- **Layout**: Features projected to 16-D. Single transformer block for encoder. Single transformer block for decoder. Single attention head [S2, unofficial].

#### Masked Auto Encoder (MAE) for Generalizable NeRF
- **Definition**: Using Masked Auto Encoder combined with a 3D transformer-based architecture to learn a generalized representation capable of reconstructing unseen scenes [S3].

#### NeRFormer
- **Definition**: A model using Transformers for volume rendering, processing ray-depth-ordered feature sequences from multiple source views [S4].
- **Steps**:
    - Processes ray-depth-ordered feature sequences from multiple source views [S4].
    - Uses alternating pooling and ray-wise attention layers [S4].
    - Enables effective joint feature aggregation and ray marching [S4].

#### Ray Direction Masking
- **Definition**: A technique to enable transformers to model volumetric rendering by implicitly encoding uni-directional ray information, preventing the model from rendering inaccurate surfaces due to bidirectional ray assumptions [S5].
- **Steps**: Include masks in the transformer input to distinguish between frontal and rear points along a camera ray, ensuring the network mimics a volumetric rendering strategy [S5].
- **Pitfalls**: Without masking, a bidirectional ray is implied, causing the network to have difficulty rendering the object’s surface accurately [S5].
- **Comparison**: Appending a volume’s position on a ray to introduce uni-directional ray information is ineffective compared to the original masking strategy [S5].

## Background
Transformer architectures originated in natural language processing [G]. In volume rendering and tomography, they were introduced to model global dependencies across sparse views and enable generalizable reconstruction without per-scene optimization [G]. Early applications focused on generalizable NeRFs, such as GNT and NeRFormer, which leveraged attention to aggregate multi-view features [S2, unofficial][S4]. Subsequent developments introduced specialized attention mechanisms, such as Lineformer for sparse X-ray reconstruction [S1] and Slot Attention for object-centric representations [S2, unofficial], to better align with the geometric and physical properties of volumetric data. The use of relative depth encoding [S1] and ray direction masking [S5] further refined these architectures for specific rendering tasks.

## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S2] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S4] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S5] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
