# Neural Volume Construction

Also called: Sparse 3D ConvNet Feature Aggregation, Sparse Tensor Construction, UV volume construction network, Volume Generator

## Overview
Neural Volume Construction is the process of generating a 3D latent feature volume from input data (such as posed point clouds, multi-view images, or primitive sets) to serve as a spatially explicit representation for subsequent rendering or decoding [S1, S2, S5, S6, S7]. It solves the problem of aggregating multi-view or temporal information into a unified 3D structure that preserves geometric and semantic coherence [S1, S2]. Unlike sibling methods that may rely on implicit MLPs or hybrid representations, this method explicitly constructs a voxel grid or sparse tensor [S1, S2]. It differs from [TensoRF Vector-Matrix Decomposition](9759-tensorf-vector-matrix-decomposition.md) by storing full 3D features rather than decomposed factors, and from [Decoder Network](2301-decoder-network.md) by focusing on the aggregation step rather than the final attribute prediction [S2].

## How it works
The method adapts its pipeline depending on the input modality, such as human performance, general scenes, or detection tasks [S1, S2, S5, S7]. The core logic involves voxelizing input geometry or projecting image features into 3D space, followed by aggregation via a 3D convolutional network or pooling operation [S1, S2, S5, S6].

### Inputs and Outputs
*   **Inputs:** Posed human point clouds with latent codes [S1]; initialized noisy primitives $P$ [S2]; multi-view images [S5, S7]; or frustums from multiple views [S6].
*   **Outputs:** A 3D feature volume $\mathbf{F} \in \mathbb{R}^{H \times W \times D \times C}$ aligned with the world coordinate system [S2], or UV volumes [S1].

### Data Structures
*   **Sparse Tensor:** Used when processing posed point clouds or primitives [S1, S2].
*   **Voxel Grid:** Dense or sparse grid with spatial resolution $H \times W \times D$ and feature dimension $C$ [S2].
*   **Frustum Grid:** A 3D structure representing the volume of a camera's view frustum, transformed to world coordinates [S6].

### Steps

#### 1. Geometry Preparation and Voxelization
*   **For Human Performance [S1]:**
    1.  Input human pose $\theta$ to the SMPL model to animate a point cloud [S1].
    2.  Anchor a set of time-invariant latent codes to the posed point cloud [S1].
    3.  Voxelize the point cloud into a sparse grid [S1].
*   **For General Scenes [S2]:**
    1.  Construct a sparse tensor from initialized noisy primitives $P$ [S2].
*   **For Detection [S5]:**
    1.  Define a voxel grid (e.g., $40 \times 40 \times 16$) [S5].
*   **For PixelNeRF [S7]:**
    1.  Encode input images using a CNN encoder $E$ to produce feature volumes at resolutions $128 \times H/8 \times W/8$ and $256 \times H/16 \times W/16$ [S7].
    2.  Upsample bilinearly to $H/2 \times W/2$ [S7].
    3.  Concatenate along the channel dimension to form a volume of size $512 \times H/2 \times W/2$ [S7].

#### 2. Feature Aggregation via 3D ConvNet or Pooling
*   **Sparse 3D ConvNet [S1, S2]:**
    1.  Process the voxels through a 3D sparse CNN architecture [S1].
    2.  The network follows an encoder-decoder structure with a bottleneck of low spatial dimension and skip connections to preserve local and global information [S2].
    3.  Compute the output feature volume:
        $$ \mathbf{F} = \psi^{3D}(\mathcal{P}) $$
        where $\psi^{3D}$ is the sparse 3D ConvNet and $\mathcal{P}$ is the input sparse tensor/primitives [S2].
    4.  Reduce channels from 352 to 64 to capture low-frequency semantic information [S1].
*   **Frustum Fusion [S6]:**
    1.  Transform frustums from each view to world coordinates [S6].
    2.  Fuse them into a shared 3D neural field represented as density ($V_{Density}$) and feature ($V_{Feat}$) voxel grids [S6].
    3.  For each voxel indexed by $(x, y, z)$, pool all densities and features of the corresponding frustum entries [S6].
    4.  Take the mean of the pooled features as the voxel value (or use attention) [S6].
*   **Multi-View Scattering [S5]:**
    1.  For each camera $i$, cast rays from the origin through each pixel $(u_i, v_i)$ [S5].
    2.  Scatter image features to the voxel in volume $V_i$ for all voxels on the ray [S5].
    3.  Aggregate multi-view features by averaging all effective features [S5].
    4.  Let $M_p$ denote the number of effective 2D projections [S5].
    5.  Compute:
        $$ V_{avg}(p) = \frac{1}{M_p} \sum_{i=1}^{M_p} V_i(p) $$
        [S5].

### Parameters
*   **Output Channels:** 64 (reduced from 352) for human UV volumes [S1].
*   **Voxel Grid Resolution:** $128^3$ for single-camera dynamic scenes [S4]; $40 \times 40 \times 16$ for NeRF-Det [S5].
*   **Warp Field Resolution:** $32^3$ [S4].
*   **Training Iterations:** 100k per sequence [S4].
*   **Encoder Weights:** ImageNet pretrained weights (PyTorch) [S7].

### Edge Cases and Pitfalls
*   **Over-population:** Naive volume features "over populate" projection rays without considering empty spaces, causing ambiguity and detection errors [S5].
*   **Resolution Loss:** For small input images (e.g., $64 \times 64$), standard pooling reduces resolution too much [S7]. Skip the first pooling layer to maintain resolutions at $1/2, 1/2, 1/4, 1/8$ of input instead of $1/2, 1/4, 1/8, 1/16$ [S7].

## Subtopics

### [Neural Inpainting for Holes](8918-neural-inpainting-for-holes.md)
Neural Inpainting for Holes is a post-warping refinement step that fills missing regions (holes) in warped voxel grids or projected images. It solves the "one-to-many" warping issue where expanding geometry leaves target voxels without source data, and corrects local geometric errors caused by inaccurate depth estimates. It sets itself apart from general inpainting by operating on 3D feature volumes to preserve semantic coherence and by being explicitly decoupled from temporal warping logic, relying solely on spatial context within the current frame's warped grid.

### [Sparse Domain Decomposition](9993-sparse-domain-decomposition.md)
Sparse domain decomposition is a technique for representing large-scale volumetric scenes by partitioning the spatial domain into fixed-size subdomains, each modeled by a dedicated neural network (expert). It solves the performance degradation of single-network approaches in large domains, where normalized input coordinates $[0, 1]$ become incoherently clustered, causing poor feature mapping. Unlike single-model approaches, it enables parallel training and inference without inter-process communication by assigning groups of subdomains to each GPU. It differs from standard Mixture-of-Experts (MoE) by using a fixed, non-learnable gate function rather than a learned gating mechanism.

### [TensorBase](10906-tensorbase.md)
TensorBase is a base class for tensor-based volume rendering that manages the axis-aligned bounding box (AABB), grid size, SVD volume initialization, and rendering module selection. It provides the low-level infrastructure for coordinate normalization and step-size calculation, distinguishing itself from sibling methods by handling geometric bounds and ray sampling rather than implementing specific neural architectures or inpainting strategies.

### [4D Semantic Embedding](13330-4d-semantic-embedding.md)
4D Semantic Embedding constructs a spatio-temporal field of semantic feature vectors derived from the Segment Anything Model (SAM) to provide object priors for improved photometric rendering and free-viewpoint object tracking. It sets itself apart from sibling methods like [TensorBase](10906-tensorbase.md) by explicitly leveraging SAM's 2D encoder outputs as ground-truth supervision targets for a learnable 4D field, rather than relying solely on implicit neural representations or sparse voxel structures.

### [Target View Frustum Volume Construction](13840-target-view-frustum-volume-construction.md)
Constructs a radiance volume in the target view frustum space rather than a fixed reference view space to aggregate multi-view input information. It solves the information loss inherent in reference view volumes, where regions outside the reference view's epipolar lines are less likely to be sampled, an issue that worsens with large baselines. It sets itself apart from sibling methods like [TensorBase](10906-tensorbase.md) by explicitly defining the volume geometry relative to the target camera's frustum to maximize information usage from all input views.

### Precomputed Sampling Features
Pre-calculated transmission and phase features stored in a table to accelerate neural network input generation [S3, unofficial]. Perform 4129 template samplings for each volume of medium using a uniform sampling strategy [S3, unofficial]. Generate 254 sampled transmission features and 254 phase transmission features per sample [S3, unofficial]. For phase features: Find volume phase of all template points using formula 6 (MHG/HG), set all possible angles between incident light and camera, find phase features using formulas 2, 3, 4, 5, pre-calculate all sampling points, and save to table [S3, unofficial]. For transmission features: Obtain graded density field by downsampling density field to get graded transmission field [S3, unofficial]. Generate transmission features through 3D-CNN [S3, unofficial]. Obtain sampling transmission features through sampling template [S3, unofficial]. Pre-calculate and store in table [S3, unofficial].

### Neural Volumes Baseline Adaptation
An adaptation of the Neural Volumes method for single-camera dynamic scenes [S4]. It modifies the encoder to take a single input image, disables background estimation, and learns the complete scene centered around the face scaled to a unit cube [S4]. Voxel grid resolution is $128^3$, warp field resolution is $32^3$, and training runs for 100k iterations per sequence [S4].

### NeRF-Det Multi-View Feature Aggregation
For all voxels on the ray, scatter image features to the voxel in volume $V_i$ [S5]. Aggregate multi-view features by averaging all effective features [S5]. Let $M_p$ denote the number of effective 2D projections [S5]. Compute $V_{avg}(p) = \sum_{i=1}^{M_p} V_i(p) / M_p$ [S5]. Naive volume features 'over populate' projection rays without considering empty spaces and geometric constraints, making the 3D representation ambiguous and causing detection errors [S5].

### Frustum Fusion into Shared 3D Neural Field
Transform frustums from each view to world coordinates and fuse them into a shared 3D neural field represented as density and feature voxel grids ($V_{Density}$, $V_{Feat}$) [S6]. Take the mean of the pooled features as the voxel value [S6]. More sophisticated pooling functions (e.g. attention) can be used [S6]. $V_{Density}$ and $V_{Feat}$ have the same spatial size; each voxel indexed by $(x, y, z)$ represents a region in the world coordinate system [S6].

### PixelNeRF Volume Construction
Encode input images using a CNN encoder $E$ to produce feature volumes at resolutions $128 \times H/8 \times W/8$ and $256 \times H/16 \times W/16$ [S7]. Upsample the encoded feature volumes bilinearly to resolution $H/2 \times W/2$ [S7]. Concatenate the upsampled volumes along the channel dimension to form a final volume of size $512 \times H/2 \times W/2$ [S7]. Encoder $E$ uses ImageNet pretrained weights provided through PyTorch [S7]. To avoid losing resolution, skip the first pooling layer so resolutions are $1/2, 1/2, 1/4, 1/8$ of input instead of $1/2, 1/4, 1/8, 1/16$ [S7].

## Operating characteristics
*   **Time Complexity:** Depends on the sparsity of the input [G]. Sparse CNNs [S1, S2] are more efficient than dense convolutions for sparse point clouds.
*   **Memory Complexity:** Proportional to the voxel grid size $H \times W \times D \times C$ [S2]. Sparse representations [S1, S2] reduce this significantly for sparse scenes.
*   **Performance:** Real-time free-view video synthesis is supported [S1]. Single-camera dynamic scenes require 100k iterations for convergence [S4].
*   **Strengths:** Explicit 3D representation allows for easy manipulation (e.g., reposing, reshaping) [S1]. Integrates local and global information via skip connections [S2].
*   **Limitations:** Ambiguity in empty spaces if not handled (e.g., via NeRF branch) [S5]. Resolution loss for small inputs [S7].

## Background
Originating from methods like UV Volumes for Real-time Rendering of Editable Free-view Human Performance [S1] and EVolSplat [S2], this technique leverages 3D sparse CNNs to aggregate features into a latent volume. It builds on earlier work in neural radiance fields and deformable models [S4]. The approach has been adapted for various tasks including 3D object detection [S5], scene generation [S6], and few-shot novel view synthesis [S7].

## Sources
[S1] UV Volumes for Real-time Rendering of Editable Free-view Human Performance, https://doi.org/10.1109/cvpr52729.2023.01595, fetched 2026-10-26
[S2] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S3] A real-time rendering method for high albedo anisotropic materials with multiple scattering, https://doi.org/10.48550/arxiv.2401.14051, fetched 2026-10-26 (unofficial)
[S4] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S5] NeRF-Det: Learning Geometry-Aware Volumetric Representation for Multi-View 3D Object Detection, https://doi.org/10.1109/iccv51070.2023.02131, fetched 2026-10-30
[S6] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29
[S7] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
