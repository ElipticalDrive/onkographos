# HashNeRF Parameters

Also called: HashNeRF Hyperparameters

## Overview
HashNeRF Parameters define the configuration and hyperparameters for training Neural Radiance Fields (NeRF) using the Instant Neural Graphics Primitives (InstantNGP) hash encoding [S1, unofficial][S2, unofficial]. This method accelerates NeRF training, achieving comparable quality to original NeRF in approximately 5 seconds on an NVIDIA V100 [S1, unofficial]. It distinguishes itself from dense voxel grids by using sparse, multi-resolution hash tables with d-linear interpolation [S1, unofficial].

## How it works
This article specifies the critical hyperparameters for the InstantNGP hash encoding pipeline's instantiation, optimization, and training loop [S2, unofficial][S3]. The encoding algorithm itself is covered in [Instant Neural Graphics Primitives (InstantNGP) Hash Encoding](3866-instant-neural-graphics-primitives-instantngp-hash-encoding.md) [G].

### Inputs and Outputs
- **Inputs**: Scene data (images, poses), hyperparameter configuration dictionary, GPU hardware [G].
- **Outputs**: Trained neural field model (hash tables, MLP weights), rendered images/poses [G].

### Data Structures
The core data structure is the **Hash Grid Pyramid**, a list of $L$ hash tables [S3]. Each level $l$ contains a flat array of size $H_l \times F$ storing learnable features [S3]. Input coordinates $\mathbf{x}$ are hashed to indices in each level's table, and features are retrieved and interpolated using d-linear interpolation [S1, unofficial]. Features across levels are concatenated and aggregated [S3].

### Parameters and Typical Values
Values marked "default" are from the reference implementation [S2, unofficial] or experimental setups [S3].

1. **Grid Resolution**:
    - `finest_res`: Resolution of the finest hash grid level. Default: 512 [S2, unofficial].
    - `num_levels`: Number of grids in the pyramid. Default: 10 [S3].
    - `growth_factor`: Multiplier between consecutive level resolutions. Default: 2 [S3].
    - *Range*: Resolutions typically range from 16 to 8192 [S3].

2. **Hash Map Size**:
    - `log2_hashmap_size`: Log base 2 of the hash map size per level. Default: 19 [S2, unofficial].
    - *Note*: Some variants use $128^3 = 2^{21}$ [S3].

3. **Feature Size**:
    - `features_per_level`: Dimensionality of the feature vector per voxel. Default: 8 [S3].

4. **Optimization**:
    - `optimizer`: RAdam [S3].
    - `learning_rate`: Initial LR $1 \times 10^{-2}$, cosine decayed to $1 \times 10^{-3}$ [S3].
    - `sparse_loss_weight`: Weight for sparse regularization loss. Default: $1 \times 10^{-10}$ [S2, unofficial].
    - `tv_loss_weight`: Weight for Total Variation loss. Default: $1 \times 10^{-6}$ [S2, unofficial].
    - `raw_noise_std`: Standard deviation of noise added to the output sigma (density) for regularization. Recommended: $1.0$ [S2, unofficial].

5. **Training Loop**:
    - `batch_size`: Number of rays per batch. Default: $2^{16}$ rays [S3].
    - `iterations`: Total training steps. Default: 25,000 [S3].
    - `render_factor`: Downsampling factor for rendering during training (speeds up feedback). Set to 4 or 8 for fast preview [S2, unofficial].
    - `precrop_iters`: Number of iterations to train on central crops. Default: 0 [S2, unofficial].
    - `precrop_frac`: Fraction of image height/width for central crop. Default: 0.5 [S2, unofficial].

6. **Data Loading**:
    - `dataset_type`: 'llff', 'blender', or 'deepvoxels'. Default: 'llff' [S2, unofficial].
    - `testskip`: Load every $N$-th image for test/val sets. Default: 8 [S2, unofficial].
    - `factor`: Downsample factor for LLFF images. Default: 8 [S2, unofficial].
    - `half_res`: Load Blender data at 400x400 instead of 800x800. Default: False [S2, unofficial].
    - `white_bkgd`: Render synthetic data on white background. Default: False [S2, unofficial].
    - `no_ndc`: Do not use Normalized Device Coordinates (use for non-forward-facing scenes) [S2, unofficial].
    - `lindisp`: Sample linearly in disparity rather than depth [S2, unofficial].
    - `spherify`: Use for spherical 360-degree scenes [S2, unofficial].
    - `llffhold`: Take every $N$-th image as LLFF test set. Default: 8 [S2, unofficial].

7. **Logging and Saving**:
    - `i_print`: Frequency of console printouts. Default: 100 [S2, unofficial].
    - `i_img`: Frequency of TensorBoard image logging. Default: 500 [S2, unofficial].
    - `i_weights`: Frequency of weight checkpoint saving. Default: 10,000 [S2, unofficial].
    - `i_testset`: Frequency of testset image saving. Default: 1,000 [S2, unofficial].
    - `i_video`: Frequency of render_poses video saving. Default: 5,000 [S2, unofficial].

8. **Proposal Samplers** (for 360-degree or large scenes):
    - `num_proposal_iterations`: Number of rounds of sampling. Default: 2 [S3].
    - `proposal_sampler_architecture`: Uses hashgrid pyramid + linear layer [S3].
    - `proposal_max_res`: Max resolutions for samplers. Default: 512 and 2048 [S3].
    - `proposal_feature_size`: Feature size for samplers. Default: 1 [S3].

### Steps
1. **Initialize Hash Grids**: Create $L$ hash tables with sizes $2^{\text{log2\_hashmap\_size}}$ and feature dimensions $F$. Initialize weights to zeros or small random values [G].
2. **Load Data**: Parse scene data based on `dataset_type`. Apply `factor` downsampling for LLFF. Set up ray sampling based on `no_ndc`, `lindisp`, and `spherify` flags [G].
3. **Setup Optimizer**: Initialize RAdam with initial learning rate $10^{-2}$ and attach a cosine decay scheduler targeting $10^{-3}$ [S3].
4. **Training Loop** (for `iterations` steps):
    a. Sample a batch of rays of size `batch_size` [S3].
    b. For each ray, sample points along the ray [G].
    c. **Encoding**: Hash each point's coordinate to indices in each level's table [G]. Retrieve features and perform d-linear interpolation on the finest grid [S1, unofficial]. Concatenate features from all levels [S3].
    d. **MLP Forward**: Pass concatenated features through the MLP to predict color and density (sigma) [G].
    e. **Regularization**: Add Gaussian noise to sigma with standard deviation `raw_noise_std` [S2, unofficial]. Compute TV loss and sparse loss if weights are non-zero [S2, unofficial].
    f. **Loss Computation**: Compute reconstruction loss (MSE) against ground truth pixels [G]. Add distortion loss if using Nerfstudio-style losses [S3].
    g. **Backpropagation**: Update hash table features and MLP weights using the optimizer [G].
5. **Logging**: Every `i_print` steps, log metrics. Every `i_img` steps, save images. Every `i_weights` steps, save checkpoints [S2, unofficial].

### Edge Cases and Pitfalls
- **Hash Collisions**: With `log2_hashmap_size` = 19 across multiple levels, collisions are frequent [G]. The `sparse_loss_weight` parameter is provided, but the sources do not specify its exact mitigation mechanism [S2, unofficial].
- **Precision**: Features are stored in float32. Coordinate hashing typically uses float32, though double precision may be required for large coordinate ranges [G].
- **Memory**: Total memory is $M = \sum_{l=0}^{L-1} 2^{\text{log2\_hashmap\_size}} \times F \times 4 \text{ bytes}$, where $L$ is the number of levels, $\text{log2\_hashmap\_size}$ is the log2 of the hash map size, $F$ is the feature dimension, and 4 is the byte size of float32 [G]. For $L=10$, size=$2^{19}$, $F=8$, this is $\approx 160 \text{ MB}$ [S3]. Ensure GPU memory is sufficient [G].
- **Degenerate Input**: Setting `no_ndc` for forward-facing scenes or `spherify` for non-spherical scenes may cause reconstruction artifacts [S2, unofficial].

## Subtopics

### [Hashed Embedding Table Initialization](3188-hashed-embedding-table-initialization.md)
This method initializes the learnable feature tables and optimizer settings for hash-based spatial embeddings in neural radiance fields. It maps continuous coordinates to high-dimensional feature vectors via sparse hash lookups with trilinear interpolation, distinguishing it from dense voxel grids or standard positional encoding.

### L∞ norm scene contraction
A spatial compression technique that shrinks an unbounded scene into a fixed-size bounded space [S4]. It replaces the NDC method in the original NeRF pipeline, aligning the scene model more effectively with the hash code to improve reconstruction efficiency, particularly for long and narrow structures like power transmission lines [S4].

## Operating characteristics
- **Time Complexity**: Training is significantly faster than original NeRF, achieving comparable quality in ~5 seconds on an NVIDIA V100 compared to 1–2 days [S1, unofficial].
- **Memory Complexity**: Memory usage is proportional to the number of levels and hash map size [G]. It is sparse, so it uses less memory than dense voxel grids of equivalent resolution [S3].
- **Strengths**: Extremely fast training; hardware-friendly (hash lookups map to memory access patterns); scalable to high resolutions via multi-resolution grids [S1, unofficial].
- **Limitations**: Hash collisions can cause artifacts; requires careful tuning of `log2_hashmap_size` and `finest_res`; less suitable for very large unbounded scenes without scene contraction [S4].
- **When to Use**: When fast training is required on consumer hardware; for scenes that fit within a bounded volume or can be contracted [S4].
- **When Not to Use**: For very large, unbounded scenes without contraction; when exact geometric precision is required without hash collision artifacts [S4].

## Background
Instant Neural Graphics Primitives (InstantNGP) was introduced to accelerate NeRF training [S1, unofficial]. Hash encoding issues can be transformed into hardware look-up tables [S1, unofficial]. HashNeRF parameters are derived from the implementation details of InstantNGP and its variants like RING-NeRF and ZipNeRF [S3]. The L∞ norm scene contraction was introduced to handle unbounded scenes more effectively than NDC [S4].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S3] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30
[S4] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
