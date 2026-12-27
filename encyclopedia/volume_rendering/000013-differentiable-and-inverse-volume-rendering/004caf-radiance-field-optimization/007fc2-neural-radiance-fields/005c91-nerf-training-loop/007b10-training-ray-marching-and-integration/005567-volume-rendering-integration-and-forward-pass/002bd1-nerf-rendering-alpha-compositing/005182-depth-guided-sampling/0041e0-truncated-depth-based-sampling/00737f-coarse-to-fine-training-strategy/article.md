# Coarse-to-Fine Training Strategy

Also called: Coarse-to-Fine TDBS, Coarse-to-Fine Training

## Overview
A training strategy that progressively improves depth precision to circumvent local minima and refine depth geometry [S2, S3]. It divides optimization into coarse and fine stages, optionally incorporating scene division for large-scale scenes, to accelerate convergence and improve pose estimation accuracy [S2, S3].

## How it works
The strategy manifests in two primary variants depending on the underlying representation.

### Variant 1: TDBS-based Coarse-to-Fine (NeRF)
This variant uses Truncated Depth-Based Sampling (TDBS) in the coarse stage and Uniform Sampling in the fine stage [S2].

**Inputs and Outputs:**
- Input: Monocular depth priors, camera poses, images [S2].
- Output: Optimized radiance field parameters, camera poses [S2].

**Data Structures:**
- Sampling Strategy $S(r)$: A function returning sampled points along ray $r$ [S2].

**Steps:**
1. **Coarse Stage:** For iterations where epoch $< T_s$, sample points using TDBS: $S(r) = S_{TDBS}(r)$ [S2]. TDBS samples points based on a truncated normal distribution around depth priors [S2]. Optimize parameters to converge density values [S2].
2. **Fine Stage:** For iterations where epoch $\ge T_s$, sample points using Uniform Sampling: $S(r) = S_{uni}(r)$ [S2]. This recomputes erroneous depth values based on the optimized majority of points to avoid local minima [S2]. Optimize parameters for remaining iterations [S2].

**Formulas:**
- Sampling strategy switch:
  $$ S(r) = \begin{cases} S_{TDBS}(r) & \text{epoch} < T_s \\ S_{uni}(r) & \text{epoch} \ge T_s \end{cases} $$
  where $S_{TDBS}(r)$ is TDBS and $S_{uni}(r)$ is Uniform Sampling [S2].

**Parameters:**
- $T_s$: Threshold epoch. Set to 1000 [S2]. Corresponds to the epoch at which learning rate scheduling begins [S2].

**Edge Cases and Pitfalls:**
- If monocular depth priors are inaccurate, full-stage TDBS degrades rendering quality; the coarse-to-fine switch prevents the model from falling into local minima [S2].

### Variant 2: Octree/Gaussian-based Coarse-to-Fine (CAG-GS / Octree-NeRF)
This variant consists of three stages: coarse global model training, scene division, and block-wise local fine-tuning [S3]. It is used for large-scale scenes, octree-based implicit surfaces, and 3D Gaussian Splatting [S1, S3].

**Inputs and Outputs:**
- Input: Training views, initial depth priors (optional), semantic features (for CAG-GS) [S1, S3].
- Output: Final scene representation (Octree or Gaussian Anchors) [S1, S3].

**Data Structures:**
- Octree: Hierarchical grid structure [S1].
- Anchors: 3D points with associated features/Gaussians [S3].
- Blocks: Subdivisions of the scene bounding box [S3].

**Steps:**

#### Stage 1: Coarse Global Model Training
1. **Initialization:** Initialize octree with subdivision level $L=6$ (uniform grid resolution $64^3$) [S1]. Apply Gaussian kernels to the Signed Distance Field (SDF) and its gradient $\nabla$ to ensure smooth initial geometry [S1].
   - Compute weight matrix for Gaussian kernel:
     $$ \omega_{i,j,k} = \frac{1}{N} \exp\left(-\frac{(i - \lfloor \frac{k_g}{2} \rfloor)^2 + (j - \lfloor \frac{k_g}{2} \rfloor)^2 + (k - \lfloor \frac{k_g}{2} \rfloor)^2}{2\sigma_g^2}\right) $$
     where $i,j,k \in \{0, 1, \dots, k_g-1\}$ are kernel indices, $N$ is a normalization term, $k_g$ is kernel size, and $\sigma_g$ is standard deviation [S1].
   - Pitfall: Due to non-uniformity of octree structure, not all positions corresponding to the Gaussian kernel will have associated grid points. Calculations are restricted to positions where grid points are present [S1].
   - Typical values: $k_g=5$ for SDF, $k_g=3$ for $\nabla$, $\sigma_g=0.8$ [S1].
2. **Optimization:** Optimize the coarse global model for 60,000 iterations using the combined loss function [S1, S3].

#### Stage 2: Scene Division
1. **Bounding Box Estimation:** Estimate a scene bounding box based on anchor positions in the coarse model [S3].
2. **Block Division:** Sequentially divide the scene along the two axes of the bounding box [S3]. Ensure each block contains an approximately equal number of training views to balance optimization workload [S3]. Typical grid sizes: SmallCity scene divided into $4 \times 4$ blocks; other scenes (Building, Rubble, Residence, Sci-Art) divided into $2 \times 4$ blocks [S3].
3. **View Assignment:** Assign views within each block boundary to the corresponding block initially [S3]. Select additional views outside the boundary based on blending weights [S3]. Compute the ratio of the sum of importance scores of anchors within the block boundary to the total importance score [S3]. If this ratio exceeds threshold $\epsilon$, assign the training view to the target block [S3].
   - Importance score $s(A_j)$ for anchor $A_j$ is computed by accumulating blending weights $\hat{\alpha}_i(x')$ over all pixels $x'$:
     $$ s(A_j) = \sum_{i \in I_j} \sum_{x' \in X} \hat{\alpha}_i(x') $$
     where $\hat{\alpha}_i(x') = \sigma_i G'_i(x') \prod_{k=1}^{i-1} (1 - \sigma_k G'_k(x'))$ is the blending weight for Gaussian $G_i$ when querying pixel $x'$, and $I_j$ is the set of indices of Gaussians constructed by anchor $A_j$ [S3].
   - Parameter: $\epsilon = 0.1$ [S3].

#### Stage 3: Block-wise Local Fine-Tuning
1. **Local Model Instantiation:** Instantiate a local model for each block [S3]. Initialize modules and anchors from the coarse model [S3]. Inherit parameters of MLP decoders and semantic mapping module from the coarse model [S3].
2. **Anchor Initialization:** Iterate over assigned training views [S3]. Select anchors with positive importance scores as initial anchors [S3]. This process introduces out-of-boundary anchors, which help provide reliable estimates for neighboring regions during fine-tuning [S3].
3. **Fine-Tuning:** Fine-tune each block for another 60,000 iterations [S3].
4. **Block Merging:** Discard anchors falling outside the block boundaries [S3]. Merge remaining anchors along shared borders [S3]. Fuse features of merged anchors with semantic features queried from their corresponding semantic mapping modules [S3]. Discard semantic mapping modules of all local models and retain MLP decoders for predicting Gaussian attributes [S3].

**Parameters:**
- $L=6$: Initial subdivision level for coarse stage [S1].
- $L=7$: Subdivision level for fine stage (resolution $128^3$) [S1].
- $\epsilon$: Threshold of importance score ratio, set to 0.1 [S3].

**Edge Cases and Pitfalls:**
- Non-uniform octree structure restricts Gaussian kernel calculations to positions where grid points are present [S1].
- Out-of-boundary anchors are intentionally retained during fine-tuning to stabilize neighboring regions, then discarded during merging [S3].

## Subtopics

### Coarse-to-fine Training Strategy for TDBS
A two-stage training strategy that uses TDBS in the coarse stage to converge density values and Uniform Sampling in the fine stage to recompute erroneous depth values and avoid local minima [S2]. It is applied when monocular depth priors are inaccurate, as full-stage TDBS would degrade rendering quality due to erroneous depth values [S2]. The sampling strategy is defined as $S(r) = S_{TDBS}(r)$ if epoch $< T_s$, and $S_{uni}(r)$ if epoch $\ge T_s$, where $T_s=1000$ [S2].

### Coarse-to-Fine Sampling
A sampling strategy to capture ground truth depth by starting with a large interval around current depth estimation and gradually reducing it, keeping sampling density constant [S4]. It iterates over rays $r_{ji}$ for foreground pixels $i$ of cameras $j$, sampling uniformly in $[d_{ij} - o, d_{ij} + o]$ [S4]. Pitfall: If the real depth is not contained in this interval, it is difficult for appearance to guide geometry optimization [S4].

### Gaussian Kernel Smoothing
A technique applied during the coarse stage of the Octree-based Coarse-to-Fine strategy to ensure smooth initial geometry [S1]. It computes a weight matrix using a Gaussian kernel to smooth the SDF and its gradient [S1]. It is used to facilitate detailed reconstruction in the subsequent fine stage by providing a stable initial structure [S1]. Pitfall: Calculations are restricted to positions where grid points are present due to non-uniform octree structure [S1].

## Operating characteristics
- **Time Complexity:** Increases total training time due to multiple stages and scene division/merging overhead [S1, S3]. Accelerates convergence in the coarse stage [S2].
- **Memory Complexity:** Coarse stage uses lower resolution ($64^3$) reducing initial memory usage [S1]. Fine stage increases resolution ($128^3$) and may involve multiple local models in the divide-and-conquer approach, increasing peak memory usage [S1, S3].
- **Measured Performance:** Accelerates convergence of pose optimization and enhances precision of pose estimation [S2]. Generates more accurate depth geometry compared to single-stage training [S2].
- **Strengths:** Circumvents local minima [S2, S4]; manages large-scale scenes [S3]; handles noisy depth priors [S2]; ensures global consistency [S3].
- **Limitations:** Requires careful tuning of stage transitions ($T_s$, $\epsilon$) [S2, S3]; complex implementation due to scene division and merging [S3]; sensitive to initial depth priors if not handled by TDBS [S2].
- **When to use:** Large-scale scenes [S3]; scenes with noisy monocular depth priors [S2]; octree-based implicit surfaces requiring smooth initialization [S1].
- **When not to use:** Not given in the sources.

## Background
Originated in the context of NeRF optimization with depth priors (TD-NeRF) [S2] and Gaussian Splatting for large scenes (CAG-GS) [S3]. TD-NeRF introduced the coarse-to-fine TDBS strategy to handle inaccurate monocular depth priors [S2]. CAG-GS and Octree-based methods adopted a divide-and-conquer coarse-to-fine approach to manage memory and optimization complexity for large-scale environments [S1, S3].

## Sources
[S1] Real-time volume rendering with octree-based implicit surface representation, https://doi.org/10.1016/j.cagd.2024.102322, fetched 2026-10-27
[S2] TD-NeRF: Novel Truncated Depth Prior for Joint Camera Pose and Neural Radiance Field Optimization, https://doi.org/10.1109/iros58592.2024.10802634, fetched 2026-10-26
[S3] CAG-GS: Consistent Anchor Guided Gaussian Splatting for Large-scale Scene Rendering, https://doi.org/10.1609/aaai.v40i14.38120, fetched 2026-10-29
[S4] Multi-View Reconstruction Using Signed Ray Distance Functions (SRDF), https://doi.org/10.1109/cvpr52729.2023.01602, fetched 2026-10-26
