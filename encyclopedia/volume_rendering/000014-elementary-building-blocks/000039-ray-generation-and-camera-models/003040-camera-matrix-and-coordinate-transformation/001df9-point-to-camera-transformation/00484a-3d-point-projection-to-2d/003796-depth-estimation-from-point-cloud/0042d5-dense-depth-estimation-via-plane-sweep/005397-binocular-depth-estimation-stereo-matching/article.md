# Binocular Depth Estimation (Stereo Matching)

Also called: DLNR Stereo Matching, Disparity computation, Stereo Depth Estimation with DLNR, Stereo Matching, Stereo depth

## Overview
Binocular depth estimation estimates scene depth from a pair of stereo-aligned images by computing pixel-wise correspondences [S2]. It solves the problem of generating dense depth profiles from sparse or rendered views, serving as a geometric prior for downstream reconstruction tasks like meshing or NeRF optimization [S1]. Unlike monocular methods that infer depth from a single image, this approach leverages geometric consistency between two viewpoints [S2].

## How it works
**Inputs and Outputs**
- **Inputs**: A pair of stereo-aligned images, $I_l$ (left) and $I_r$ (right) [S2]. Camera intrinsics ($f_x$, baseline $B$) are required for error analysis and range validation [S1].
- **Outputs**: A disparity map $d$ and an occlusion mask $M_{occ}$ [S1, S2].

**Data Structures**
- **Feature Maps**: Intermediate representations from the feature extraction network $f_\theta$ [S2].
- **Cost Volume**: A 3D tensor representing matching costs across disparities [S2].
- **Disparity Map**: A 2D image where each pixel value represents horizontal shift (disparity) [S2].
- **Occlusion Mask**: A binary or probability map indicating unreliable regions [S1].
- Exact tensor layouts, field sizes, and bit packing are not given in the sources [S1, S2].

**Steps**
1. **Feature Extraction**: Extract features from both input images using a shared encoder network $f_\theta$ [S2].
   $$ F_l = f_\theta(I_l), \quad F_r = f_\theta(I_r) $$
2. **Cost Volume Construction**: Compute a cost volume $\partial$ representing the similarity or difference between features from $F_l$ and $F_r$ across a range of disparities [S2].
   $$ C = \partial(F_l, F_r) $$
3. **Cost Aggregation**: Aggregate costs in the volume to improve robustness to textureless regions and noise, producing an aggregated cost volume $\delta$ [S2].
   $$ C_{agg} = \delta(C) $$
4. **Disparity Computation**: Decode the aggregated cost volume to predict the final disparity map $d$ [S2].
   $$ d = \eta(C_{agg}) $$
   The entire pipeline is summarized as [S2]:
   $$ d = \eta(\delta(\partial(f_\theta(I_l), f_\theta(I_r)))) $$
5. **Occlusion Masking**: Calculate an occlusion mask to identify regions visible in only one camera [S1]. Compute the left-to-right disparity $d_{lr}$ and right-to-left disparity $d_{rl}$ [S1]. Apply a threshold $\tau$ to the difference:
   $$ M_{occ}(x,y) = \begin{cases} 1 & \text{if } |d_{lr}(x,y) - d_{rl}(x,y)| > \tau \\ 0 & \text{otherwise} \end{cases} $$
   Pixels where the mask is 1 are considered unreliable and should be masked out or filled from adjacent views [S1].

**Parameters**
- **Network Architecture**: Representative networks include CFNet and PCWNet [S2]. For high-quality reconstruction, DLNR with pre-trained Middlebury weights is recommended [S1].
- **Baseline ($B$)**: The horizontal distance between cameras [S1]. A baseline of 7% of the scene radius provides optimal results, balancing the "sweet spot" for the stereo model against the noise limits of novel view synthesis [S1].
- **Valid Depth Range**: To ensure accuracy, depth estimates are considered valid only within $4B \le Z \le 20B$ [S1].

**Pitfalls**
- **Near-Field Error**: Objects too close to the camera may exceed the maximum disparity limit of the algorithm, causing significant errors [S1].
- **Far-Field Error**: Distant objects result in quadratic error growth due to the relationship $\epsilon(Z) \approx \frac{\epsilon(d)^2 f_x}{Z^2 B}$, where $\epsilon(d)$ is disparity error, $f_x$ is focal length, and $B$ is baseline [S1].
- **Occlusions**: Regions occluded in one view but visible in the other produce unreliable disparities if not masked [S1].

## Subtopics

### [MASt3R Feature Integration](15806-mast3r-feature-integration.md)
Enriches cost volumes with deep multi-view features from the MASt3R foundation model to improve depth estimation and mesh reconstruction accuracy. It distinguishes itself from sibling methods by leveraging pairwise multi-view consistency and learned correspondences rather than explicit probabilistic optimization. Choose it when deep multi-view geometric cues are needed for downstream reconstruction pipelines.

### [PatchMatch-based Multi-view Stereo (PM-MVS)](20520-patchmatch-based-multi-view-stereo-pm-mvs.md)
Represents scene geometry using depth and/or normal maps by estimating attributes for each pixel in a reference image through inter-image photometric and geometric consistency. It distinguishes itself from sibling methods like [MASt3R Feature Integration](15806-mast3r-feature-integration.md) by relying on explicit probabilistic optimization and PatchMatch for correspondence rather than learned feature matching. Choose it when generating dense point clouds for meshing, such as via Screened Poisson reconstruction.

## Operating characteristics
- **Accuracy**: DLNR with Middlebury weights outperforms RAFT with RVC weights in qualitative and quantitative metrics [S1].
- **Baseline Sensitivity**: Performance degrades if the baseline is too small (insufficient disparity) or too large (exceeding novel view synthesis noise limits) [S1].
- **Depth Range Limitations**: Accuracy drops significantly outside the $4B$ to $20B$ range due to disparity limits and quadratic error propagation [S1].
- **Computational Cost**: Depends on the selected network (e.g., CFNet, PCWNet, DLNR) [S2]. DLNR is a state-of-the-art neural stereo matching model that achieves better results than RAFT with RVC weights [S1].

## Background
Binocular depth estimation is a fundamental technique in computer vision for recovering 3D structure from 2D images [S2]. It typically involves feature extraction, cost volume construction, aggregation, and disparity computation [S2]. Recent applications integrate these methods into neural rendering pipelines, such as GS2Mesh, where stereo matching provides geometric priors for surface reconstruction from Gaussian Splatting [S1]. The method has been evaluated on datasets like KITTI and Argoverse, demonstrating effectiveness in outdoor driving scenes [S2].

## Sources
[S1] GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views, https://doi.org/10.1007/978-3-031-73024-5_13, fetched 2026-10-29
[S2] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
