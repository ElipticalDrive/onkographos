# Chamfer Distance

Also called: Chamfer Distance Metric, Symmetric Chamfer Distance, Symmetric L2 Chamfer Distance, Bidirectional Chamfer Distance

## Overview
Chamfer Distance (CD) is a geometric evaluation metric that measures the average closest-point distance between two point clouds, typically a predicted surface and a ground-truth reference [S1, unofficial][S2, S3]. It serves as a symmetric bidirectional error measure, ensuring that deviations in both the source and target sets contribute to the final score, thereby solving the asymmetry inherent in unidirectional nearest-neighbor distances [G]. Unlike [Neighbor Counting](2905-neighbor-counting.md) which relies on local density, or [BrickDensityRegion Point Splatting](3956-brickdensityregion-point-splatting.md) which uses spatial hashing for density estimation, CD directly quantifies geometric fidelity by aggregating nearest-neighbor distances in both directions [S4, S5].

## How it works
**Inputs and Outputs:**
*   **Input:** Two point clouds, $P$ (predicted) and $Q$ (ground truth), where each point is a vector in $\mathbb{R}^3$.
*   **Output:** A scalar value representing the symmetric Chamfer Distance.

**Data Structures:**
*   $P$: Array of shape $(N_P, 3)$ containing $N_P$ points.
*   $Q$: Array of shape $(N_Q, 3)$ containing $N_Q$ points.
*   For efficient computation, a spatial index structure such as a KD-Tree is built on one or both point clouds to accelerate nearest-neighbor queries [G].

**Formulas:**
The standard symmetric Chamfer Distance is defined as the sum of the mean nearest-neighbor distances in both directions [S1, unofficial][S2, S4]:

$$
CD(P, Q) = \frac{1}{|P|} \sum_{p \in P} \min_{q \in Q} \|p - q\|_2 + \frac{1}{|Q|} \sum_{q \in Q} \min_{p \in P} \|q - p\|_2
$$

Where:
*   $|P|$ and $|Q|$ are the cardinalities (number of points) of the respective sets [S3, S4].
*   $\| \cdot \|_2$ denotes the Euclidean norm (L2 distance) in $\mathbb{R}^3$ [S3, S13].
*   $\min_{q \in Q} \|p - q\|_2$ is the distance from point $p$ to its nearest neighbor in $Q$ [S4].

*Note on Variants:* Some implementations use the squared Euclidean distance directly in the summation without the square root, effectively measuring the mean squared distance [S5, S10]. Others normalize the result by the diagonal length $D$ of the reference bounding box to create a scale-invariant metric [S7].

**Parameters:**
*   **Number of Points ($N$):** The number of points sampled from each surface. Typical values range from 30,000 to 100,000 points for high-fidelity evaluation [S7, S10].
*   **Threshold ($t$):** While primarily used for F-Score calculation, a distance threshold (e.g., $t=0.01$) is often associated with CD pipelines to define precision/recall boundaries [S12].
*   **Clipping:** Errors may be clipped to a maximum distance (e.g., 0.1 meters) to reduce the influence of outliers [S14, unofficial].

**Steps:**
1.  **Alignment:** If the point clouds are not already aligned, perform Iterative Closest Point (ICP) registration. Typical settings include a maximum correspondence distance of 1% of the reference bounding-box diagonal, a convergence tolerance of $10^{-6}$, and a maximum of 50 iterations [S7].
2.  **Sampling:** Extract points from the reconstructed mesh (e.g., via marching cubes at resolution $256^3$) and the ground-truth mesh. Ensure uniform sampling [S10, S7].
3.  **Indexing:** Build a KD-Tree for the target point cloud $Q$ [G].
4.  **Forward Distance:** For each point $p \in P$, find the nearest neighbor $q \in Q$ using the KD-Tree [G].
5.  **Backward Distance:** Build a KD-Tree for $P$ (or reuse if symmetric) [G]. For each point $q \in Q$, find the nearest neighbor $p \in P$ [G].
6.  **Aggregation:** Sum the distances for both directions and divide by the respective cardinalities $|P|$ and $|Q|$ [S1, unofficial].
7.  **Normalization (Optional):** If using the normalized variant, multiply the result by $\frac{100}{2D}$ where $D$ is the bounding box diagonal [S7].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import KDTree

def chamfer_distance(points_pred, points_gt, squared=True):
    """
    Compute the symmetric Chamfer Distance between two point clouds.
    
    Args:
        points_pred: numpy array of shape (N, 3), predicted points.
        points_gt: numpy array of shape (M, 3), ground truth points.
        squared: bool, if True, uses squared Euclidean distance (common in loss functions); 
                 if False, uses Euclidean distance (common in evaluation metrics).
    
    Returns:
        float: The symmetric Chamfer Distance.
    """
    # Step 1: Build KD-Tree for ground truth
    tree_gt = KDTree(points_gt)
    
    # Step 2: Compute distances from pred to gt
    # query returns (distances, indices)
    dist_pred_to_gt, _ = tree_gt.query(points_pred, k=1)
    
    # Step 3: Build KD-Tree for predicted points
    tree_pred = KDTree(points_pred)
    
    # Step 4: Compute distances from gt to pred
    dist_gt_to_pred, _ = tree_pred.query(points_gt, k=1)
    
    # Step 5: Aggregate
    # Mean distance in each direction
    mean_pred_to_gt = np.mean(dist_pred_to_gt)
    mean_gt_to_pred = np.mean(dist_gt_to_pred)
    
    if squared:
        # If squared was requested, we must square the distances before mean, 
        # or take the mean of squared distances. 
        # Note: query returns L2 distance. If squared is True, we square the result.
        mean_pred_to_gt_sq = np.mean(dist_pred_to_gt ** 2)
        mean_gt_to_pred_sq = np.mean(dist_gt_to_pred ** 2)
        return mean_pred_to_gt_sq + mean_gt_to_pred_sq
    else:
        return mean_pred_to_gt + mean_gt_to_pred
```

**Edge Cases and Pitfalls:**
*   **Density Mismatch:** If one point cloud is significantly denser than the other, the mean distance will be biased towards the sparser set's errors. Uniform sampling is critical [S7].
*   **Outliers:** Large deviations (e.g., floating artifacts) can dominate the mean. Clipping distances or using robust variants is recommended [S14, unofficial].
*   **Alignment:** CD is highly sensitive to rigid misalignment. ICP registration is often required before calculation [S7].
*   **Squared vs. Linear:** Sources disagree on whether to use $\|p-q\|_2$ or $\|p-q\|_2^2$. [S1, unofficial][S2, S4, S7, S8] use the linear L2 norm. [S5, S10] use the squared L2 norm. Implementers must check the specific convention of the benchmark being used [G].

## Subtopics

### [Edge Chamfer Distance](6089-edge-chamfer-distance.md)
Edge Chamfer Distance (ECD) measures the preservation of sharp edges by comparing point sets sampled specifically from the edges of ground truth and reconstructed shapes, isolating edge fidelity from global surface fidelity. It is paired with EF1 (F-score on edges) to assess sharpness reconstruction.

### [Pairwise Chamfer Distance via Relative Transform](13046-pairwise-chamfer-distance-via-relative-transform.md)
Computes Chamfer distance between sets of world-to-link transforms by evaluating geometric error of sampled mesh points under relative rigid-body motions, differing from standard point-cloud CD by operating on transform sets.

### [Chamfer Distance Transform](16562-chamfer-distance-transform.md)
A grid-based algorithm estimating distance from any voxel to the nearest boundary using fixed template weights, primarily used for wall thickness calculation and heavy mass region identification in volume data.

### [Vector Distance Transform](16563-vector-distance-transform.md)
Uses vectors within masks for more precise Euclidean distance estimation than standard CDT, used in volume data generation from triangle meshes alongside Brute Force and CDTs.

### [Bidirectional Error Calculation](19338-bidirectional-error-calculation.md)
The foundational symmetric aggregation mechanism for Chamfer Distance, computing a symmetric metric by aggregating directed Chamfer distances in both directions to solve asymmetry [G].

### [Integer-based Chamfer Metric](20339-integer-based-chamfer-metric.md)
Approximates Euclidean distance using integer local distances and a scalar scale factor, confined to a small neighborhood (e.g., $3 \times 3 \times 3$), used as the distance engine for the Continuity Function in interactive volume cutting.

#### Mean Distance Computation
Computes the mean squared distance to the 3 nearest neighbors (excluding self) using a KDTree, returning the result as a tensor [S15, unofficial].

#### DCCVT Loss Functions
Uses Chamfer Distance as part of a loss function $L_{CD}$ involving projected Voronoi vertices and edge midpoints, alongside CVT and Eikonal losses for differentiable mesh generation [S16].

#### Batched Unidirectional Chamfer Distance
Computes unidirectional CD between observed world-frame surface points and object surface points transformed by 4x4 rigid matrices, often used in robotics/volumetric pipelines [S17, unofficial].

#### Chamfer Distance with Color
Extends CD to include color information, calculating a weighted sum of geometric distance and L2 color distance between nearest neighbor colors [S18, unofficial].

#### GS-based Mesh Faces Removal
Uses Chamfer distance between mesh vertices and Gaussian Splat-derived points to remove extraneous mesh faces that exceed a removal threshold $\tau_{remove}$ [S19].

#### Minimum Matching Distance
A complementary metric $MMD(S_g, S_r)$ that averages the Chamfer Distance between each point in the generated set and its nearest neighbor in the reference set [S13].

#### Unidirectional Chamfer Distance
Also known as IPSD (Initialization Point Cloud Structural Deviation), it measures the average distance from initialization points to their nearest structural points, used to quantify alignment accuracy [S20, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \log N + M \log M)$ for building KD-Trees and $O(N \log M + M \log N)$ for nearest-neighbor queries, where $N$ and $M$ are the number of points in the two clouds [G].
*   **Memory Complexity:** $O(N + M)$ to store the point clouds and tree structures [G].
*   **Performance:** On the 'chair' scene, AugNeRF achieved $1.04 \times 10^{-2}$ CD, a 29.25% improvement over vanilla NeRF ($1.47 \times 10^{-2}$) [S8]. On the ABC dataset, a method achieved a CD of 3.15 [S4].
*   **Strengths:** Computationally efficient compared to full mesh intersection methods; sensitive to both missing geometry (completeness) and extra geometry (accuracy) [S14, unofficial].
*   **Limitations:** Sensitive to point density variations; does not account for normal consistency directly (requires separate NC metric) [S2]; requires aligned inputs [S7].
*   **When to Use:** Evaluating geometric reconstruction quality of SDF-based NeRFs, mesh extraction from implicit fields, and point cloud completion [S1, unofficial][S10].
*   **When Not to Use:** When normal orientation is critical (use Normal Consistency) or when topological correctness is the primary concern (use F-Score or Hausdorff Distance for worst-case errors) [S1, unofficial][S2].

## Background
It has become a standard metric in 3D deep learning, particularly for evaluating Neural Radiance Fields (NeRFs) and Signed Distance Function (SDF) reconstructions [S1, unofficial][S10]. It is widely used in benchmarks such as ShapeNet, ABC, and Thingi10k [S4, S10].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
[S3] Dual Contouring over Expanded Cubes (DCx) for Zero-Level Set Extraction from Neural Unsigned Distance Functions, https://doi.org/10.1145/3811388, fetched 2026-11-06
[S4] Self-Supervised Dual Contouring, https://inria.hal.science/hal-04590906v1, fetched 2026-10-26
[S5] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
[S6] Vox-Fusion: Dense Tracking and Mapping with Voxel-based Neural Implicit Representation, https://doi.org/10.1109/ismar55827.2022.00066, fetched 2026-10-26
[S7] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26
[S8] Aug-NeRF: Training Stronger Neural Radiance Fields with Triple-Level Physically-Grounded Augmentations, https://doi.org/10.1109/cvpr52688.2022.01476, fetched 2026-10-26
[S9] cvlab-epfl/voxel2mesh, https://github.com/cvlab-epfl/voxel2mesh, fetched 2026-10-27 (unofficial)
[S10] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
[S11] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S12] Points2NeRF: Generating Neural Radiance Fields from 3D point cloud, https://doi.org/10.1016/j.patrec.2024.07.002, fetched 2026-10-29
[S13] GPN: Generative Point-Based NeRF, https://doi.org/10.1007/978-3-031-82021-2_20, fetched 2026-10-30
[S14] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
[S15] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S16] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
[S17] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S18] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
[S19] OMeGa: Joint Optimization of Explicit Meshes and Gaussian Splats for Robust Scene-Level Surface Reconstruction, https://doi.org/10.1109/WACV61042.2026.00427, fetched 2026-10-30
[S20] LINGO: Latent Initialization and Gradient Optimization for Sparse-view X-ray Novel View Synthesis and CT Reconstruction with 3D Gaussian Splatting, https://arxiv.org/abs/2609.22849, fetched 2026-10-27 (unofficial)
