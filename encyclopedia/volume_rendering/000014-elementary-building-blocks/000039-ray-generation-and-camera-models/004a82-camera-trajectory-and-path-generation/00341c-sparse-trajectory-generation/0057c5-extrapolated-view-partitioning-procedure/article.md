# Extrapolated View Partitioning Procedure

Also called: Testing View Design for Extrapolation

## Overview
The Extrapolated View Partitioning Procedure creates testing views for volume rendering by partitioning a full camera trajectory into training and testing sets [S1]. It deliberately designs spatial partitions to create absolute extrapolation scenarios (e.g., translating or rotating the camera) or relative extrapolation scenarios (by sparsifying training views) [S1]. Unlike sibling methods that align existing trajectories, this procedure focuses on constructing these partitions to guarantee ground truth images exist for the testing poses [S1, 7876-trajectory-alignment-ransac.md].

## How it works
### Inputs and Outputs
*   **Inputs**: A full camera trajectory, a dataset identifier (Waymo, LLFF, or Mip-NeRF 360), and an optional dense correspondence model for geometric augmentation [S1, S2].
*   **Outputs**: A partitioned set of training views and testing (extrapolated) views, and optionally a set of 3D points (SA-Points) derived from these views [S1, S2].

### Data Structures
*   **Camera Pose**: A 4×4 transformation matrix or a tuple $(t_x, t_y, t_z, r_x, r_y, r_z)$ representing position and orientation [G].
*   **View Set**: A list of camera poses classified as `training` or `testing` [G].
*   **SA-Points**: A list of 3D coordinates $(X, Y, Z)$ filtered by reprojection error [S2].

### Steps
1.  **Dataset-Specific Trajectory Design**:
    *   If the dataset is **Waymo**: Generate testing views by applying a rigid transformation to the training camera. Translate the camera by $2$ to $3$ meters or rotate it by $10$ to $15$ degrees horizontally [S1].
    *   If the dataset is **LLFF** or **Mip-NeRF 360**: Partition the existing full trajectory into training and testing sets. The partitioning must ensure that the testing views correspond to locations where ground truth images are available, as free-form trajectory generation is not permitted [S1].
    *   If the scene lacks obvious extrapolated trajectories: Sparsify the training views to create "relative" extrapolated trajectories [S1].
2.  **SA-Points Generation (Optional Geometric Augmentation)**:
    If geometric consistency is required for the extrapolated views, generate 3D points using the following sub-procedure [S2]:
    *   **Dense Correspondence**: Compute dense correspondences between the ground-truth image of an original training view and the rendering from an extrapolated view using a pretrained model (e.g., MASt3R ViTLarge_BaseDecoder_512_catmlpdpt_metric) [S2].
    *   **Subsampling**: Subsample correspondence pairs using a spatial stride of $5$ pixels along both the $x$ and $y$ directions for efficiency [S2].
    *   **Triangulation**: Triangulate 3D points from the matched correspondences. Parallelize this step across multiple CPU threads [S2].
    *   **Reprojection Filtering**: Discard points whose bidirectional reprojection error exceeds $1$ pixel [S2].

### Parameters
*   **Waymo Translation**: $2$ to $3$ meters [S1].
*   **Waymo Rotation**: $10$ to $15$ degrees horizontally [S1].
*   **SA-Points Reprojection Threshold**: $1$ pixel [S2].
*   **SA-Points Spatial Stride**: $5$ pixels [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

def generate_extrapolated_views(dataset_type, full_trajectory):
    training_views = []
    testing_views = []
    if dataset_type == "Waymo":
        for pose in full_trajectory:
            # Translate by 2 to 3 meters or rotate 10 to 15 degrees horizontally [S1]
            dx = 2.5  # Example value within the 2-3m range
            T = [[1, 0, 0, dx], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            extrapolated_pose = mat_mul(pose, T)
            training_views.append(pose)
            testing_views.append(extrapolated_pose)
    elif dataset_type in ["LLFF", "Mip-NeRF 360"]:
        # Partition trajectory to ensure ground truth exists for testing views [S1]
        # Not given in the sources: specific partitioning algorithm
        mid = len(full_trajectory) // 2
        training_views = full_trajectory[:mid]
        testing_views = full_trajectory[mid:]
    else:
        # Sparsify training views to create relative extrapolated trajectories [S1]
        # Not given in the sources: specific sparsification stride or algorithm
        stride = 2
        for i, pose in enumerate(full_trajectory):
            if i % stride == 0:
                training_views.append(pose)
            else:
                testing_views.append(pose)
    return training_views, testing_views

def generate_sa_points(training_view_gt, extrapolated_view_rendering):
    # Compute dense correspondences using MASt3R [S2]
    # Not given in the sources: exact MASt3R API call
    correspondences = []
    # Subsample using 5-pixel spatial stride along x and y [S2]
    subsampled = [(x, y) for x, y in correspondences if x % 5 == 0 and y % 5 == 0]
    # Triangulate 3D points, parallelized across CPU threads [S2]
    # Not given in the sources: exact triangulation implementation
    points_3d = []
    # Filter by bidirectional reprojection error <= 1 pixel [S2]
    valid_points = []
    for point, match in zip(points_3d, subsampled):
        # Not given in the sources: exact reprojection error calculation
        error = 0.5  # Placeholder for computed error
        if error <= 1.0:
            valid_points.append(point)
    return valid_points
```

### Edge Cases and Pitfalls
*   **Ground Truth Availability**: In LLFF and Mip-NeRF 360, generating arbitrary extrapolated trajectories is impossible if ground truth images do not exist for those poses. The method must rely on partitioning existing data rather than synthesizing new poses [S1].
*   **Geometric Artifacts**: Extrapolated renderings may contain geometric artifacts. The use of robust dense correspondence models (like MASt3R) is necessary to handle these distortions during SA-Points generation [S2].
*   **Uncertainty vs. Certainty**: Using uncertainty masks as guidance for denoising can lead to significant inconsistency. The method prefers certainty masks (or $1 - M_{\bar{c}}$) for guidance to maintain consistency [S1].
*   **Memory Complexity**: Not given in the sources [S2].

## Subtopics

### SA-Points Generation (MASt3R)
This variant generates 3D points by computing dense correspondences between a ground-truth training view and an extrapolated view using MASt3R, followed by triangulation and reprojection filtering [S2]. It captures structured scene semantics over 16×16 local patches, making it robust to moderate viewpoint perturbations and geometric artifacts in synthesized views [S2]. The procedure computes dense correspondences using the pretrained MASt3R ViTLarge_BaseDecoder_512_catmlpdpt_metric model [S2]. Correspondence pairs are subsampled using a spatial stride of 5 pixels along both the x and y directions [S2]. Triangulation is parallelized across multiple CPU threads [S2]. Points are filtered by discarding those with a bidirectional reprojection error exceeding 1 pixel [S2].

## Operating characteristics
*   **Time Complexity**: The SA-Points generation step is computationally intensive due to dense correspondence matching and triangulation, but optimized by subsampling correspondences with a spatial stride of 5 pixels and parallelizing triangulation across CPU threads [S2].
*   **Memory Complexity**: Not given in the sources [S2].
*   **Strengths**: Ensures ground truth images exist for testing views in constrained datasets (LLFF/Mip-NeRF 360) and creates controlled extrapolation scenarios (Waymo) [S1]. Provides robust geometric supervision despite rendering artifacts via reprojection filtering [S2].
*   **Limitations**: Restricted to datasets with existing ground truth for extrapolated regions (LLFF/Mip-NeRF 360) [S1]. Waymo-specific parameters (2–3 m translation, 10–15° rotation) may not generalize without adjustment [S1].
*   **When to Use**: When evaluating or training volume rendering models on extrapolated geometry is required, and ground truth data is available for the extrapolated poses [S1].

## Background
The method originates from research into boosting 3D Gaussian Splatting via diffusion models [S1] and self-augmented residual splatting [S2]. It addresses the challenge of training and evaluating models in regions outside observed camera poses [S1, S2]. The specific partitioning strategies for LLFF and Mip-NeRF 360 were developed to handle the constraint that ground truth images must exist for testing views [S1]. The SA-Points generation procedure was introduced to leverage dense correspondence models for geometric consistency in next-best-view selection [S2].

## Sources
[S1] FreeFix: Boosting 3D Gaussian Splatting via Fine-Tuning-Free Diffusion Models, https://doi.org/10.1109/3dv69130.2026.00109, fetched 2026-10-30
[S2] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
