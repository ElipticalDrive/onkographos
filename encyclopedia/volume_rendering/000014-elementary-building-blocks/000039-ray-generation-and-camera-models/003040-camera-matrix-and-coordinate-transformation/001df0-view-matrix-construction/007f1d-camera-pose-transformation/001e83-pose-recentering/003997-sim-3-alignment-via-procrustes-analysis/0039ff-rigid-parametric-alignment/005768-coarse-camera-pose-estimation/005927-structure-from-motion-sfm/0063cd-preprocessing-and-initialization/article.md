# Preprocessing and Initialization

## Overview
Preprocessing and Initialization estimates camera poses and generates an initial point cloud from input images to provide extrinsic parameters and a spatial prior for neural rendering [S1, S2]. What sets it apart from its siblings, [Canonical Frame Estimation via Facial Landmarks](16399-canonical-frame-estimation-via-facial-landmarks.md) and [Deep Image Matching Initialization](16400-deep-image-matching-initialization.md), is its reliance on geometry-based multi-view stereo techniques, often augmented with constraints like low-frequency masking or omnidirectional rectification [S1, S2].

## How it works
The method consists of camera pose estimation and point cloud initialization [S1, S2]. Implementation details vary depending on the variant and the rendering representation [S1, S2].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images $\{I_i\}_{i=1}^N$ [G].
*   (Optional) Intrinsic camera parameters $\{K_i\}_{i=1}^N$ (estimated during SfM if unknown) [G].
*   (Optional) Pre-trained depth estimation model (for dense point cloud extraction via spherical rectification and disparity networks) [S1].

**Outputs:**
*   Estimated camera poses $\{P_i\}_{i=1}^N$ (extrinsic matrices) [S1, S2].
*   Estimated camera intrinsics $\{K_i\}_{i=1}^N$ (if not provided) [G].
*   An initial 3D point cloud $P_0$ in a global coordinate frame [S1, S2].
*   A scaling coefficient $s$ for normalizing coordinates to a unit sphere [S1].
*   (Optional) A background sphere definition for far-plane representation (for spherical representations) [S1].

### Data Structures
1.  **Camera Pose ($P_i$):** A $4 \times 4$ transformation matrix mapping world coordinates to camera coordinates [G].
2.  **Camera Intrinsic ($K_i$):** A $3 \times 3$ matrix containing focal lengths and principal point coordinates [G].
3.  **Point Cloud ($P_0$):** A list of 3D points $\{X_m\}$, where each point $X_m$ has a 3D coordinate and an associated track $V_m$ (the set of image indices where the point is visible) [S2].
4.  **Sphoxel:** A spherical voxel defined by a center, radius, and subdivision level, initialized to reach a minimum solid angle $\alpha_{min}$ [S1].

### Steps

#### 1. Feature Extraction and Matching
Extract local features from all input images and match features between image pairs to establish correspondences [S2].

#### 2. Camera Pose Estimation
Estimate the relative rotation and translation between matched image pairs [S2]. Perform bundle adjustment to optimize camera poses $\{P_i\}$ and intrinsic parameters $\{K_i\}$ (if estimated) to minimize reprojection error [S2].
*   **Standard SfM:** Requires tracks with a minimum length of $|V_m| \ge 3$ views [S2].
*   **Low-Frequency-Aware SfM:** Relaxes the minimum track length to $|V_m| \ge 2$ views to increase point density in low-texture regions [S2].

#### 3. Triangulation
Reconstruct 3D points $\{X_m\}$ from the matched 2D points and estimated camera poses using triangulation [S2].

#### 4. Coordinate Frame Formation
Establish a global coordinate system for the point cloud in metric units [S1].
*   **Origin:** Place the origin at the center of the camera positions [S1].
*   **Near Bound:** Set the near sphere bound to contain all camera positions [S1].
*   **Far Bound:** Set the far sphere bound to fit the recovered point cloud inside the sphere [S1].
*   **Background:** For spherical representations, place a final sphere at the far plane with view-independent color decoded by a background MLP to represent scene elements at infinity [S1].

#### 5. Normalization
Scale the binoctree and point cloud coordinates into a unit sphere [S1]. Store the scaling coefficient $s$ for later metric re-scaling [S1].

#### 6. Initialization of Spatial Representation
*   **For Binoctree (Spherical):** Subdivide the tree to its finest level using the scaled initial 3D point cloud until all sphoxels reach a minimum solid angle $\alpha_{min}$ [S1]. The value of $\alpha_{min}$ is derived from the baseline and image sizes, typically set between $5 \times 10^{-4}$ and $1 \times 10^{-3}$ [S1].
*   **For Standard 3DGS:** Use the triangulated points as the initial Gaussian primitives [S2].

### Formulas

**Reprojection Error Minimization (Low-Frequency-Aware SfM):**
The optimization problem for estimating 3D points $\{X'_m\}$ given camera poses $\{\hat{P}_i\}$ is:
$$
\{X'_m\} = \arg \min_{\{X'_m\}} \sum_{m: |V_m| \ge 2} \sum_{i \in V_m} \rho \left( \pi(K_i, \hat{P}_i, X'_m) - \tilde{x}_{i,m} \right)^2
$$
Where:
*   $V_m$ is the set of views where point $m$ is visible [S2].
*   $|V_m| \ge 2$ is the relaxed track length constraint [S2].
*   $\pi(K_i, \hat{P}_i, X'_m)$ is the projection of point $X'_m$ into image $i$ using intrinsic $K_i$ and pose $\hat{P}_i$ [S2].
*   $\tilde{x}_{i,m}$ is the observed 2D point location in image $i$ [S2].
*   $\rho$ is a loss function applied to the reprojection error [S2].

**Low-Frequency Image Generation:**
Low-frequency images $\{I_{mask}\}$ are derived from input views $\{I_i\}$ using gradient-based masking (Sobel operator) [S2].
$$
I_{mask} = \text{Mask}(I_i)
$$
Where $\text{Mask}$ removes high-frequency content [S2].

**Augmented View Set:**
$$
I_{aug} = \{I_i, I_{mask}\}_{i=1}^N
$$
This doubles the number of views to $2N$ for feature extraction and SfM [S2].

### Parameters
*   **Minimum Track Length:** $|V_m| \ge 2$ for Low-Frequency-Aware SfM; $|V_m| \ge 3$ for Standard SfM [S2].
*   **Minimum Solid Angle ($\alpha_{min}$):** Between $5 \times 10^{-4}$ and $1 \times 10^{-3}$ for sphoxel initialization [S1].
*   **Scaling Coefficient:** Determined by the bounding sphere of the point cloud [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def preprocess_and_initialize(images, use_low_freq_variant=False, use_omnidirectional=False):
    # Step 1: Pre-processing based on variant
    if use_low_freq_variant:
        low_freq_images = [apply_gradient_mask(img) for img in images]
        augmented_images = [img for pair in zip(images, low_freq_images) for img in pair]
        input_images = augmented_images
    else:
        input_images = images

    # Step 2: Feature Extraction and Matching
    features = extract_features(input_images)
    matches = match_features(features)

    # Step 3: Camera Pose Estimation
    poses, intrinsics = estimate_poses_and_intrinsics(matches, use_omnidirectional)

    # Step 4: Triangulation
    min_track_length = 2 if use_low_freq_variant else 3
    point_cloud = triangulate_points(poses, intrinsics, matches, min_track_length)

    # Step 5: Coordinate Frame Formation
    camera_centers = get_camera_centers(poses)
    origin = np.mean(camera_centers, axis=0)
    transform_matrix = translation_matrix(-origin)
    point_cloud = apply_transform(point_cloud, transform_matrix)
    poses = [apply_transform_pose(p, transform_matrix) for p in poses]

    # Step 6: Normalization
    max_dist = max(np.linalg.norm(p - origin) for p in point_cloud)
    scale_factor = 1.0 / max_dist
    point_cloud = [p * scale_factor for p in point_cloud]
    poses = [apply_scale_pose(p, scale_factor) for p in poses]

    # Step 7: Sphoxel Initialization
    alpha_min = 1e-3
    binoctree = initialize_binoctree(point_cloud, alpha_min)

    return poses, intrinsics, point_cloud, scale_factor, alpha_min

def apply_gradient_mask(image):
    gray = to_grayscale(image)
    sobel_x = apply_sobel(gray, axis=0)
    sobel_y = apply_sobel(gray, axis=1)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    threshold = np.mean(magnitude) * 2.0
    high_freq_mask = magnitude > threshold
    low_freq_image = image.copy()
    low_freq_image[high_freq_mask] = 0
    return low_freq_image

def extract_features(images):
    # Standard keypoint detection and descriptor extraction [G]
    pass

def match_features(features):
    # Standard pairwise feature matching [G]
    pass

def estimate_poses_and_intrinsics(matches, use_omnidirectional):
    if use_omnidirectional:
        # OpenVSLAM structure from motion [S1]
        pass
    # Standard bundle adjustment [G]
    pass

def triangulate_points(poses, intrinsics, matches, min_track_length):
    # Standard linear triangulation filtering by track length [G]
    pass

def get_camera_centers(poses):
    return np.array([p[:3, 3] for p in poses])

def translation_matrix(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T

def apply_transform(points, T):
    pts_h = np.hstack([np.array(points), np.ones((len(points), 1))])
    return (T @ pts_h.T).T[:, :3]

def apply_transform_pose(P, T):
    return T @ P

def apply_scale_pose(P, s):
    P_new = P.copy()
    P_new[:3, 3] *= s
    return P_new

def initialize_binoctree(points, alpha_min):
    # Sources do not specify the exact subdivision algorithm; standard octree subdivision based on point density and solid angle is used [G].
    pass

def to_grayscale(image):
    return np.mean(image, axis=2)

def apply_sobel(gray, axis):
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) if axis == 1 else np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    # 2D convolution implementation [G]
    padded = np.pad(gray, 1, mode='edge')
    out = np.zeros_like(gray)
    for i in range(gray.shape[0]):
        for j in range(gray.shape[1]):
            out[i, j] = np.sum(padded[i:i+3, j:j+3] * kernel)
    return out
```

### Edge Cases and Pitfalls
*   **Low-Texture Regions:** Standard SfM may fail to produce sufficient points in smooth areas [S2]. The Low-Frequency-Aware variant mitigates this by relaxing track length constraints and masking high-frequency content [S2].
*   **Omnidirectional Video:** Requires spherical rectification and specific disparity estimation networks for dense point cloud extraction [S1].
*   **Precision:** Scaling coordinates to a unit sphere is crucial for numerical stability in neural network training. The scaling coefficient must be stored for metric re-scaling [S1].
*   **Degenerate Input:** If the input images have insufficient overlap, SfM may fail to estimate poses [S2]. The Low-Frequency-Aware variant helps by increasing the number of views and relaxing constraints [S2].

## Subtopics

### Low-Frequency-Aware Structure-from-Motion
A variant of the standard SfM pipeline designed to improve coverage in low-texture regions by relaxing track matching constraints and augmenting input images with low-frequency content [S2]. It pre-masks high-frequency regions and utilizes two-view tracks (minimum track length of 2) to yield a denser initial point set [S2]. This method is chosen when the input scene has large smooth areas or low-texture regions where standard SfM fails to produce sufficient points [S2]. It builds on [Structure-from-Motion (SfM)](16341-structure-from-motion-sfm.md) by modifying the track length constraint and input image set [S2].

## Operating characteristics
*   **Time Complexity:** Dominated by feature extraction and matching, which is typically $O(N^2)$ for pairwise matching, where $N$ is the number of images [G]. Bundle adjustment is iterative and depends on the number of points and cameras [G].
*   **Memory Complexity:** Proportional to the number of matches and points [G]. The augmented view set doubles the memory requirement for feature extraction in the Low-Frequency-Aware variant [S2].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with the number of input images and the complexity of the scene (number of features) [S2].
*   **Strengths:** Provides a geometrically accurate initial point cloud and camera poses. The Low-Frequency-Aware variant improves coverage in challenging regions [S1, S2].
*   **Limitations:** Relies on the presence of sufficient texture and overlap. May fail in highly repetitive or featureless scenes without augmentation [S2].
*   **When to Use:** When accurate camera poses and a dense initial point cloud are required for volume rendering or 3D reconstruction [S1, S2].
*   **When Not to Use:** When real-time performance is critical and the scene is highly dynamic or lacks sufficient texture [S2].

## Background
The method originates from traditional Structure-from-Motion (SfM) and Multi-View Stereo (MVS) techniques [G]. The Low-Frequency-Aware variant was introduced in "Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS" (2026) to address the limitations of standard SfM in sparse-view scenarios [S2]. The omnidirectional variant was introduced in "OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees" (2024) for spherical scene representations [S1]. These methods are widely used in neural rendering pipelines, such as NeRF and 3D Gaussian Splatting, to provide initial camera poses and point clouds [S1, S2].

## Sources
[S1] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
[S2] Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS., https://doi.org/10.1109/tvcg.2026.3736471, fetched 2026-10-26
