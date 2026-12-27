# Canonical Frame Estimation via Facial Landmarks

Also called: Camera Alignment via Procrustes, Facial Landmark-based Canonical Frame

## Overview
This method estimates a canonical coordinate frame for selfie and full-body captures using facial landmarks, enabling the automatic generation of novel view trajectories for NeRF training [S1]. It serves as a preprocessing step that aligns all input camera poses to a canonical coordinate system using 3D facial keypoints and similarity transformation [S2]. Unlike general Structure-from-Motion (SfM) alignment which relies on scene geometry, this method anchors the coordinate system to specific semantic features of the subject (the face), ensuring consistent orientation regardless of the initial camera pose [S1, S2].

## How it works
**Inputs:**
1. A set of $N$ images with associated camera poses $P_i \in \mathbb{R}^{4 \times 4}$ (extrinsics) and intrinsics, obtained from SfM [S1, S2].
2. 2D facial landmark detections for each image [S1].

**Outputs:**
1. A canonical coordinate frame defined by a rotation matrix $R_{can}$, translation vector $t_{can}$, and scale factor $s$ [S1, S2].
2. Transformed camera poses $P'_i$ aligned to this canonical frame [S2].

**Data Structures:**
*   **2D Landmarks:** For each image $i$, a set of $K$ 2D points $l_{i,k} = (u_{i,k}, v_{i,k})$ where $k \in \{1, \dots, K\}$ [S1]. MediaPipe’s face mesh is used to extract these [S1].
*   **3D Keypoints:** A set of $M=5$ 3D points $X_k = (x_k, y_k, z_k)$ representing the outer eye corners, nose, mouth, and chin [S2].
*   **Canonical Keypoints:** A fixed set of 5 reference points $X^{ref}_k$ computed as the median location of these keypoints across the first 260 subjects in the training set [S2].

**Steps:**

1.  **2D Landmark Detection:** For each input image $i$, compute 2D facial landmarks $l_{i,k}$ using MediaPipe’s face mesh [S1].
2.  **3D Triangulation:** Triangulate the 2D landmarks into 3D space using the SfM camera poses $P_i$ and intrinsic parameters [S1]. Let the resulting 3D points for image $i$ be $\hat{X}_{i,k}$ [S1].
    *   *Note:* This step assumes the subject is static [S1]. If the subject moves, the triangulation is technically incorrect but observed to be sufficiently good for defining the frame even with head rotation [S1].
3.  **Keypoint Selection:** From the triangulated points, identify the 5 specific keypoints corresponding to the outer eye corners, nose, mouth, and chin [S2]. Let the set of 3D points for image $i$ be $X_i = \{\hat{X}_{i,1}, \dots, \hat{X}_{i,5}\}$ [S2].
4.  **Similarity Transform Calculation:** Calculate a similarity transform (rotation $R$, translation $t$, scale $s$) that maps the subject's 3D keypoints $X_i$ to the canonical reference keypoints $X^{ref}$ using Procrustes analysis [S2].
    *   The canonical frame is centered at the face mesh [S1].
    *   The orientation is defined as: $+y$ up, $+x$ right, $-z$ into the face [S1].
    *   The scale is set such that the distance between the eyes (interpupillary distance) matches 6 cm [S1].
5.  **Pose Transformation:** Apply the computed similarity transform to all camera poses $P_i$ to obtain the canonical poses $P'_i$ [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def estimate_canonical_frame(image_poses, intrinsics, image_paths):
    # Step 1: Detect 2D facial landmarks using MediaPipe face mesh [S1].
    all_2d_landmarks = []
    for img_path in image_paths:
        # MediaPipe face mesh detection [S1]
        all_2d_landmarks.append(np.zeros((478, 2))) # Placeholder for MediaPipe output [G]

    # Step 2: Triangulate 2D landmarks to 3D using SfM camera poses [S1].
    all_3d_landmarks = []
    for i, img_path in enumerate(image_paths):
        # Triangulation using camera poses and intrinsics [S1]
        all_3d_landmarks.append(np.zeros((478, 3))) # Placeholder for triangulation output [G]

    # Step 3: Select 5 specific keypoints (outer eyes, nose, mouth, chin) [S2].
    keypoint_indices = [33, 263, 1, 61, 152] # MediaPipe indices [G]
    subject_keypoints = [lm[keypoint_indices] for lm in all_3d_landmarks]

    # Step 4: Define Canonical Reference Keypoints as median across first 260 subjects [S2].
    canonical_keypoints = np.zeros((5, 3)) # Pre-computed median values from first 260 subjects [S2]

    # Step 5: Calculate Similarity Transform via Procrustes [S2].
    X_subject = subject_keypoints[0]
    R, t, s = similarity_procrustes(X_subject, canonical_keypoints) # [G]

    # Step 6: Enforce Metric Scale so interpupillary distance matches 6 cm [S1].
    current_ipd = np.linalg.norm(X_subject[1] - X_subject[0])
    target_ipd = 0.06 # 6 cm in meters
    s = target_ipd / current_ipd

    # Construct the 4x4 similarity transform matrix
    canonical_transform = np.eye(4)
    canonical_transform[:3, :3] = s * R
    canonical_transform[:3, 3] = t

    # Step 7: Transform all camera poses [S2].
    transformed_poses = [canonical_transform @ pose for pose in image_poses]

    return canonical_transform, transformed_poses

def similarity_procrustes(X, Y):
    # Center points
    X_mean = np.mean(X, axis=0)
    Y_mean = np.mean(Y, axis=0)
    X_c = X - X_mean
    Y_c = Y - Y_mean
    # Compute rotation using SVD
    H = X_c.T @ Y_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    # Compute scale
    s = np.sum(Y_c * (R @ X_c.T).T) / np.sum(X_c**2)
    # Compute translation
    t = Y_mean - s * R @ X_mean
    return R, t, s
```

**Parameters:**
*   **Interpupillary Distance:** 6 cm [S1].
*   **Canonical Keypoints:** Median location of 5 keypoints (outer eye corners, nose, mouth, chin) across the first 260 subjects in the training set [S2].
*   **Orientation:** $+y$ up, $+x$ right, $-z$ into the face [S1].

**Edge Cases and Pitfalls:**
*   **Subject Motion:** 3D triangulation of facial landmarks is only strictly correct if the subject is static [S1]. However, it is observed to be sufficiently good for defining the coordinate frame even when the subject rotates their head side-to-side [S1].
*   **Missing Segmentation:** This step is skipped for captures where segmentation masks cannot be obtained (e.g., BADMINTON and B ROOM datasets in the original study) [S1].
*   **Animal Captures:** For animal captures, manual virtual camera paths are generated instead of using this automatic method [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Strengths:** Provides a consistent, semantically meaningful canonical frame for human subjects, enabling automatic novel view trajectory generation (e.g., figure-eight paths) [S1]. It is robust to initial camera pose variations [S2].
*   **Limitations:** Relies on the accuracy of facial landmark detection and SfM poses. Performance degrades if the subject moves significantly during capture, though head rotation is tolerated [S1]. Not applicable to non-human subjects without manual intervention [S1].

## Background
This method was introduced in the context of NeRFies, a framework for reconstructing and animating humans from video [S1]. It addresses the challenge of camera registration in the presence of a moving foreground by anchoring the coordinate system to the subject's face rather than the static background [S1]. The use of Procrustes analysis for alignment is a standard technique in computer vision for shape matching [S2]. The canonical keypoints are derived from a large dataset of 1450 volunteers, with the reference frame computed from the first 260 subjects [S2].

## Sources
[S1] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
