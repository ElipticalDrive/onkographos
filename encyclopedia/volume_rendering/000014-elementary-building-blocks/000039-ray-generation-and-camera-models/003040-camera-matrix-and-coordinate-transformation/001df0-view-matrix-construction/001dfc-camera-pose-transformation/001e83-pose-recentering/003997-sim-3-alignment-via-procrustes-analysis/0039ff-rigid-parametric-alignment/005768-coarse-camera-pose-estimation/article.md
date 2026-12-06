# Coarse Camera Pose Estimation


## Overview
Coarse Camera Pose Estimation initializes the camera extrinsics for unposed target images relative to a registered reference image by leveraging a learned scene regressor [S1, unofficial]. It solves the registration problem in sparse uncalibrated image sets by establishing 2D-3D correspondences and solving a Perspective-n-Point (PnP) problem [S1, unofficial]. It differs from its siblings by relying on a neural scene regressor to predict 3D geometry from image pairs, whereas [Homography Parametric Alignment](8618-homography-parametric-alignment.md) uses planar assumptions, [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md) aligns point clouds iteratively, [N-Point Alignment Registration](17730-n-point-alignment-registration.md) solves PnP analytically without learned geometry, and [Geometric Moment Initialization](20995-geometric-moment-initialization.md) uses global image moments [G].

## How it works
**Inputs:**
- Registered reference image $I_i$ (or $I_{ref}$) [S1, unofficial].
- Target image $I_k$ to be registered [S1, unofficial].
- Camera intrinsic matrix $K$ [S1, unofficial].
- Inlier threshold $s_{inlier}$ (typical value: 5,000) [S1, unofficial].
- Reprojection error threshold (typical value: 6 pixels) [S1, unofficial].

**Outputs:**
- Coarse camera pose $T_{coarse}$ (extrinsics) for $I_k$ [S1, unofficial].
- Inlier count $S_k$ [S1, unofficial].
- Boolean flag indicating if $I_k$ is added to the training buffer [S1, unofficial].

**Data Structures:**
- Scene Regressor $f_{SCR}$: A neural network (e.g., Transformer-based) that takes two images and outputs a set of 3D points $\{X_k\}$ in the global coordinate frame [S1, unofficial].
- 2D-3D Correspondences: A set of pairs $\{(u_k, X_k)\}$, where $u_k$ are pixel coordinates in $I_k$ and $X_k$ are the predicted 3D points [S1, unofficial].

**Steps:**
1. **Scene Regression:** Pass $I_i$ and $I_k$ to the scene regressor $f_{SCR}$ to obtain the set of 3D points $\{X_k\}$ in the global coordinate frame [S1, unofficial].
   $$ \{X_k\} = f_{SCR}(I_i, I_k) $$
2. **Correspondence Generation:** Associate each pixel coordinate $u_k$ in $I_k$ with its corresponding predicted 3D point $X_k$ to form 2D-3D correspondences $\{(u_k, X_k)\}$ [S1, unofficial].
3. **Pose Solving:** Solve for the camera pose $T_{coarse}$ and inlier count $S_k$ using RANSAC and a PnP solver (DSAC, modified for anisotropic focal lengths) given $K$ and the correspondences [S1, unofficial].
   $$ T_{coarse}, S_k = \text{PnP}(K, \{(u_k, X_k)\}) $$
   The solver minimizes the reprojection error via the following objective:
   $$ \min_{X_i, C_k} \sum_{i,k} \rho(\|d_{i,k} \cdot \nu_{i,k} - (X_i - C_k)\|_2) $$
   where $C_k$ is the camera center for image $I_k$, $d_{i,k}$ is the scaling factor between a 3D point $X_i$ and the camera center $C_k$, $\nu_{i,k}$ is the ray direction between $X_i$ and $C_k$, and $\rho$ is a robust loss function [S1, unofficial].
4. **Validation:** Compare the inlier count $S_k$ against the threshold $s_{inlier}$ [S1, unofficial].
5. **Buffer Update:** If $S_k > s_{inlier}$, add $I_k$ to the training buffer; otherwise, discard it [S1, unofficial].

**Parameters:**
- $s_{inlier}$: Inlier threshold. Set to 5,000 [S1, unofficial].
- Reprojection Error Threshold: Set to 6 pixels in the DSAC solver [S1, unofficial].
- Focal Lengths: DSAC is modified to support different focal lengths for the x and y axes [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Gauge Ambiguity:** The camera pose of the seed image is fixed during optimization to resolve gauge ambiguity [S1, unofficial].
- **Scale Ambiguity:** The scaling factor between the seed image and its most similar adjacent image is fixed to resolve scale ambiguity [S1, unofficial].
- **Regressor Inaccuracy:** Poses from the scene regressor may be inaccurate if the regressor has not seen the target images; however, an MLP pose refiner was found ineffective for transformer-based regressors [S1, unofficial].
- **Precision:** DSAC typically assumes square pixels; modification is required for anisotropic intrinsics [S1, unofficial].
- **Training Efficiency:** For a new training epoch, previously registered camera poses are fixed and only current epoch poses are optimized [S1, unofficial]. Images are downsampled by 4 during training and inference [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coarse_camera_pose_estimation(I_ref, I_k, K, s_inlier=5000, reproj_thresh=6.0):
    # 1. Scene Regression
    X_k = f_SCR(I_ref, I_k)  # Predicted 3D points in global frame
    
    # 2. Correspondence Generation
    correspondences = [(u_k, X_k) for u_k, X_k in zip(pixel_coords(I_k), X_k)]
    
    # 3. Pose Solving (DSAC with modified anisotropic focal lengths)
    T_coarse, S_k = PnP_RANSAC(K, correspondences, reproj_thresh=reproj_thresh)
    
    # 4 & 5. Validation & Buffer Update
    added_to_buffer = S_k > s_inlier
    if added_to_buffer:
        training_buffer.add(I_k)
        
    return T_coarse, S_k, added_to_buffer
```

## Subtopics

### [Structure-from-Motion (SfM)](16341-structure-from-motion-sfm.md)
A traditional pipeline that estimates camera parameters to build sparse and dense point clouds, followed by mesh generation and texture extraction. It is described as "load-bearing" for Gaussian Splatting because splats require known camera positions to optimize against source images. Choose this method when a robust, traditional initialization is preferred over learned regression.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Effective for incremental registration in unposed image sets. Performance depends on the accuracy of $f_{SCR}$ [S1, unofficial].
- **Strengths:** Handles unposed images directly; integrates seamlessly with neural rendering pipelines [S1, unofficial].
- **Limitations:** Requires a pre-trained scene regressor; poses may require refinement if the regressor is inaccurate for novel views; sensitive to the inlier threshold choice [S1, unofficial].
- **When to use:** When initializing camera poses for neural rendering from unposed image collections where traditional SfM is too slow or unreliable [S1, unofficial].
- **When not to use:** When high-precision poses are required immediately without iterative refinement, or when computational resources for the neural regressor are unavailable [S1, unofficial].

## Background
Originated in the context of registering unposed images within the ZeroGS method [S1, unofficial]. It addresses the need for initial camera poses to optimize splats against source images, a task traditionally handled by Structure-from-Motion (SfM) [S1, unofficial]. The method leverages a learned scene regressor to bypass feature matching and geometric verification steps of traditional SfM, enabling direct pose estimation from image pairs [S1, unofficial].

## Sources
[S1] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
