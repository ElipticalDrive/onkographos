# Structure-from-Motion (SfM)

Also called: Agisoft Metashape pipeline, MVS reconstruction, Photogrammetric Procedure

## Overview
Structure-from-Motion (SfM) is a traditional image-based reconstruction pipeline that estimates camera parameters to build sparse and dense point clouds, followed by mesh generation and texture extraction [S1]. It recovers camera poses (extrinsics), camera calibration (intrinsics), and a sparse 3D point cloud from a set of uncalibrated photographs [S4, unofficial]. In the context of neural rendering and Gaussian Splatting, SfM is described as "load-bearing" because the splats require known camera positions to optimize against the source images [S4, unofficial]. It serves as the standard method for generating the camera poses and sparse point cloud that serve as the seed for Gaussian Splatting training [S4, unofficial]. The SfM pipeline reconstructs 3D geometry and camera poses from 2D images through feature extraction, matching, geometric verification, incremental reconstruction, and optimization [S4, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** A set of uncalibrated photographs or video frames [S4, unofficial].
**Outputs:** Camera poses (extrinsics $[R|t]$), camera intrinsics (focal length, principal point, distortion), and a sparse 3D point cloud [S4, unofficial].

### Data Structures
*   **Keypoints:** Detected locations in image coordinates $(u, v)$ [S4, unofficial].
*   **Descriptors:** Vectors summarizing local pixel neighborhoods, invariant to rotation, scale, and brightness changes [S4, unofficial].
*   **Matches:** Correspondences between keypoints in different images [S4, unofficial].
*   **3D Points:** Triangulated coordinates $(X, Y, Z)$ in the world frame [S4, unofficial].
*   **Camera Poses:** Rotation matrix $R$ and translation vector $t$ for each image [S4, unofficial].

### Steps
1.  **Feature Extraction:** Find distinctive patches (corners, spots, texture) in each image using a detector like SIFT [S4, unofficial]. SIFT is monochrome, discarding hue and saturation [S4, unofficial]. Compute a descriptor vector for each keypoint [S4, unofficial].
2.  **Pairwise Matching:** Compare descriptors between images to find candidate matches [S4, unofficial]. For large sets, use a vocabulary tree to avoid comparing all $N^2$ pairs [S4, unofficial].
3.  **Geometric Verification:** Apply RANSAC (Random Sample Consensus) to discard incorrect matches [S4, unofficial]. RANSAC guesses a camera relationship from a random subset, checks agreement with remaining matches, and keeps the guess with the most inliers [S4, unofficial]. True matches must lie on a specific line in the other image (epipolar geometry), defined by the fundamental matrix (uncalibrated) or essential matrix (calibrated) [S4, unofficial].
4.  **Incremental Reconstruction:** Start with a good pair (wide baseline, many matches) [S4, unofficial]. Reconstruct the two cameras and triangulate their shared points [S4, unofficial]. Triangulation finds the closest approach of rays from camera centers through feature locations [S4, unofficial]. Register new cameras using Perspective-n-Point (PnP) based on known 3D points and their 2D projections [S4, unofficial]. Triangulate new points added by the registered camera [S4, unofficial]. Repeat until all images are registered [S4, unofficial].
5.  **Bundle Adjustment (BA):** Run periodically to minimize total reprojection error (pixel distance between actual and estimated 2D projections) by optimizing all camera poses and 3D points simultaneously [S4, unofficial]. Intrinsics are treated as unknowns to be recovered via self-calibration within BA, rather than relying solely on EXIF metadata [S4, unofficial]. If photos come from the same physical camera with a fixed lens, intrinsics are shared across the whole set to better constrain the solution [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def structure_from_motion(images):
    # Step 1: Feature Extraction
    keypoints = {}
    descriptors = {}
    for img_id, img in images.items():
        keypoints[img_id], descriptors[img_id] = extract_sift(img)

    # Step 2: Pairwise Matching
    matches = {}
    img_ids = list(images.keys())
    for i in range(len(img_ids)):
        for j in range(i + 1, len(img_ids)):
            img_a, img_b = img_ids[i], img_ids[j]
            matches[(img_a, img_b)] = match_descriptors(descriptors[img_a], descriptors[img_b])

    # Step 3: Geometric Verification
    verified_matches = {}
    for pair, match_list in matches.items():
        verified_matches[pair] = ransac_verification(match_list)

    # Step 4: Incremental Reconstruction
    # Initialize with best pair (heuristic: pair with most verified matches)
    init_pair = max(verified_matches, key=lambda p: len(verified_matches[p]))
    cam1, cam2 = reconstruct_pair(init_pair, verified_matches[init_pair])
    points_3d = triangulate(cam1, cam2, verified_matches[init_pair])
    registered_cameras = {init_pair[0]: cam1, init_pair[1]: cam2}

    # Register remaining cameras
    remaining = set(img_ids) - set(registered_cameras.keys())
    while remaining:
        # Select next image with most matches to already registered cameras
        next_img = max(remaining, key=lambda img: sum(
            len(verified_matches.get((img, reg), [])) + len(verified_matches.get((reg, img), []))
            for reg in registered_cameras
        ))
        # Gather 2D-3D correspondences for PnP
        correspondences = []
        for reg_img in registered_cameras:
            pair = (next_img, reg_img) if (next_img, reg_img) in verified_matches else (reg_img, next_img)
            for m in verified_matches[pair]:
                correspondences.append((m.u_next, m.v_next, m.X, m.Y, m.Z))
        # PnP to find pose
        cam_new = solve_pnp(correspondences, next_img)
        registered_cameras[next_img] = cam_new
        remaining.remove(next_img)
        # Triangulate new points
        new_points = triangulate(cam_new, registered_cameras, verified_matches)
        points_3d.update(new_points)

        # Step 5: Bundle Adjustment
        if len(registered_cameras) % 10 == 0:
            bundle_adjustment(registered_cameras, points_3d, verified_matches)

    return registered_cameras, points_3d

def extract_sift(img):
    # Detect keypoints and compute descriptors
    # Returns list of keypoints and descriptor vectors
    pass

def match_descriptors(desc_a, desc_b):
    # Find nearest neighbors in descriptor space
    pass

def ransac_verification(match_list):
    # RANSAC to filter matches based on epipolar geometry
    # Returns inliers
    pass

def reconstruct_pair(pair, matches):
    # Estimate relative pose and triangulate initial points
    pass

def solve_pnp(correspondences, img_id):
    # Perspective-n-Point solver
    pass

def triangulate(cam1, cam2, matches):
    # Find closest approach of rays
    pass

def bundle_adjustment(cameras, points, matches):
    # Non-linear least squares optimization
    pass
```

### Parameters and Edge Cases
*   **Intrinsics:** Treated as unknowns in BA. If zooming occurred during capture, images have different intrinsics, violating the shared-intrinsics assumption [S4, unofficial].
*   **Rolling Shutter:** Common in phones/drones; smears geometry during fast motion, violating the pinhole model assumption [S4, unofficial].
*   **Cropped/Resized Images:** Invalidate the principal point and focal length relative to the original sensor [S4, unofficial].
*   **Video Processing:** Motion blur smears feature points, causing bad matches [S4, unofficial]. Mitigation: detect/drop blurriest frames and shoot at high shutter speeds [S4, unofficial]. Processing too many nearly-identical video frames (tiny baselines) wastes compute and provides little new triangulation information [S4, unofficial].

## Subtopics

### [Canonical Frame Estimation via Facial Landmarks](16399-canonical-frame-estimation-via-facial-landmarks.md)
This method estimates a canonical coordinate frame for selfie and full-body captures using facial landmarks, enabling the automatic generation of novel view trajectories for NeRF training. It serves as a preprocessing step that aligns all input camera poses to a canonical coordinate system using 3D facial keypoints and similarity transformation. Unlike general Structure-from-Motion (SfM) alignment which relies on scene geometry, this method anchors the coordinate system to specific semantic features of the subject (the face), ensuring consistent orientation regardless of the initial camera pose.

### [Deep Image Matching Initialization](16400-deep-image-matching-initialization.md)
Deep Image Matching Initialization is a preprocessing pipeline that constructs a robust initial 3D geometry scaffold from uncalibrated input images, replacing traditional sparse Structure-from-Motion (SfM) methods. It solves the limitations of SfM and Multi-View Stereo (MVS) regarding robustness, efficiency, and scalability in challenging scenes. By leveraging deep learning backbones for pose and depth prediction, or deep feature matching for correspondence, it generates a dense, geometry-aware point cloud that serves as the foundation for subsequent neural rendering optimization.

### [Preprocessing and Initialization](18949-preprocessing-and-initialization.md)
Preprocessing and Initialization estimates camera poses and generates an initial point cloud from input images to provide extrinsic parameters and a spatial prior for neural rendering. What sets it apart from its siblings, [Canonical Frame Estimation via Facial Landmarks](16399-canonical-frame-estimation-via-facial-landmarks.md) and [Deep Image Matching Initialization](16400-deep-image-matching-initialization.md), is its reliance on geometry-based multi-view stereo techniques, often augmented with constraints like low-frequency masking or omnidirectional rectification.

### On-the-Fly SfM
Traditional SfM frameworks (e.g., COLMAP) are incapable of processing images in an online manner [S5]. On-the-Fly SfM employs a Hierarchical Weighted Local Bundle Adjustment (BA), in which only neighboring connected and registered images are incorporated into BA after acquiring a new image [S5]. Unlike COLMAP’s BA, which incurs a substantial computational cost as the number of images increases, Hierarchical Weighted Local BA significantly reduces time complexity, ensuring efficient processing [S5]. Additionally, On-the-Fly SfM can achieve online feature matching via global feature retrieval on HNSW (Hierarchical Navigable Small World), enabling efficient dynamic updates for the matching matrix [S5]. On-the-fly SfM allows for near real-time pose estimation and sparse point cloud generation immediately after capturing a new image, ensuring a continuous and timely input for subsequent optimization [S5].

### Camera Parameter Learning
A training strategy that enhances model robustness to camera parameters when small camera motion hinders standard SfM estimation (e.g., COLMAP) [S6]. It uses RCVD to predict initial camera parameters for the input video [S6]. Simultaneously, it updates both camera parameters and MLPs during training to enhance robustness [S6].

## Operating characteristics
*   **Time Complexity:** Incremental reconstruction scales with the number of images and points [G]. Global Bundle Adjustment is expensive [G]. On-the-Fly SfM reduces time complexity by using local BA [S5].
*   **Performance:** COLMAP is the de facto standard tool [S4, unofficial]. For 310 frames, COLMAP takes 00:08:26, HLOC takes 01:08:39, and LocalRF takes 23:20:52 [S3]. For 1392 frames, COLMAP takes 00:49:29, HLOC takes 21:51:34, and LocalRF takes 75:10:54 [S3]. For 2784 frames, COLMAP takes 04:32:53 [S3]. COLMAP performs well with dense views (2784 frames), whereas HLOC demonstrates better effectiveness with sparse views (310, 1392 frames) [S3].
*   **Strengths:** Produces explicit geometry (point clouds and meshes) [S1]. Load-bearing for Gaussian Splatting [S4, unofficial].
*   **Limitations:** Requires dense views for best results with COLMAP [S3]. Sensitive to motion blur, rolling shutter, and zooming [S4, unofficial]. LocalRF has extensive running time [S3].
*   **When to use:** Standard pipeline for heritage documentation and comparative baseline evaluation against NeRFs [S1]. Used to generate camera poses and sparse point clouds for Gaussian Splatting training [S4, unofficial].
*   **When not to use:** When small camera motion hinders standard SfM estimation (use Camera Parameter Learning) [S6]. When online processing is required (use On-the-Fly SfM) [S5].

## Background
SfM is a technique to recover camera poses, camera calibration, and a sparse 3D point cloud from a set of uncalibrated photographs [S4, unofficial]. It is described as "load-bearing" for Gaussian Splatting because the splats require known camera positions to optimize against the source images [S4, unofficial]. The de facto standard tool for SfM is COLMAP, an open-source SfM and Multi-View Stereo package by Schönberger and Frahm (CVPR 2016) [S4, unofficial]. GLOMAP (Pan et al., ECCV 2024) solves the reconstruction globally instead of incrementally, making it dramatically quicker on large sets compared to COLMAP, while producing compatible output [S4, unofficial]. SfM is used in heritage documentation and as a preprocessing step for NeRF training [S1, S3].

## Sources
[S1] Comparative Assessment of Neural Radiance Fields and Photogrammetry in Digital Heritage: Impact of Varying Image Conditions on 3D Reconstruction, https://doi.org/10.3390/rs16020301, fetched 2026-10-26
[S2] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S3] Towards Abdominal 3-D Scene Rendering from Laparoscopy Surgical Videos Using NeRFs, https://doi.org/10.1007/978-3-031-45673-2_9, fetched 2026-10-26
[S4] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
[S5] Gaussian On-the-Fly Splatting: A Progressive Framework for Robust Near Real-Time 3DGS Optimization, https://doi.org/10.1109/lra.2025.3632729, fetched 2026-10-30
[S6] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
