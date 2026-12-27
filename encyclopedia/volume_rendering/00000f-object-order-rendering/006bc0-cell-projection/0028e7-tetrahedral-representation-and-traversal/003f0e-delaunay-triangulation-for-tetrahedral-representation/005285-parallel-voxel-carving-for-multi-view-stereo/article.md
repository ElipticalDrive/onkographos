# Parallel Voxel Carving for Multi-view Stereo

Also called: GPU-based Scalable Volumetric Reconstruction for Multi-view Stereo

## Overview
Parallel Voxel Carving is a scalable volumetric reconstruction algorithm for multi-view stereo that utilizes a GPU to simultaneously execute a large number of threads, each performing voxel carving to integrate depth maps with images from multiple views [S1, unofficial]. It solves the problem of reconstructing large-scale, high-resolution 3D scenes (particularly aerial and outdoor urban environments) by converting semi-dense correspondences into view-dependent depth maps and projecting them into a voxel grid [S1, unofficial]. Unlike direct mesh integration, which struggles with triangle intersections in parallel implementations, this method is inherently parallelizable [S1, unofficial]. It differs from its sibling [Local Convex Hull (LCH)](11862-local-convex-hull-lch.md) by operating on a volumetric grid with explicit photo-consistency checks rather than local surface approximations, and it builds upon the [Delaunay Triangulation for Tetrahedral Representation](9905-delaunay-triangulation-for-tetrahedral-representation.md) to generate the initial depth meshes [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
1.  A set of input images from multiple views.
2.  Camera poses (extrinsics and intrinsics) for each image.
3.  Semi-dense correspondences between image pairs [S1, unofficial].

**Outputs:**
1.  A set of "surface voxels" suitable for point-based rendering. Each surface voxel stores a weighted average plane and an optimally interpolated color [S1, unofficial].
2.  Alternatively, the full volumetric data (carved, surface, and inner uncarved voxels) [S1, unofficial].

### Data Structures

**Voxel Grid:**
*   The volume is partitioned into sub-volumes to fit GPU memory constraints.
*   Each sub-volume is a 3D grid of voxels.
*   Typical dimensions for terrain-aligned scenes: $8192 \times 512 \times 8192$ (x, y, z), where x and z are horizontal and y is vertical [S1, unofficial].
*   A single GPU kernel handles approximately $256^3$ voxels [S1, unofficial].

**Depth Map Structure:**
*   Stored per pixel in the image plane.
*   Contains:
    *   Depth value: Distance between the camera viewpoint and the view-dependent surface [S1, unofficial].
    *   Plane information: Normal vector of the surface at that pixel [S1, unofficial].
*   Generated from a depth mesh (see Depth Map Generation) [S1, unofficial].

**Surface Voxel Structure:**
*   Stores a weighted average plane among several view-dependent planes intersecting the voxel cube [S1, unofficial].
*   The voxel is shifted to a point on this weighted average plane for rendering [S1, unofficial].
*   Stores an optimally interpolated color from all visible images [S1, unofficial].

### Preprocessing

1.  **Camera Pose Estimation and Image Matching:**
    *   Perform dense correspondence using a gradient-based warping and coarse-to-fine hierarchical matching algorithm (e.g., Cluff et al.) [S1, unofficial].
    *   Extract matching points on or near edges using an edge detector [S1, unofficial].
    *   Compute 3D points from pairwise correspondences.
    *   Refine camera poses and 3D points via bundle adjustment [S1, unofficial].

2.  **Terrain Alignment (Optional but recommended for aerial/flat scenes):**
    *   Estimate a least-squares plane to align the 3D point cloud onto the x-z plane [S1, unofficial].
    *   Transform all 3D coordinates and camera projection matrices so that x and z are horizontal and y is vertical [S1, unofficial].
    *   This allows using a smaller range in the y-axis (e.g., 512 vs 8192), reducing voxel grid size and memory usage [S1, unofficial].

### Depth Map Generation

1.  **Mesh Generation:**
    *   Given semi-dense 2D correspondences and their corresponding 3D points, perform Delaunay triangulation on the 2D correspondences [S1, unofficial].
    *   Replace 2D vertices with their corresponding 3D points to create a view-dependent 3D surface mesh [S1, unofficial].

2.  **Normal Computation:**
    *   Compute each triangle's normal from its 3D vertex coordinates [S1, unofficial].
    *   Choose the sign of the normal such that the dot product with the viewing direction is negative (normal points towards the camera) [S1, unofficial].

3.  **Mesh Simplification (Optional):**
    *   If input correspondences are noisy, apply mesh simplification to merge triangles with similar normals [S1, unofficial].

4.  **Projection to Depth Map:**
    *   Project the depth mesh onto the image plane to create a dense depth map [S1, unofficial].
    *   Store depth values and plane normals at every pixel [S1, unofficial].

### Parallel Voxel Carving

**Parallelization Strategy:**
*   Partition the entire volume into sub-volumes [S1, unofficial].
*   Execute a parallel GPU kernel for each sub-volume [S1, unofficial].
*   The kernel uses $V_W \times V_D$ threads in parallel, where each thread performs $V_H$ voxel carving operations independently [S1, unofficial].
*   Typical configuration: $256^2$ threads on GPUs, each carving 256 voxels along the y-axis [S1, unofficial]. Carving along the y-axis balances workload for flat urban scenes [S1, unofficial].

**Carving Logic (Per Thread):**
For each voxel in the thread's assigned range:

1.  **Visibility Check:** Determine if the voxel is visible in each input image.
2.  **Projection:** Project the voxel center into the image plane of each visible view [S1, unofficial].
3.  **Photo-consistency Check:**
    *   Retrieve the depth value $d_{map}$ and normal $\mathbf{n}_{map}$ from the depth map at the projected pixel location [S1, unofficial].
    *   Retrieve the voxel's depth $d_{voxel}$ (distance from camera to voxel center) [S1, unofficial].
    *   Check if the voxel is photo-inconsistent. A voxel is carved away if it does not match the depth map/image data. Specifically, if the voxel's depth deviates significantly from the depth map's depth, or if the photo-consistency metric fails [S1, unofficial].
    *   *Note:* Incorrect view-dependent surfaces are carved away when voxel carving is performed with another viewpoint. Correct surfaces remain [S1, unofficial].
4.  **Classification:**
    *   **Carved:** Voxel is photo-inconsistent in at least one view.
    *   **Surface:** Voxel is photo-consistent in at least one view and on the boundary of the volume.
    *   **Inner (Uncarved):** Voxel is photo-consistent in all views and not on the boundary [S1, unofficial].

**Surface Voxel Refinement:**
*   For voxels classified as "Surface," compute a weighted average plane from all view-dependent planes intersecting the voxel cube [S1, unofficial].
*   Shift the voxel position to a point on this weighted average plane [S1, unofficial].
*   Interpolate the color from all visible images [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_voxel_carving(sub_volume, images, depth_maps, camera_poses):
    """
    Executes voxel carving for a sub-volume on the GPU.
    
    Args:
        sub_volume: 3D grid dimensions (Vx, Vy, Vz) for this sub-volume.
        images: List of input images.
        depth_maps: List of depth maps (depth values and normals) corresponding to images.
        camera_poses: List of camera poses (extrinsics and intrinsics).
        
    Returns:
        surface_voxels: List of surface voxels with position, normal, and color.
    """
    # Initialize output structures
    surface_voxels = []
    
    # Determine thread configuration
    # Example: 256^2 threads, each handling 256 voxels along Y
    threads_per_block = 256 * 256
    voxels_per_thread = 256
    
    # Launch GPU kernel
    # The kernel iterates over all voxels in the sub-volume
    # Each thread handles a contiguous segment of voxels along the Y-axis
    
    for x in range(sub_volume.x):
        for z in range(sub_volume.z):
            for y_start in range(0, sub_volume.y, voxels_per_thread):
                y_end = min(y_start + voxels_per_thread, sub_volume.y)
                
                # Process voxels for this thread
                for y in range(y_start, y_end):
                    voxel = Voxel(x, y, z)
                    is_surface = False
                    weighted_normal = Vector3(0, 0, 0)
                    weighted_color = Color(0, 0, 0)
                    weight_sum = 0
                    
                    for i, (image, depth_map, pose) in enumerate(zip(images, depth_maps, camera_poses)):
                        # Project voxel to image plane
                        pixel_uv = project_to_image(voxel.center, pose)
                        
                        # Check if pixel is within image bounds
                        if not is_within_bounds(pixel_uv, image.size):
                            continue
                            
                        # Get depth map data at pixel
                        depth_val = depth_map.get_depth(pixel_uv)
                        normal_map = depth_map.get_normal(pixel_uv)
                        
                        # Calculate distance from camera to voxel
                        dist_voxel = distance(voxel.center, pose.camera_position)
                        
                        # Photo-consistency check
                        # Simple check: depth difference threshold
                        depth_diff = abs(dist_voxel - depth_val)
                        
                        if depth_diff < THRESHOLD:
                            # Voxel is consistent with this view
                            is_surface = True
                            
                            # Accumulate weighted normal
                            # Weight could be based on inverse depth variance or confidence
                            w = 1.0 / (depth_diff + EPSILON)
                            weighted_normal += normal_map * w
                            weight_sum += w
                            
                            # Accumulate color
                            color = image.get_color(pixel_uv)
                            weighted_color += color * w
                            
                    if is_surface:
                        # Normalize weighted normal
                        if weight_sum > 0:
                            final_normal = normalize(weighted_normal / weight_sum)
                            final_color = weighted_color / weight_sum
                            
                            # Shift voxel to weighted average plane
                            # Plane equation: n . (p - p0) = 0
                            # We shift the voxel center to lie on this plane
                            # p_new = p_old - (n . (p_old - p0)) * n
                            # p0 is a point on the plane, e.g., the depth map point projected back
                            p0 = unproject_pixel(pixel_uv, depth_val, pose)
                            shift = dot(final_normal, voxel.center - p0)
                            shifted_position = voxel.center - shift * final_normal
                            
                            surface_voxels.append(SurfaceVoxel(
                                position=shifted_position,
                                normal=final_normal,
                                color=final_color
                            ))
                            
    return surface_voxels

def project_to_image(point, pose):
    """Project 3D point to 2D image coordinates."""
    # Transform point to camera coordinates
    cam_point = pose.extrinsic * point
    # Project using intrinsic matrix
    uv = pose.intrinsic * cam_point
    return uv[:2] / uv[2]

def distance(p1, p2):
    """Euclidean distance between two points."""
    return sqrt(sum((a - b)**2 for a, b in zip(p1, p2)))

def unproject_pixel(uv, depth, pose):
    """Unproject 2D pixel with depth to 3D point."""
    # Inverse projection
    cam_point = pose.intrinsic.inverse() * Vector3(uv[0], uv[1], 1) * depth
    # Transform to world coordinates
    return pose.extrinsic.inverse() * cam_point
```

### Parameters and Typical Values
*   **Voxel Grid Dimensions:** Configurable. Example: $8192 \times 512 \times 8192$ for terrain-aligned scenes [S1, unofficial].
*   **GPU Thread Configuration:** $256^2$ threads per kernel [S1, unofficial].
*   **Voxels per Thread:** 256 (along the y-axis) [S1, unofficial].
*   **Threshold:** Not given in the sources. [G] A typical threshold for depth difference might be a fraction of the voxel size or a fixed metric in image space.

### Edge Cases and Pitfalls
*   **Textureless Regions:** Dense correspondence algorithms struggle here, causing matching errors. Semi-dense correspondences are used to mitigate this [S1, unofficial].
*   **Occluded Regions:** Pixels in occluded regions cause matching errors. Semi-dense correspondences help mitigate negative influences from interpolation and smoothing [S1, unofficial].
*   **Camera Pose Errors:** Incorrect camera poses lead to poor reconstruction. The method assumes poses are estimated prior to reconstruction [S1, unofficial].
*   **GPU Memory Limitations:** A single kernel can handle only ~$256^3$ voxels. Larger volumes must be partitioned into sub-volumes [S1, unofficial].

## Subtopics

### ACMH-based Multi-View Stereo Fusion
A multi-view stereo scheme based on Asymmetric Checkerboard Propagation and Multi-hypothesis Joint View Selection (ACMH) [S2]. It uses a checkerboard propagation pattern for higher parallelization and an adaptively sampling scheme for efficiency and reliability [S2]. Implemented in HelixSurf, it redesigns I/O operations and implements the final fusion step via CUDA kernels to avoid the serial implementation and high I/O time of ordinary ACMH [S2]. Compared to COLMAP's inefficient interleaved row/column-wise propagation, ACMH offers higher parallelization [S2].

## Operating characteristics

**Time and Memory Complexity:**
*   **Time:** The algorithm is effectively parallelized, utilizing a large number of GPU threads. The complexity is roughly linear with the number of voxels and views, but the parallel execution significantly reduces wall-clock time [S1, unofficial].
*   **Memory:** Memory usage is dominated by the voxel grid and depth maps. The grid is partitioned into sub-volumes to fit GPU memory (e.g., $256^3$ voxels per kernel) [S1, unofficial].

**Measured Performance:**
*   Achieves high performance for large-scale reconstruction with synthetic and real urban scenes [S1, unofficial].
*   Specific timing numbers are not given in the sources [S1, unofficial].

**Scaling:**
*   Scalable for large-scale scene reconstruction in high-resolution voxel grids by utilizing streaming and parallel computation [S1, unofficial].
*   Partitioning the volume into sub-volumes allows handling volumes larger than GPU memory [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:**
    *   Suitable for large-scale outdoor/urban scenes [S1, unofficial].
    *   Outputs surface voxels with normals and connectivity, suitable for point-based rendering [S1, unofficial].
    *   More appropriate for parallel GPU code than direct mesh integration [S1, unofficial].
    *   Semi-dense correspondences are robust to textureless regions and occlusions [S1, unofficial].
*   **Limitations:**
    *   Requires accurate camera poses [S1, unofficial].
    *   Dependent on the quality of semi-dense correspondences [S1, unofficial].
    *   GPU memory constraints require volume partitioning [S1, unofficial].

**When to Use:**
*   Large-scale scene reconstruction in high-resolution voxel grids, specifically for aerial photographs of outdoor scenes and real urban/outdoor scenes [S1, unofficial].

**When Not to Use:**
*   Scenes with inaccurate camera poses [S1, unofficial].
*   Small-scale scenes where the overhead of volumetric processing is not justified [S1, unofficial].

## Background

**Origin:**
*   Proposed by researchers from Lawrence Livermore National Laboratory and the University of California, Davis [S1, unofficial].
*   Published in a paper titled "GPU-based Scalable Volumetric Reconstruction for Multi-view Stereo" [S1, unofficial].

**History and Development:**
*   The method builds on concepts from space carving [S1, unofficial].
*   It addresses the limitations of point cloud-based methods, which require separate surface reconstruction and discard normals and connectivity [S1, unofficial].
*   It integrates with existing multi-view stereo algorithms such as PMVS2 to fill holes in textureless regions [S1, unofficial].

**Usage:**
*   Used for large-scale scene reconstruction in high-resolution voxel grids [S1, unofficial].

## Sources

[S1] GPU-based Scalable Volumetric Reconstruction for Multi-view Stereo, https://digital.library.unt.edu/ark:/67531/metadc831231/?q=gpu volume rendering, fetched 2026-10-28 (unofficial)
[S2] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
