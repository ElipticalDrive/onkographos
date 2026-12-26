# Voxel-Based Virtual Object Relighting

Also called: Image-based hybrid global illumination, Voxel-based approach for virtual objects relighting

## Overview
Voxel-Based Virtual Object Relighting is an image-based method for inserting virtual objects into real environments and estimating light transport between real and virtual parts without manual geometric modeling [S1, unofficial]. It extracts data from multiple 2.5D high dynamic range (HDR) captures stored in a voxel grid to determine light interactions [S1, unofficial]. Unlike existing methods, it requires no offline computation, geometric modeling of the scene, light probes, or hemispherical cameras [S1, unofficial].

## How it works
**Inputs:**
*   A set of registered HDR-Z images (HDR color + depth) of the real scene [S1, unofficial].
*   Camera intrinsic and extrinsic parameters [S1, unofficial].
*   Virtual object geometry (mesh) [S1, unofficial].
*   A fixed radiance threshold for segmentation [S1, unofficial].
*   Voxel grid resolution (typically $64 \times 64 \times 64$) [S1, unofficial].

**Outputs:**
*   An augmented image containing the virtual object, its shadows, and the modified lighting of the real environment [S1, unofficial].

**Data Structures:**
1.  **Voxel Grid:** A regular 3D grid of size $N \times N \times N$ (default $N=64$) [S1, unofficial]. Each voxel stores:
    *   `radiance`: Mean radiance of backprojected pixels [S1, unofficial].
    *   `is_environment`: Boolean flag indicating if the voxel contains real scene geometry [S1, unofficial].
    *   `is_virtual`: Boolean flag indicating if the voxel contains virtual object geometry [S1, unofficial].
    *   `light_intensity`: Accumulated light intensity from traced rays [S1, unofficial].
    *   `is_shadowed`: Boolean flag indicating if the environment voxel is occluded by the virtual object [S1, unofficial].
    *   *Note:* The sources state that "Major part of the voxels contain data about the scene, so we do not need to deal with sparse matrix or compression schemes" [S1, unofficial].
2.  **Ray List:** A list of rays attached to the scene, where each ray contains:
    *   `origin`: 3D point in voxel space (from backprojection) [S1, unofficial].
    *   `direction`: Vector pointing towards the camera [S1, unofficial].
    *   `intensity`: Radiance value of the source pixel [S1, unofficial].
3.  **Ambient Energy:** A scalar value representing averaged low-radiance pixel values [S1, unofficial].

**Steps:**

1.  **Input Data Preparation:**
    Acquire HDR-Z images using a calibrated Time of Flight (TOF) camera (e.g., Mesa SR4000) for depth and a coupled webcam (e.g., Logitech Pro 9000) for color [S1, unofficial]. Combine multiple LDR exposures with varying shutter times to create HDR images [S1, unofficial]. Register cameras using fiducial patterns to ensure rigid localization [S1, unofficial]. Median filter depth maps to eliminate pixels with low confidence scores [S1, unofficial].

2.  **Geometry and Light Sampling (Backprojection):**
    For each HDR-Z image, backproject all pixels into the regular voxel grid in the scene reference frame using the inverse of intrinsic and extrinsic parameter matrices [S1, unofficial]. If multiple pixels reproject into the same voxel, store the mean value of their radiance in that voxel [S1, unofficial]. Repeat for all input images to create a voxelized surface of observed objects [S1, unofficial]. Mark these voxels as `is_environment = true` [S1, unofficial].

3.  **Light Sampling (Ray Generation):**
    Segment the HDR input image using a fixed threshold applied uniformly to all images in the set [S1, unofficial]. Separate pixels into two groups:
    *   **High radiance:** Pixels with radiance above the threshold [S1, unofficial].
    *   **Low radiance:** Pixels with radiance below the threshold [S1, unofficial].

4.  **Ray Creation:**
    For each high radiance pixel:
    *   Calculate the visible 3D point by backprojecting the pixel using its depth value [S1, unofficial].
    *   Create a ray in voxel grid space starting at this 3D point and pointing towards the camera [S1, unofficial].
    *   Store the pixel's radiance as the ray's `intensity` value [S1, unofficial].
    Gather all such rays into the scene-attached ray list [S1, unofficial].

5.  **Ambient Estimation:**
    Average the radiances of all low radiance pixels across all images in the set [S1, unofficial]. This computed value represents the ambient energy not represented by any specific ray [S1, unofficial].

6.  **Virtual Object Insertion:**
    Insert the virtual object geometry into the voxel space [S1, unofficial]. Voxelize the virtual mesh, marking intersected voxels as `is_virtual = true` [S1, unofficial].
    For each ray in the ray list:
    *   Trace the ray into the voxel space using a voxel traversal method [S1, unofficial].
    *   If the ray intersects virtual geometry:
        *   Store the first virtual voxel intersected [S1, unofficial].
        *   Shade this voxel using the ray's `intensity` [S1, unofficial].
        *   Store the first environment voxel intersected by the ray *after* the virtual object (or note that the ray's energy does not reach it) [S1, unofficial]. *Note: The text states "store the first environment voxel intersecting the ray, as the energy of the intersected ray do not reach it anymore," implying the environment voxel is occluded or shadowed by the virtual object.* [S1, unofficial].

7.  **Rendering Augmented Images:**
    Compute two images:
    *   **Primal Image:** Render only the virtual objects [S1, unofficial]. Set vertex colors using the lighting information (stored in voxels) and normals of the corresponding voxels [S1, unofficial].
    *   **Light Difference Coefficients:** Backproject voxel coefficients (representing light occlusion/modification) to the image plane [S1, unofficial]. Multiply these coefficients with the original input image to get the environment influenced by the virtual object [S1, unofficial].
    Combine both images using their depth maps to form the final augmented image [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_based_virtual_object_relighting(hdr_z_images, camera_params, virtual_mesh, voxel_size=64, threshold=0.5, input_image=None):
    """
    hdr_z_images: List of tuples (hdr_color, depth_map, extrinsic_matrix, intrinsic_matrix)
    camera_params: List of (extrinsic, intrinsic) pairs for each image
    virtual_mesh: 3D mesh of the virtual object
    voxel_size: Resolution N (grid is N x N x N)
    threshold: Fixed radiance threshold for segmentation
    input_image: The original HDR image to be augmented (for rendering step)
    """
    
    # Data structures
    # voxel_grid[vx][vy][vz] = {'radiance': float, 'count': int, 'is_environment': bool, 'is_virtual': bool, 'light_intensity': float, 'is_shadowed': bool, 'world_pos': [float, float, float]}
    voxel_grid = [[[[{'radiance': 0.0, 'count': 0, 'is_environment': False, 'is_virtual': False, 'light_intensity': 0.0, 'is_shadowed': False, 'world_pos': [0.0, 0.0, 0.0]} 
                    for _ in range(voxel_size)] for _ in range(voxel_size)] for _ in range(voxel_size)]]
    ray_list = []
    ambient_sum = 0.0
    ambient_count = 0
    
    # Initialize voxel world positions
    for vx in range(voxel_size):
        for vy in range(voxel_size):
            for vz in range(voxel_size):
                voxel_grid[vx][vy][vz]['world_pos'] = [vx / voxel_size, vy / voxel_size, vz / voxel_size]

    # Step 1 & 2: Backprojection of Geometry
    for hdr_color, depth_map, extrinsic, intrinsic in hdr_z_images:
        # Median filter depth map to remove low confidence pixels [S1, unofficial]
        depth_map = median_filter_3x3(depth_map)
        h, w = len(depth_map), len(depth_map[0])
        for y in range(h):
            for x in range(w):
                depth = depth_map[y][x]
                if depth > 0:
                    # Backproject to 3D in camera space
                    point_cam = unproject_pixel(x, y, depth, intrinsic)
                    # Transform to scene reference frame
                    point_scene = transform_point(point_cam, extrinsic)
                    # Map to voxel coordinates
                    vx, vy, vz = world_to_voxel(point_scene, voxel_size)
                    if 0 <= vx < voxel_size and 0 <= vy < voxel_size and 0 <= vz < voxel_size:
                        radiance = get_luminance(hdr_color[y][x])
                        voxel = voxel_grid[vx][vy][vz]
                        # Store mean radiance if multiple pixels map to same voxel [S1, unofficial]
                        voxel['radiance'] = (voxel['radiance'] * voxel['count'] + radiance) / (voxel['count'] + 1)
                        voxel['count'] += 1
                        voxel['is_environment'] = True

    # Step 3 & 4: Ray Generation
    for hdr_color, depth_map, extrinsic, intrinsic in hdr_z_images:
        h, w = len(depth_map), len(depth_map[0])
        for y in range(h):
            for x in range(w):
                depth = depth_map[y][x]
                if depth > 0:
                    point_cam = unproject_pixel(x, y, depth, intrinsic)
                    point_scene = transform_point(point_cam, extrinsic)
                    radiance = get_luminance(hdr_color[y][x])
                    if radiance > threshold:
                        # Compute camera origin from extrinsic matrix [G]
                        camera_origin = get_camera_origin(extrinsic)
                        # Create ray from 3D point towards camera [S1, unofficial]
                        direction = normalize(camera_origin - point_scene)
                        ray_list.append({'origin': point_scene, 'direction': direction, 'intensity': radiance})
                    else:
                        # Accumulate for ambient estimation [S1, unofficial]
                        ambient_sum += radiance
                        ambient_count += 1

    # Step 5: Ambient Estimation
    ambient_energy = ambient_sum / ambient_count if ambient_count > 0 else 0.0

    # Step 6: Virtual Object Insertion & Ray Tracing
    # Voxelize the virtual mesh into the grid [S1, unofficial]
    for vx in range(voxel_size):
        for vy in range(voxel_size):
            for vz in range(voxel_size):
                voxel = voxel_grid[vx][vy][vz]
                if point_in_mesh(voxel['world_pos'], virtual_mesh):
                    voxel['is_virtual'] = True
                    
    # Trace rays and update lighting [S1, unofficial]
    for ray in ray_list:
        hit_virtual = False
        hit_env_after_virtual = False
        first_env_voxel = None
        
        # Voxel traversal (DDA) [S1, unofficial]
        current_voxel = voxel_at(ray['origin'])
        step = voxel_step(ray['direction'])
        
        while not out_of_bounds(current_voxel, voxel_size):
            v = voxel_grid[current_voxel[0]][current_voxel[1]][current_voxel[2]]
            if v['is_virtual'] and not hit_virtual:
                hit_virtual = True
                # Shade virtual voxel with ray intensity [S1, unofficial]
                v['light_intensity'] = ray['intensity']
            elif v['is_environment'] and hit_virtual and not hit_env_after_virtual:
                # Store first environment voxel after virtual hit [S1, unofficial]
                # Energy does not reach it, so it is shadowed
                first_env_voxel = current_voxel
                v['is_shadowed'] = True
                break # Store first environment voxel intersected
            
            current_voxel = next_voxel(current_voxel, step)

    # Step 7: Rendering
    # Primal Image: Render virtual objects using voxel lighting [S1, unofficial]
    primal_image = render_mesh_with_voxel_lighting(virtual_mesh, voxel_grid)
    
    # Light Difference Coefficients: Backproject voxel modifications [S1, unofficial]
    light_diff_image = backproject_shadowed_voxels(voxel_grid, camera_params)
    
    # Combine with original image using depth maps [S1, unofficial]
    final_image = combine_with_depth(primal_image, light_diff_image, input_image)
    
    return final_image

# Helper functions (standard operations)
def median_filter_3x3(img):
    h, w = len(img), len(img[0])
    out = [[0.0]*w for _ in range(h)]
    for y in range(1, h-1):
        for x in range(1, w-1):
            out[y][x] = sorted([img[y-1][x-1], img[y-1][x], img[y-1][x+1],
                                img[y][x-1], img[y][x], img[y][x+1],
                                img[y+1][x-1], img[y+1][x], img[y+1][x+1]])[4]
    return out

def unproject_pixel(u, v, depth, intrinsic):
    x = (u - intrinsic[0][2]) * depth / intrinsic[0][0]
    y = (v - intrinsic[1][2]) * depth / intrinsic[1][1]
    return [x, y, depth, 1.0]

def transform_point(point, extrinsic):
    # 4x4 matrix multiplication
    return [sum(extrinsic[i][j]*point[j] for j in range(4)) for i in range(4)]

def world_to_voxel(point, voxel_size):
    # Assuming scene bounds are normalized to [0, 1] or known world units
    return [int(p * voxel_size) for p in point[:3]]

def get_luminance(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

def normalize(v):
    norm = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/norm, v[1]/norm, v[2]/norm]

def get_camera_origin(extrinsic):
    # Camera origin is the inverse of the extrinsic matrix applied to origin [G]
    # Simplified: extrinsic[3][:3] often holds translation, or we invert the 4x4 matrix.
    # For this implementation, we assume extrinsic[3][:3] gives the camera position in world space.
    return extrinsic[3][:3]

def point_in_mesh(point, mesh):
    # Standard raycasting or bounding volume check
    return mesh.contains_point(point)

def voxel_at(point):
    return [int(p * voxel_size) for p in point[:3]]

def voxel_step(direction):
    return [1 if d > 0 else -1 if d < 0 else 0 for d in direction]

def out_of_bounds(voxel, voxel_size):
    return not (0 <= voxel[0] < voxel_size and 0 <= voxel[1] < voxel_size and 0 <= voxel[2] < voxel_size)

def next_voxel(current, step):
    return [current[i] + step[i] for i in range(3)]

def render_mesh_with_voxel_lighting(mesh, voxel_grid):
    # Standard rasterization with vertex colors from voxel light_intensity and normals
    pass

def backproject_shadowed_voxels(voxel_grid, camera_params):
    # Project shadowed voxel centers to image plane to form coefficient map
    pass

def combine_with_depth(primal, diff, original):
    # Alpha/depth blending of primal and diff over original
    pass
```

**Parameters:**
*   **Voxel Grid Resolution:** $64 \times 64 \times 64$ [S1, unofficial].
*   **Radiance Threshold:** Fixed value applied to all images for segmentation [S1, unofficial]. Exact value not specified, but must be consistent across the image set [S1, unofficial].
*   **Assumptions:**
    *   Light sources must be visible during acquisition [S1, unofficial].
    *   Only Lambertian virtual objects and point sources are handled [S1, unofficial].
    *   Inter-reflections and color bleeding are not taken into account [S1, unofficial].
    *   A small number of light samples are enough for plausible lighting [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** The voxel approximation causes a lack of precision and square shadows in rendered results [S1, unofficial]. This can be corrected with a 3D smoothing function [S1, unofficial].
*   **Noise:** Depth maps may contain low-confidence pixels. Median filtering is required to eliminate these [S1, unofficial].
*   **Threshold Consistency:** The same threshold must be used for all images in the set to ensure coherent classification [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of rays traced and the voxel grid size [S1, unofficial]. Tracing and updating rays takes 220ms for 120,476 rays in a $64^3$ grid on a 2.83 GHz Core 2 quad PC with nVidia Geforce 9600 GT [S1, unofficial].
*   **Memory Complexity:** Uses a regular voxel grid [S1, unofficial]. Since "Major part of the voxels contain data about the scene," sparse matrix or compression schemes are not needed [S1, unofficial]. Memory usage is proportional to $N^3$ where $N$ is the voxel resolution [S1, unofficial].
*   **Performance:**
    *   Image acquisition: ~300ms [S1, unofficial].
    *   Constructing/updating grid: 40ms [S1, unofficial].
    *   Tracing/updating rays: 220ms (for all rays) [S1, unofficial].
    *   Cleaning noisy voxels: 20ms [S1, unofficial].
    *   Rendering final image: 120ms [S1, unofficial].
    *   Total processing time per frame is approximately 480ms on the specified hardware [S1, unofficial].
*   **Strengths:**
    *   No offline computation or geometric modeling of the scene required [S1, unofficial].
    *   No light probes or hemispherical cameras needed [S1, unofficial].
    *   Automatically deals with long and near field illumination and occlusions between real and virtual parts [S1, unofficial].
    *   Seamless insertion of virtual objects [S1, unofficial].
*   **Limitations:**
    *   Square shadows due to voxel approximation [S1, unofficial].
    *   Limited to Lambertian objects and point sources [S1, unofficial].
    *   No inter-reflections or color bleeding [S1, unofficial].
    *   Requires visible light sources during acquisition [S1, unofficial].
    *   Output resolution may be low, leading to blurriness [S1, unofficial].

## Background
*   **Origin:** The method was presented by François Fouquet, Jean-Philippe Farrugia, and Sylvain Brandel from Université de Lyon, CNRS, Université Lyon 1, LIRIS in 2011 [S1, unofficial].
*   **Paper:** "A Voxel-Based Approach for Virtual Objects Relighting" published in Computer Graphics International 2011 [S1, unofficial].
*   **History:** The work proposes an intermediate approach between rendering and image-based techniques, similar to global illumination acceleration methods [S1, unofficial]. It aims to automatically insert virtual objects into acquired views of real scenes [S1, unofficial].
*   **Usage:** Demonstrated by inserting a virtual David statue into a classroom scene and a virtual object into a virtual museum room [S1, unofficial].

## Sources
[S1] A Voxel-Based Approach for Virtual Objects Relighting, https://hal.science/hal-00655769v1, fetched 2026-10-26 (unofficial)
