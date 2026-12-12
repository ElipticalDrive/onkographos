# Volumetric Representation via Depth Map Registration

Also called: Sparse Multi-View Volumetric Representation, Sparse Non-Lambertian Multi-view Volume Construction, Volume Initialization

## Overview
This method constructs a 3D volumetric representation from a sparse set of calibrated multi-view images by registering estimated depth maps into a voxel grid [S1, S2]. It specifically addresses non-Lambertian scenes by using individual minimum cost per view for depth estimation rather than a global threshold, and represents scene geometry as a sparse voxel cloud where voxel values indicate the number of views mapping to that location [S1, S2]. It distinguishes itself from static voxelization methods by incorporating an iterative refinement stage that cleans scattering voxels and smooths sharp corners to increase coding gain for virtual view synthesis [S1, S2].

## How it works
**Inputs:**
* A set of $N$ calibrated reference views (images and camera parameters) [S2].
* For each reference view, an initial estimated depth map [S1].

**Outputs:**
* A sparse 3D voxel grid representing the scene geometry [S1, S2].
* Color values for each active voxel.

**Data Structures:**
* **Voxel Grid:** A 3D array or sparse hash map indexed by $(i, j, k)$ [S1, S2].
* **Voxel Value ($\delta_{ijk}$):** An integer counter representing the number of views mapping to the voxel [S2].
    * $\delta_{ijk} = n$ if a depth is registered to voxel $(i, j, k)$, where $n \in \{1, 2, ..., N\}$ is the count of views [S2].
    * $\delta_{ijk} = 0$ otherwise [S1, S2].
* **Depth Cluster:** For each pixel in a reference view, a list of depth values $(d_k)$ and their corresponding voxel weights $(\delta_k)$ from the front surface cluster [S2].

**Algorithm Steps:**

1. **Volume Initialization (Registration):** For each reference view, register the estimated depth map into the 3D volume [S1]. For every voxel $(i, j, k)$, increment the counter $\delta_{ijk}$ if the depth map projects to that voxel [S2]. If no depth maps to the voxel, $\delta_{ijk} = 0$ [S1, S2].

2. **Isolated Voxel Removal:** Detect voxels with no neighbors (isolated voxels) [S2]. These are likely errors and are removed from the volume [S1, S2].

3. **Back-Projection and Depth Refinement:** Project the current volume back to the reference view geometry to build new depth maps [S2].
    * If multiple depth values exist for a pixel, consider only the **front cluster** of depths [S1, S2].
    * Calculate the proper depth value $d$ for the pixel using the weighted average formula [S1, S2]:
      $$ d = \begin{cases} d_n & \text{if only one depth has } \delta_n = \max(\delta) \\ \frac{\sum_{k=1}^{K} \delta_k d_k}{\sum_{k=1}^{K} \delta_k} & \text{otherwise} \end{cases} $$
      Where $K$ is the number of depth values in the front cluster, $d_k$ is the depth value, and $\delta_k$ is the voxel weight [S1]. The depth value from the voxel with the maximum $\delta$ is selected if unique; otherwise, a weighted average is used [S1, S2].

4. **Volume Reconstruction and Interpolation:** Reconstruct the volume using the refined depth maps [S1]. Interpolate voxels to connect the surface of the volume among near voxels, addressing resolution differences between reference views [S1, S2].

5. **Iterative Volume Refinement:**
    * **Temporary Coloring:** Assign temporary colors to voxels by taking the median of color values from all visible views [S2].
    * **Error Calculation:** Iterate through reference views (e.g., left to right) [S2]. For each view, calculate the Mean Square Error (MSE) between the reconstructed view and the original reference image [S2]. Use a window-based computation (e.g., $3 \times 3$ pixels) to handle calibration imperfections and unequal resolutions [S2].
    * **Voxel Update:**
        * If MSE > threshold: Remove the old depth and its associated voxel [S2].
        * Investigate a new depth derived from neighboring pixels (smooth surface assumption) [S2].
        * If the new depth satisfies color constraints for all visible views, generate the new associated voxel [S2].
    * **Re-evaluation:** If voxels are removed or generated, iteratively reconstruct images because voxel position changes affect visibility (invisible to visible or vice versa) [S2].

6. **Color Selection (Post-Processing):** For each voxel, determine the final color $C$ based on visible views [S2]. For two views 1 and 2, blend colors $C_1$ and $C_2$ [S2]:
    $$ C = \begin{cases} \frac{a_1 C_2 + a_2 C_1}{a_1 + a_2} & \text{if condition is true} \\ C_1 & \text{otherwise} \end{cases} $$
    Where $C_1, C_2$ are intensity (Y) or color (U,V) components, and $a_1, a_2$ are angles between the voxel $x$ and points on lines $L_1, L_2$ respectively [S2].
    * **Blur Handling:** If the difference between $C_1$ and $C_2$ exceeds a threshold, the color is placed in a "blur group." To preserve sharpness, the color $C_{old}$ is replaced by the color of a neighboring voxel with the closest value that is in a "clear group" [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_map_registration_volume(initial_depth_maps, camera_params, image_width, image_height, threshold, max_iterations):
    """
    Constructs a volumetric representation from multi-view depth maps.
    """
    num_views = len(initial_depth_maps)
    voxel_grid = {}  # Key: (i, j, k), Value: delta (int)
    
    # Step 1: Volume Initialization
    for view_idx in range(num_views):
        depth_map = initial_depth_maps[view_idx]
        cam = camera_params[view_idx]
        for y in range(image_height):
            for x in range(image_width):
                d = depth_map[y][x]
                if d > 0:
                    voxel_coords = project_to_voxel(x, y, d, cam)
                    voxel_grid[voxel_coords] = voxel_grid.get(voxel_coords, 0) + 1

    # Step 2: Isolated Voxel Removal
    voxel_grid = remove_isolated_voxels(voxel_grid)

    # Step 3: Back-Projection and Depth Refinement
    refined_depth_maps = []
    for view_idx in range(num_views):
        cam = camera_params[view_idx]
        new_depth_map = [[0.0] * image_width for _ in range(image_height)]
        for y in range(image_height):
            for x in range(image_width):
                depth_cluster = get_depth_cluster_from_volume(voxel_grid, x, y, cam)
                if not depth_cluster:
                    continue
                max_delta = max(item.delta for item in depth_cluster)
                max_delta_items = [item for item in depth_cluster if item.delta == max_delta]
                if len(max_delta_items) == 1:
                    d = max_delta_items[0].depth
                else:
                    numerator = sum(item.delta * item.depth for item in depth_cluster)
                    denominator = sum(item.delta for item in depth_cluster)
                    d = numerator / denominator if denominator != 0 else 0.0
                new_depth_map[y][x] = d
        refined_depth_maps.append(new_depth_map)

    # Step 4: Volume Reconstruction and Interpolation
    voxel_grid = {}
    for view_idx in range(num_views):
        depth_map = refined_depth_maps[view_idx]
        cam = camera_params[view_idx]
        for y in range(image_height):
            for x in range(image_width):
                d = depth_map[y][x]
                if d > 0:
                    voxel_coords = project_to_voxel(x, y, d, cam)
                    voxel_grid[voxel_coords] = voxel_grid.get(voxel_coords, 0) + 1
    # Interpolation step to connect near voxels [S1]
    voxel_grid = interpolate_voxels(voxel_grid)

    # Step 5: Iterative Volume Refinement
    voxel_colors = assign_temporary_median_colors(voxel_grid, camera_params, image_width, image_height)
    
    for iteration in range(max_iterations):
        changed = False
        for view_idx in range(num_views):
            cam = camera_params[view_idx]
            original_view = get_original_image(view_idx)
            reconstructed_view = render_volume(voxel_grid, voxel_colors, cam, image_width, image_height)
            mse = calculate_windowed_mse(reconstructed_view, original_view, image_width, image_height, window_size=3)
            if mse > threshold:
                remove_voxel_at_error_location(voxel_grid, voxel_colors, view_idx, cam)
                changed = True
                new_depth = estimate_smooth_depth_from_neighbors(view_idx, cam)
                if satisfies_color_constraints(new_depth, voxel_grid, camera_params):
                    add_new_voxel(voxel_grid, voxel_colors, new_depth, view_idx, cam)
                    changed = True
        if not changed:
            break

    # Step 6: Color Selection
    voxel_colors = select_final_colors(voxel_grid, camera_params, image_width, image_height)
    return voxel_grid, voxel_colors

def project_to_voxel(x, y, depth, cam):
    # Standard perspective projection: unproject pixel to 3D ray, intersect with voxel grid bounds
    # Returns integer voxel indices (i, j, k) [G]
    pass

def remove_isolated_voxels(voxel_grid):
    isolated = [v for v in voxel_grid if all(voxel_grid.get((v[0]+dx, v[1]+dy, v[2]+dz), 0) == 0 for dx in [-1,0,1] for dy in [-1,0,1] for dz in [-1,0,1] if (dx,dy,dz) != (0,0,0))]
    for v in isolated:
        del voxel_grid[v]
    return voxel_grid

def get_depth_cluster_from_volume(voxel_grid, x, y, cam):
    # Cast ray from camera through pixel (x,y), collect all intersected voxels with their delta weights and depths [G]
    pass

def interpolate_voxels(voxel_grid):
    # Connects near voxels to fill gaps; exact interpolation method not specified in sources [G]
    return voxel_grid

def assign_temporary_median_colors(voxel_grid, camera_params, w, h):
    colors = {}
    for v in voxel_grid:
        visible = get_visible_views(v, camera_params)
        if visible:
            colors[v] = median([get_color(view, v) for view in visible])
    return colors

def get_visible_views(voxel, camera_params):
    # Returns list of cameras where voxel is visible
    pass # Standard visibility test [G]

def get_color(view, voxel):
    # Returns color component from view at voxel projection
    pass # Standard sampling [G]

def calculate_windowed_mse(rec, orig, w, h, window_size):
    total = 0
    count = 0
    for y in range(window_size, h - window_size):
        for x in range(window_size, w - window_size):
            total += sum((rec[y+dy][x+dx] - orig[y+dy][x+dx])**2 for dy in range(-window_size, window_size+1) for dx in range(-window_size, window_size+1))
            count += 1
    return total / count if count > 0 else 0.0

def remove_voxel_at_error_location(voxel_grid, colors, view_idx, cam):
    # Removes voxel corresponding to max error in reconstructed view
    pass # Implementation detail [G]

def estimate_smooth_depth_from_neighbors(view_idx, cam):
    # Derives new depth from neighboring pixels assuming smooth surface [S2]
    pass # Implementation detail [G]

def satisfies_color_constraints(new_depth, voxel_grid, camera_params):
    # Checks if new depth meets color constraints for all visible views [S2]
    pass # Implementation detail [G]

def add_new_voxel(voxel_grid, colors, new_depth, view_idx, cam):
    # Generates new voxel for new depth
    pass # Implementation detail [G]

def select_final_colors(voxel_grid, camera_params, w, h):
    colors = {}
    for v in voxel_grid:
        visible = get_visible_views(v, camera_params)
        if len(visible) < 2:
            colors[v] = get_median_color(visible)
            continue
        c1, c2 = get_colors_from_views(visible[0], visible[1], v)
        a1, a2 = get_angles(v, visible[0], visible[1])
        if abs(c1 - c2) > blur_threshold:
            colors[v] = find_closest_clear_neighbor_color(v, c1, c2)
        else:
            colors[v] = (a1 * c2 + a2 * c1) / (a1 + a2)
    return colors

def get_colors_from_views(view1, view2, voxel):
    # Returns intensity or color components C1, C2 [S2]
    pass # Standard sampling [G]

def get_angles(voxel, view1, view2):
    # Calculates angles a1, a2 between voxel and points on lines L1, L2 [S2]
    pass # Standard geometry [G]

def find_closest_clear_neighbor_color(voxel, c1, c2):
    # Finds neighbor in clear group with closest color [S2]
    pass # Implementation detail [G]
```

## Subtopics

### [Iterative Volume Refinement](6473-iterative-volume-refinement.md)
Iterative Volume Refinement is a post-initialization algorithm that cleans and smooths a sparse voxel cloud generated from multi-view depth maps by removing scattering voxels and smoothing sharp corners to increase coding gain. It distinguishes itself from static voxelization by dynamically regenerating voxels based on a smooth surface assumption and iteratively re-evaluating visibility, ensuring the final volume accurately represents the real scene for virtual view synthesis.

## Operating characteristics
* **Strengths:** Handles non-Lambertian reflections better than global threshold methods by using individual minimum cost per view [S1]. The iterative refinement reduces sharp corners and scattering noise, improving coding gain for compression [S1, S2].
* **Limitations:** The average color method may cause object blur if color components differ significantly between views [S2]. Imperfect camera calibration and unequal resolutions can lead to displaced pixels, requiring window-based error calculation [S2]. The iterative refinement step is computationally expensive as it requires full volume rendering and MSE calculation for each view in each iteration [S2].
* **When to use:** Sparse multi-view scenes where virtual view synthesis is the goal, and non-Lambertian effects are present [S1, S2].
* **When not to use:** Dense scenes requiring high-fidelity geometric accuracy without iterative smoothing, or real-time applications where the iterative refinement cost is prohibitive.

## Background
The method was proposed by N. Anantrasirichai, C. Nishan Canagarajah, David W. Redmill, and David R. Bull from the University of Bristol [S1, S2]. It was introduced in 2006 for volumetric representation of sparse multi-views of non-Lambertian scenes [S2]. The work builds on the principle that depth registration methods provide a good representation for natural scenery [S1]. It is used in the context of 3D visual environments, image synthesis, and volumetric compression for realistic view synthesis applications [S1, S2].

## Sources
[S1] Colour volumetric compression for realistic view synthesis applications, https://doi.org/10.1007/s11042-010-0484-4, fetched 2026-10-26
[S2] Volumetric Representation for Sparse Multi-Views, https://doi.org/10.1109/icip.2006.312545, fetched 2026-10-26
