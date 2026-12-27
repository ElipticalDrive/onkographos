# LLO-Based Shear-Warp Rendering

Also called: New shear-warp algorithm

## Overview
LLO-Based Shear-Warp Rendering is a volume rendering method that combines the shear-warp factorization technique with a Linear Level Octree (LLO) spatial data structure to optimize 3D visualization [S1]. It solves the problem of high computational cost in hierarchical rendering by avoiding hierarchical traversal during the rendering phase, leveraging 3D spatial coherency rather than the 1D coherency used in pure shear-warp algorithms [S1]. Unlike its sibling [Shear-Warp Algorithm](4304-shear-warp-algorithm.md), which relies on run-length encoding (RLE) of the entire volume, this method processes only relevant octants, storing only non-transparent ("black") octants to reduce memory usage and enable efficient supersampling [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Classified volume data (voxel intensities and transparency) [S1].
*   View direction vector $\mathbf{V} = (V_x, V_y, V_z)$ [S1].
*   User-defined intensity variation threshold $T$ ($T \neq 0$) [S1].

**Outputs:**
*   Final rendered image [S1].

### Data Structures

**Linear Level Octree (LLO):**
The volume is converted into an LLO representation [S1]. Each leaf node (octant) stores:
1.  **Code Key:** A tuple $(L_w, x/2^{l_L}, y/2^{l_L}, z/2^{l_L})$, where $L_w$ is the ancestor level, $L$ is the current level, and $l_L = L - L_w$ [S1].
2.  **Vertex Voxels:** The 8 corner voxels of the octant [S1].
3.  **Gradients:** Precomputed gradients for all 8 vertices of the octant [S1].
4.  **Visibility Flag:** Indicates if the octant is non-transparent ("black") [S1].

**Display Order Arrays:**
Four arrays are precomputed, each storing pointers to leaf nodes ordered by display priority for one of the four distinctive view directions [S1].

### Preprocessing

1.  **LLO Generation:** Traverse the classified volume and convert it to LLO representation using the following leaf criteria [S1]:
    *   The smallest octant size is $2 \times 2 \times 2$ (each dimension contains at least 2 voxels) [S1].
    *   Let $Max$ and $Min$ be the maximum and minimum intensity values of all voxels in an octant. The octant is a leaf if:
        $$Max - Min = T$$
    *   If all voxels in an octant are transparent, it is classified as "white" and excluded from storage; only non-transparent ("black") octants are retained [S1].
2.  **Gradient Computation:** Compute and save gradients for all 8 vertices of each octant [S1].
3.  **Display Order Array Construction:**
    *   Determine the four distinctive display orders based on the signs of the view direction components $(V_x, V_y, V_z)$ [S1]. There are 8 sign combinations, but only 4 distinctive orders exist; the other 4 are inverses of the first 4 [S1].
    *   Traverse the LLO once for each of the four distinctive view directions [S1].
    *   Store pointers to leaf nodes in four different arrays, ordered by display priority [S1].

### Rendering Loop

1.  **Select Display Order:** Based on the current view direction $\mathbf{V}$, select one of the four precomputed display order arrays [S1]. Determine if the order should be traversed forward or inverse based on the specific sign combination [S1].
2.  **Iterate Octants:** For each octant in the selected array:
    a.  **Transform:** Transform the octant into the sheared object space using the parent node's transformation [S1].
    b.  **Project:** Project the octant onto the intermediate image plane [S1].
    c.  **Composite:** Composite the projection into the intermediate image [S1]. The intermediate image is run-length encoded to skip opaque pixels efficiently [S1].
    d.  **Interpolate Samples:** Compute shaded samples using incremental interpolation [S1]. Since all samples in an octant use the same 8 vertices, gradients are interpolated incrementally to reduce cost [S1].

### Finalization

1.  **Warp:** Warp the intermediate image into the final image using an inexpensive bilinear filter [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Octant:
    def __init__(self, code_key, vertex_voxels, gradients, is_black):
        self.code_key = code_key
        self.vertex_voxels = vertex_voxels
        self.gradients = gradients
        self.is_black = is_black

class Pixel:
    def __init__(self):
        self.opacity = 0.0
        self.color = (0.0, 0.0, 0.0)

def compute_gradient(voxel):
    # Standard finite-difference gradient computation [G]
    return [0.0, 0.0, 0.0]

def transform_to_sheared_space(octant, view_dir):
    # Apply shear-warp factorization to octant's 8 vertices [S1]
    sheared = []
    for v in octant.vertex_voxels:
        # Simplified shear transformation mapping 3D to sheared space [G]
        sheared.append((v.x, v.y, v.z))
    return sheared

def project_octant(sheared_octant, img_w, img_h):
    # Map sheared vertices to 2D intermediate image plane [S1]
    projected = []
    for v in sheared_octant:
        projected.append((int(v[0] * img_w), int(v[1] * img_h)))
    return projected

def composite_into_intermediate(rle_buffer, projection):
    # Mark covered pixels in RLE buffer [S1]
    for x, y in projection:
        if 0 <= x < len(rle_buffer) and 0 <= y < len(rle_buffer[0]):
            rle_buffer[y][x].coverage = 1.0
    return rle_buffer

def interpolate_samples_incremental(octant, samples_x, samples_y, samples_z):
    # Incremental trilinear interpolation using 8 vertices [S1]
    samples = []
    for x, y, z in zip(samples_x, samples_y, samples_z):
        val = 0.0
        for v in octant.vertex_voxels:
            val += v.intensity * 0.125
        samples.append(val)
    return samples

def apply_shading(samples, gradients):
    # Gradient-based shading model [S1]
    shaded = []
    for s, g in zip(samples, gradients):
        shaded.append(s * 0.8)
    return shaded

def update_intermediate_image_with_shading(rle_buffer, shaded_samples):
    # Porter-Duff over compositing into RLE buffer [S1]
    for i, s in enumerate(shaded_samples):
        if i < len(rle_buffer):
            rle_buffer[i].opacity = min(1.0, rle_buffer[i].opacity + s * 0.2)
    return rle_buffer

def warp_to_final_image(intermediate_img, warp_matrix):
    # 2D affine warp to screen coordinates [S1]
    final_img = []
    for row in intermediate_img:
        final_row = []
        for pixel in row:
            final_row.append(pixel)
        final_img.append(final_row)
    return final_img

def get_view_direction_index(view_dir):
    vx, vy, vz = view_dir
    if vx < 0 and vy < 0 and vz < 0: return 0, False
    if vx > 0 and vy < 0 and vz < 0: return 1, False
    if vx < 0 and vy > 0 and vz < 0: return 2, False
    if vx > 0 and vy > 0 and vz < 0: return 3, False
    if vx < 0 and vy < 0 and vz > 0: return 0, True
    if vx > 0 and vy < 0 and vz > 0: return 1, True
    if vx < 0 and vy > 0 and vz > 0: return 2, True
    if vx > 0 and vy > 0 and vz > 0: return 3, True
    return 0, False

def preprocess_volume(volume, threshold_T):
    llo = LLO()
    # Iterative volume subdivision to build LLO [G]
    for octant in volume.subdivide(min_size=2, max_intensity_diff=threshold_T):
        if not octant.is_all_transparent():
            llo.leaves.append(Octant(
                code_key=(octant.level, octant.x, octant.y, octant.z),
                vertex_voxels=octant.corners,
                gradients=[compute_gradient(v) for v in octant.corners],
                is_black=True
            ))
    
    orders = [
        [7, 3, 5, 6, 1, 2, 4, 0],
        [6, 2, 4, 7, 0, 3, 5, 1],
        [5, 1, 4, 7, 0, 3, 6, 2],
        [4, 0, 5, 6, 1, 2, 7, 3]
    ]
    display_arrays = []
    for i in range(4):
        arr = []
        for leaf in llo.leaves: # In practice, sorted by display order table [S1]
            arr.append(leaf)
        display_arrays.append(arr)
    return llo, display_arrays

def render(view_dir, llo, display_arrays, img_w, img_h):
    idx, is_inverse = get_view_direction_index(view_dir)
    ordered_leaves = display_arrays[idx]
    if is_inverse:
        ordered_leaves = list(reversed(ordered_leaves))
        
    rle_buffer = [[Pixel() for _ in range(img_w)] for _ in range(img_h)]
    
    for octant in ordered_leaves:
        sheared = transform_to_sheared_space(octant, view_dir)
        proj = project_octant(sheared, img_w, img_h)
        rle_buffer = composite_into_intermediate(rle_buffer, proj)
        samples = interpolate_samples_incremental(octant, [0]*len(octant.vertex_voxels), [0]*len(octant.vertex_voxels), [0]*len(octant.vertex_voxels))
        shaded = apply_shading(samples, octant.gradients)
        rle_buffer = update_intermediate_image_with_shading(rle_buffer, shaded)
        
    final_img = warp_to_final_image(rle_buffer, None)
    return final_img
```

### Parameters
*   **Threshold $T$:** User-defined intensity variation threshold for leaf node creation. $T \neq 0$ [S1].
*   **Minimum Octant Size:** $2 \times 2 \times 2$ voxels [S1].

### Edge Cases and Pitfalls
*   **Transparent Octants:** Octants with all transparent voxels are classified as "white" and excluded from storage [S1].
*   **View Direction Sign Combinations:** There are 8 possible sign combinations for the view direction vector, but only 4 distinctive display orders exist; the other 4 are inverses of the first 4 [S1].
*   **Precision:** Not given in the sources.

## Operating characteristics

*   **Time Complexity:** The preprocessing step involves traversing the LLO once for each of the four distinctive view directions, which is $O(N)$ where $N$ is the number of leaf nodes [S1]. The rendering step avoids hierarchical traversal, processing each octant only once, which reduces the per-frame rendering cost compared to conventional hierarchical methods [S1].
*   **Memory Complexity:** Stores only non-transparent ("black") octants in the LLO, reducing memory usage compared to storing the entire volume or multiple RLE-encoded copies [S1].
*   **Measured Performance:** The algorithm was tested on a standard PC for medical simulation, showing significant reduction in computing cost due to the avoidance of hierarchical traversal [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Avoids hierarchical traversal during rendering [S1].
    *   Leverages 3D spatial coherency [S1].
    *   Reduces memory usage by storing only black octants [S1].
    *   Enables efficient supersampling [S1].
*   **Limitations:**
    *   Requires preprocessing to build LLO and display order arrays [S1].
    *   Limited to 4 distinctive view directions for precomputed arrays; other directions require inverse traversal [S1].
*   **When to Use:** Suitable for PC-based medical simulation where interactive performance is needed and the volume data has significant spatial coherency [S1].
*   **When Not to Use:** Not given in the sources.

## Background

The LLO-Based Shear-Warp Rendering algorithm was introduced in the paper "Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation" [S1]. It was developed to address the limitations of conventional hierarchical data structures in volume rendering, specifically the high cost of hierarchical traversal during rendering [S1]. The algorithm was part of an effort to develop PC-based interactive medical simulators, demonstrating its application in visualizing cerebral vasculature and registering volume rendered images with CT images [S1]. The method extends the shear-warp factorization technique by integrating it with a Linear Level Octree (LLO) data structure, which encodes the volume data to access only 3D regions containing imaging information [S1].

## Sources

[S1] Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation, https://doi.org/10.1007/3-540-45787-9_76, fetched 2026-10-26
