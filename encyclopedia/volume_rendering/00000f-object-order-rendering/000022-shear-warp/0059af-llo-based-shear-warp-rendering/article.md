# LLO-Based Shear-Warp Rendering

Also called: New shear-warp algorithm

## Overview
LLO-Based Shear-Warp Rendering is a volume rendering method that combines the shear-warp factorization technique with a Linear Level Octree (LLO) spatial data structure to optimize 3D visualization [S1]. It solves the problem of high computational cost in hierarchical rendering by avoiding hierarchical traversal during the rendering phase, leveraging 3D spatial coherency rather than the 1D coherency used in pure shear-warp algorithms [S1]. Unlike its sibling [Shear-Warp Algorithm](4304-shear-warp-algorithm.md), which relies on run-length encoding (RLE) of the entire volume, this method processes only relevant octants, storing only "black" (non-transparent) octants to reduce memory usage and enable efficient supersampling [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Classified volume data (voxel intensities and transparency).
*   View direction vector $\mathbf{V} = (V_x, V_y, V_z)$.
*   User-defined intensity variation threshold $T$ ($T \neq 0$).

**Outputs:**
*   Final rendered image.

### Data Structures

**Linear Level Octree (LLO):**
The volume is converted into an LLO representation. Each leaf node (octant) stores:
1.  **Code Key:** A tuple $(L_w, x/2^{l_L}, y/2^{l_L}, z/2^{l_L})$, where $L_w$ is the ancestor level, $L$ is the current level, and $l_L = L - L_w$ [S1].
2.  **Vertex Voxels:** The 8 corner voxels of the octant.
3.  **Gradients:** Precomputed gradients for all 8 vertices of the octant [S1].
4.  **Visibility Flag:** Indicates if the octant is "black" (non-transparent). Only black octants are stored in the display order arrays [S1].

**Display Order Arrays:**
Four arrays are precomputed, each storing pointers to leaf nodes ordered by display priority for one of the four distinctive view directions [S1].

### Preprocessing

1.  **LLO Generation:** Traverse the classified volume and convert it to LLO representation using the following leaf criteria [S1]:
    *   The smallest octant size is $2 \times 2 \times 2$ (each dimension contains at least 2 voxels).
    *   Let $Max$ and $Min$ be the maximum and minimum intensity values of all voxels in an octant. The octant is a leaf if:
        $$Max - Min \le T$$
    *   If all voxels in an octant are transparent, it is considered "white" and excluded from the black octant storage [S1].
2.  **Gradient Computation:** Compute and save gradients for all 8 vertices of each octant [S1].
3.  **Display Order Array Construction:**
    *   Determine the four distinctive display orders based on the signs of the view direction components $(V_x, V_y, V_z)$. There are 8 sign combinations, but only 4 distinctive orders exist (the others are inverses) [S1].
    *   Traverse the LLO once for each of the four distinctive view directions.
    *   Store pointers to leaf nodes in four different arrays, ordered by display priority [S1].

### Rendering Loop

1.  **Select Display Order:** Based on the current view direction $\mathbf{V}$, select one of the four precomputed display order arrays. Determine if the order should be traversed forward or inverse based on the specific sign combination [S1].
2.  **Iterate Octants:** For each octant in the selected array:
    a.  **Transform:** Transform the octant into the sheared object space using the parent node's transformation [S1].
    b.  **Project:** Project the octant onto the intermediate image plane [S1].
    c.  **Composite:** Composite the projection into the intermediate image. The intermediate image is run-length encoded to skip opaque pixels efficiently [S1].
    d.  **Interpolate Samples:** Compute shaded samples using incremental interpolation. Since all samples in an octant use the same 8 vertices, gradients are interpolated incrementally to reduce cost [S1].

### Finalization

1.  **Warp:** Warp the intermediate image into the final image using an inexpensive bilinear filter [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Preprocessing Phase
def preprocess_volume(volume, threshold_T):
    # Convert volume to LLO
    llo = convert_to_llo(volume, threshold_T)
    
    # Compute gradients for all 8 vertices of each octant
    for octant in llo.leaves:
        octant.gradients = compute_gradients(octant.vertex_voxels)
        
    # Precompute display order arrays for 4 distinctive view directions
    # View directions are categorized by signs of (Vx, Vy, Vz)
    # There are 4 distinctive orders; others are inverses
    display_arrays = [None, None, None, None]
    
    # Define the 4 distinctive sign patterns and their corresponding orders
    # Pattern 1: Vx<0, Vy<0, Vz<0 -> Order: 7, 3, 5, 6, 1, 2, 4, 0
    # Pattern 2: Vx>0, Vy<0, Vz<0 -> Order: 6, 2, 4, 7, 0, 3, 5, 1
    # Pattern 3: Vx<0, Vy>0, Vz<0 -> Order: 5, 1, 4, 7, 0, 3, 6, 2
    # Pattern 4: Vx>0, Vy>0, Vz<0 -> Order: 4, 0, 5, 6, 1, 2, 7, 3
    # (Other patterns are inverses of these)
    
    for i in range(4):
        display_arrays[i] = []
        # Traverse LLO and collect pointers to black (non-transparent) leaves
        # in the order defined by the i-th distinctive display order
        for leaf in traverse_llo_in_order(llo, display_order_index=i):
            if leaf.is_black():
                display_arrays[i].append(leaf)
                
    return llo, display_arrays

def render(volume, view_direction, llo, display_arrays):
    # Determine which of the 4 distinctive view directions matches
    # and whether to traverse forward or inverse
    direction_index, is_inverse = get_view_direction_index(view_direction)
    
    # Select the appropriate display order array
    ordered_leaves = display_arrays[direction_index]
    
    # If inverse, reverse the list
    if is_inverse:
        ordered_leaves = reversed(ordered_leaves)
        
    # Initialize intermediate image with RLE encoding
    intermediate_image = initialize_intermediate_image_rle()
    
    # Render each octant
    for octant in ordered_leaves:
        # Transform octant to sheared object space
        sheared_octant = transform_to_sheared_space(octant)
        
        # Project onto intermediate image plane
        projection = project_octant(sheared_octant)
        
        # Composite projection into intermediate image
        # Use RLE to skip opaque pixels
        composite_into_intermediate(intermediate_image, projection)
        
        # Interpolate shaded samples using incremental computation
        # Use precomputed gradients and 8 vertex voxels
        samples = interpolate_samples_incremental(octant)
        
        # Apply shading to samples
        shaded_samples = apply_shading(samples, octant.gradients)
        
        # Update intermediate image with shaded samples
        update_intermediate_image_with_shading(intermediate_image, shaded_samples)
        
    # Warp intermediate image to final image
    final_image = warp_to_final_image(intermediate_image)
    
    return final_image

def interpolate_samples_incremental(octant):
    # Incremental interpolation using the 8 vertices of the octant
    # and precomputed gradients
    # This avoids recomputing interpolation weights for every sample
    pass

def transform_to_sheared_space(octant):
    # Apply parent transformation to get sub-octant transformation
    # in sheared space
    pass

def project_octant(sheared_octant):
    # Project sheared octant onto intermediate image plane
    pass

def composite_into_intermediate(intermediate_image, projection):
    # Composite projection into RLE-encoded intermediate image
    # Skip opaque pixels using RLE
    pass

def apply_shading(samples, gradients):
    # Apply shading model using samples and gradients
    pass

def warp_to_final_image(intermediate_image):
    # Warp intermediate image to final image using bilinear filter
    pass
```

### Parameters
*   **Threshold $T$:** User-defined intensity variation threshold for leaf node creation. $T \neq 0$ [S1].
*   **Minimum Octant Size:** $2 \times 2 \times 2$ voxels [S1].

### Edge Cases and Pitfalls
*   **Transparent Octants:** Octants with all transparent voxels are considered "white" and are not stored in the display order arrays, reducing memory usage [S1].
*   **View Direction Sign Combinations:** There are 8 possible sign combinations for the view direction vector, but only 4 distinctive display orders exist. The other 4 are inverses of the first 4. Implementers must correctly map the view direction to the appropriate array and traversal direction [S1].
*   **Precision:** Incremental interpolation relies on precomputed gradients. Precision errors may accumulate if not handled carefully, though the source does not specify mitigation strategies [S1].

## Operating characteristics

*   **Time Complexity:** The preprocessing step involves traversing the LLO once for each of the four distinctive view directions, which is $O(N)$ where $N$ is the number of leaf nodes. The rendering step avoids hierarchical traversal, processing each octant only once, which reduces the per-frame rendering cost compared to conventional hierarchical methods [S1].
*   **Memory Complexity:** Stores only "black" (non-transparent) octants in the LLO, reducing memory usage compared to storing the entire volume or multiple RLE-encoded copies [S1].
*   **Measured Performance:** The algorithm was tested on a standard PC for medical simulation, showing significant reduction in computing cost due to the avoidance of hierarchical traversal [S1].
*   **Scaling:** Scales well with the number of octants, as each octant is processed independently and only relevant octants are accessed [S1].
*   **Strengths:**
    *   Avoids hierarchical traversal during rendering.
    *   Leverages 3D spatial coherency.
    *   Reduces memory usage by storing only black octants.
    *   Enables efficient supersampling [S1].
*   **Limitations:**
    *   Requires preprocessing to build LLO and display order arrays.
    *   Limited to 4 distinctive view directions for precomputed arrays; other directions require inverse traversal or interpolation [S1].
*   **When to Use:** Suitable for PC-based medical simulation where interactive performance is needed and the volume data has significant spatial coherency [S1].
*   **When Not to Use:** Not suitable for dynamic volumes that change frequently, as preprocessing would need to be repeated. Also not ideal for arbitrary view directions if precomputed arrays are not sufficient [S1].

## Background

The LLO-Based Shear-Warp Rendering algorithm was introduced in the paper "Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation" [S1]. It was developed to address the limitations of conventional hierarchical data structures in volume rendering, specifically the high cost of hierarchical traversal during rendering [S1]. The algorithm was part of an effort to develop PC-based interactive medical simulators, demonstrating its application in visualizing cerebral vasculature and registering volume rendered images with CT images [S1]. The method extends the shear-warp factorization technique by integrating it with a Linear Level Octree (LLO) data structure, which encodes the volume data to access only 3D regions containing imaging information [S1].

## Sources

[S1] Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation, https://doi.org/10.1007/3-540-45787-9_76, fetched 2026-10-26
