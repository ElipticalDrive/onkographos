# Hidden Volume Removal using Hierarchical Occlusion Maps

Also called: HOM-based Occlusion Culling, Hidden Volume Removal (HVR), Hierarchical Occlusion Culling, Hierarchical Occlusion Map Occlusion Clipping

## Overview
Hidden Volume Removal (HVR) using Hierarchical Occlusion Maps (HOMs) is an optimization that eliminates a large fraction of cells and octree nodes within the opacity range, particularly effective for isosurface visualization [S1]. It compensates for the lack of early ray termination in object-order rendering by dynamically computing hierarchical occlusion maps to cull voxels within occluded bricks from the rendering pipeline [S1][S2, unofficial]. Unlike its sibling [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md), which uses a single orthogonal plane, HVR maintains a multi-level hierarchy of opacity maps to efficiently skip hidden nodes in the min-max octree [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An octree representation of the volume data, the current image plane being rendered, and the current state of the Hierarchical Occlusion Maps (HOMs) [S1].
*   **Output:** A rendered image with hidden voxels and nodes skipped, and updated HOMs reflecting the opacity of the image rendered so far [S1][S2, unofficial].

**Data Structures:**
*   **Hierarchical Occlusion Maps (HOMs):** A hierarchy of images where pixels store an integer value in the range $[0, 16]$ [S1].
    *   **Initialization:** All HOM pixels are initialized to $0$ [S1].
    *   **Hierarchy Levels:** The hierarchy consists of multiple levels [S1]. The first (finest) map has dimensions equal to $1/4$ of the image width and height, and the last map represents a single pixel [S1].
    *   **Mapping:** Each octree level is associated with a specific HOM level [S1]. The HOM level for a given octree node is defined as the finest level such that a single HOM pixel can include the entire projection of that octree node [S1].

**Algorithm Steps:**

1.  **HOM Update Process:**
    *   Triggered when a pixel on the image plane becomes opaque during rendering [S1].
    *   Identify the finest HOM (Level 0) [S1].
    *   Increment the HOM pixel that includes the opaque image pixel, along with its 3 nearest neighbors in the map (forming a $2 \times 2$ block) [S1].
    *   **Recursive Propagation:** If an HOM pixel reaches its maximum value ($16$), recursively increment the corresponding pixel in the superior (coarser) HOM level [S1].
    *   This process continuously updates the HOMs to store a hierarchical opacity map of the image rendered so far [S2, unofficial].

2.  **Visibility Test (Culling):**
    *   For each octree node to be rendered:
        *   Determine the associated HOM level based on the node's projected size [S1].
        *   Project the center of the octree node onto the image plane [S1].
        *   Identify the HOM pixel at the associated level that corresponds to this projected center [S1].
        *   **Check:** If the value of this HOM pixel equals $16$, the node is considered hidden and is culled [S1]. A value of $16$ indicates that an extended square around the pixel is opaque [S1].
        *   **Subdivision:** If the HOM pixel value is not $16$, the node is not fully hidden. Subdivide the node and subject its children to the same visibility test [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
MAX_HOM_VALUE = 16

def update_hom(opaque_px_x, opaque_px_y, hom_levels):
    """
    Updates the HOM hierarchy when an image pixel becomes opaque.
    """
    current_level = 0
    while current_level < len(hom_levels):
        map_w = hom_levels[current_level].width
        map_h = hom_levels[current_level].height
        # Map image coordinates to current HOM level coordinates
        scale = 4 ** current_level
        hom_x = opaque_px_x // scale
        hom_y = opaque_px_y // scale
        
        # Increment the pixel and its 3 nearest neighbors (2x2 block)
        for dy in range(2):
            for dx in range(2):
                nx, ny = hom_x + dx, hom_y + dy
                if 0 <= nx < map_w and 0 <= ny < map_h:
                    hom_levels[current_level][ny][nx] += 1
        
        # Check if the target pixel reached the maximum value
        if hom_levels[current_level][hom_y][hom_x] >= MAX_HOM_VALUE:
            current_level += 1
        else:
            break

def is_node_hidden(proj_center_x, proj_center_y, proj_width, proj_height, hom_levels):
    """
    Checks if an octree node is hidden using HOMs.
    """
    # Determine the finest HOM level where one pixel covers the node's projection [G]
    hom_level = 0
    while hom_level < len(hom_levels) - 1:
        map_w = hom_levels[hom_level].width
        map_h = hom_levels[hom_level].height
        # If the current map's pixel size is smaller than the projection, go coarser
        if (map_w / 4) >= proj_width and (map_h / 4) >= proj_height:
            hom_level += 1
        else:
            break
            
    map_w = hom_levels[hom_level].width
    map_h = hom_levels[hom_level].height
    scale = 4 ** hom_level
    hom_x = proj_center_x // scale
    hom_y = proj_center_y // scale
    
    if 0 <= hom_x < map_w and 0 <= hom_y < map_h:
        return hom_levels[hom_level][hom_y][hom_x] == MAX_HOM_VALUE
    return False

def render_octree(node, hom_levels):
    """
    Recursive rendering with HVR.
    """
    # 1. Visibility Test
    if is_node_hidden(node.proj_center_x, node.proj_center_y, node.proj_width, node.proj_height, hom_levels):
        return # Cull node
    
    # 2. If not hidden, process node
    if node.is_leaf():
        accumulate_color_and_opacity(node) # Standard volume rendering accumulation step [G]
    else:
        # Subdivide and test children
        for child in node.children:
            render_octree(child, hom_levels)
```

**Parameters and Typical Values:**
*   **HOM Max Value:** $16$ [S1].
*   **HOM Resolution:** Finest map is $1/4$ of the image resolution [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The visibility test is an approximation. Some hidden nodes far beyond the visible surface may still be encountered due to the low accuracy of the corresponding occlusion maps [S1].
*   **Big Block Skipping:** Rarely occurs because of the low accuracy of the occlusion maps [S1].
*   **Recursive Run Efficiency:** The standard recursive run of the octree does not optimize HVR efficiency optimally. A plane-by-plane volume run is suggested as a better future approach, though it may cause non-leaf nodes to be run multiple times [S1].

## Subtopics

### Hierarchical Occlusion Extension
A proposed extension to exploit the hierarchy for accelerating occlusion tests, using the model from [BWPP04] to hierarchically test occlusion of visible nodes without latency from waiting for parent node results [S3, unofficial]. However, the hierarchy is not exploited in the current algorithm to accelerate occlusion tests [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The update complexity is $m^2 \cdot \log_2(m)$, where $m$ is the image width [S1].
*   **Performance:** HVR is more efficient than the method by Lee and Ihm [S1]. For similar renderings, Lee and Ihm achieve 25% occluded splats for the head dataset and 67% for the brain dataset, whereas HVR achieves higher occlusion ratios (e.g., 91.70% for Head (a)) [S1].
*   **Strengths:** Eliminates a large fraction of cells and octree nodes within the opacity range, particularly effective for isosurface visualization [S1]. It is an efficient alternative to the lack of early ray termination in object-order volume rendering [S1].
*   **Limitations:** The recursive run of the octree does not optimize HVR efficiency optimally [S1]. Big block skipping is rare due to low accuracy of occlusion maps [S1].
*   **When to Use:** When rendering isosurfaces or when early ray termination is not available or efficient in object-order rendering [S1].
*   **When Not to Use:** When semi-transparent transfer functions are used, as trilinear interpolation becomes predominant and HVR efficiency may be lower [S1].

## Background
Hidden Volume Removal using Hierarchical Occlusion Maps was introduced as an optimization for object-order ray-casting algorithms [S1]. It addresses the inefficiency of tree structures that do not allow efficient neighbor finding by using HOMs, which are superior for skipping hidden nodes of the octree [S1]. The method builds on the concept of hierarchical occlusion maps [35] cited in [S1].

## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
