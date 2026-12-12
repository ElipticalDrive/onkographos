# Hardware-Accelerated AMR Volume Rendering via Homogenization

Also called: AMR Partition Tree, Tiling AMR domain with grid patches, Hardware-Accelerated Interactive AMR Volume Rendering

## Overview
This method enables interactive, hardware-accelerated direct volume rendering (DVR) of Adaptive Mesh Refinement (AMR) data by converting the hierarchical, multi-resolution structure into a set of non-overlapping Cartesian grid patches of constant resolution [S2, S3, S4, unofficial]. It solves the problem that standard hardware-accelerated DVR algorithms require uniform grids, whereas AMR data contains cells of varying sizes and resolutions [S2, unofficial]. Unlike siblings that may resample data or use complex stitching, this approach uses **grid homogenization** to tile the domain with patches, allowing the use of standard DVR techniques without resampling, which is cited as the most computationally efficient way to render AMR hierarchies [S4, unofficial]. It builds on [AMR and Hierarchical Data Rendering](11062-amr-and-hierarchical-data-rendering.md).

## How it works
### Inputs and Outputs
**Inputs:**
*   An AMR dataset satisfying the Berger–Colella constraints:
    *   Refinement ratios between adjacent hierarchy levels are integers (typically 2 or 4) [S2, unofficial].
    *   Grid cells are never partially refined [S2, unofficial].
    *   All grids are Cartesian [S2, unofficial].
    *   Grids in the same hierarchy level do not overlap [S2, unofficial].
*   A viewpoint (camera position and view direction) [S2, S3, unofficial].
*   A transfer function (opacity and color mapping) [S4, unofficial].

**Outputs:**
*   A rendered image using hardware-accelerated DVR.
*   A set of non-overlapping grid patches covering the entire domain, representing the finest resolution at each point [S2, unofficial].

### Data Structures
The core data structure is the **AMR Partition Tree**, a generalized k-d tree [S3, S4, unofficial].

**Node Layout:**
Each node contains common fields and type-specific pointers:
1.  **Grid Reference:** A pointer to the AMR grid containing the data for this region [S3, unofficial].
2.  **Bounds:** Minimum and maximum cell indices $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ defining a rectilinear, axis-aligned region [S3, unofficial].
3.  **Node Type:** One of three types [S3, unofficial]:
    *   **Unrefined-grid-part (CU):** The region has no higher-resolution data available. It contains no subtree pointers.
    *   **Completely-refined-grid-part (CP):** The region is fully available at a higher resolution. It contains a pointer to a sub-tree (the next level of refinement) [S3, unofficial].
    *   **Partition node (PN):** Splits the region into stripes along a specific axis (x, y, or z). It contains pointers to two children (left and right) [S3, unofficial].

**Grid Patch Definition:**
A grid patch is a rectangular subgrid of a single AMR grid where all cells are of identical size and data is stored in a contiguous memory region [S2, unofficial]. Each leaf in the AMR Partition Tree represents one grid patch [S2, unofficial].

### Algorithm Steps

#### 1. Grid Homogenization (Tree Construction)
The goal is to overlay a k-d tree onto the AMR domain such that each leaf represents a grid patch of constant resolution [S2, unofficial].

1.  **Initialize:** Create a root node representing the entire domain. Initially, the tree consists of a single leaf [S2, unofficial].
2.  **Insert Grids:** Insert grids from the AMR hierarchy one-by-one, in order of **increasing resolution** (finest grids last) [S2, unofficial].
3.  **Traverse and Split:** For each incoming grid $G$:
    *   Traverse the existing k-d tree from the root.
    *   At each interior node, the node's dividing plane implicitly splits $G$ into a set of potential grid patches [S2, unofficial].
    *   **Case A: Node Contained in Patch.** If an interior node is completely contained inside one of the patches created by $G$ (i.e., the node's region is fully covered by $G$'s data), replace that node and its entire subtree with a single leaf representing that new higher-resolution grid patch [S2, unofficial].
    *   **Case B: Leaf Partially Overlaid.** If an existing k-d tree leaf is partially overlaid by a grid patch from $G$:
        *   Recursively split that leaf into a set of non-overlapped patches (remaining parts of the old leaf) and a single overlaid patch (the intersection with $G$) [S2, unofficial].
        *   Replace the overlaid patch leaf with a new leaf representing the higher-resolution data from $G$ [S2, unofficial].
4.  **Result:** The final tree leaves represent a tiling of the domain with non-overlapping grid patches, where each patch has constant resolution [S2, unofficial].

#### 2. Rendering Order Determination
The view-independent k-d tree is used to enumerate all grid patches in correct back-to-front order [S2, unofficial].

1.  **Interpret Nodes as Planes:** Each interior node is interpreted as a plane dividing its domain into two regions, with one child representing each region [S2, unofficial].
2.  **Directed Depth-First Traversal:**
    *   At each internal node, compare the viewpoint with the node's dividing plane [S2, unofficial].
    *   Identify the region "behind" the plane (as seen from the viewpoint) [S2, unofficial].
    *   Traverse the subtree corresponding to the "behind" region **first**.
    *   Traverse the other region **second** [S2, unofficial].
3.  **Guarantee:** Since the two regions are separated by the dividing plane, no grid patch rendered in the first traversal can occlude any patch rendered in the second, ensuring correct compositing [S2, unofficial].

#### 3. Adaptive Tree Traversal and Rendering
The AMR Partition Tree is traversed to render the data using hardware-accelerated DVR [S4, unofficial].

1.  **Traverse Partition Nodes (PN):**
    *   Determine the partition direction (axis) of the node [S3, unofficial].
    *   Check the component of the view-direction vector corresponding to this partition direction [S3, unofficial].
    *   Render children in back-to-front order based on the sign of this component (using orthographic projection logic) [S3, unofficial].
2.  **Traverse Completely-Refined Nodes (CP):**
    *   Recursively traverse the sub-tree pointed to by the CP node [S3, unofficial].
3.  **Render Unrefined Nodes (CU):**
    *   Render the corresponding region of the AMR grid using a hardware-accelerated DVR approach (e.g., texture-mapping based DVR) [S3, S4, unofficial].
    *   **Adaptive Depth:** To achieve interactive frame rates, the traversal depth into individual patches can be chosen based on view-dependent criteria, such as the number of pixels covered by a voxel or measured rendering time for the current frame [S1, unofficial].
    *   **Resolution Selection:** For each block, determine whether to render at low or high resolution [S3, unofficial]. A simple approach uses a fixed sample distance; an adaptive approach decreases sample distance in finer resolution blocks [S1, unofficial].
    *   **Data Duplication:** Coarser hierarchy levels may contain data duplicated from finer levels. This less accurate approximation can be used for coarser blocks to save memory/time, while finer blocks use the high-resolution data [S1, unofficial].
4.  **Compositing:**
    *   As each grid patch is rendered as an RGB image with an alpha channel, it is composited into the frame buffer using an "over" operation [S2, unofficial].
    *   This is performed implicitly by hardware alpha-blending when rendering all patches into the same frame buffer [S2, unofficial].
5.  **Transfer Function Scaling:**
    *   Opacity and saturation scaling can be applied to handle varying resolution levels, ensuring visual consistency across different patch resolutions [S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_amr_partition_tree(root_node, viewpoint, transfer_function):
    """
    Renders the AMR data using the AMR Partition Tree.
    """
    # Initialize frame buffer
    frame_buffer = initialize_frame_buffer()
    
    # Start traversal
    traverse_and_render(root_node, viewpoint, frame_buffer, transfer_function)
    
    return frame_buffer

def traverse_and_render(node, viewpoint, frame_buffer, transfer_function):
    """
    Recursively traverses the AMR Partition Tree and renders patches.
    """
    if node is None:
        return

    node_type = node.type
    
    if node_type == "Partition Node (PN)":
        # Determine partition direction (e.g., x, y, or z)
        partition_axis = node.partition_axis
        
        # Get view direction vector
        view_dir = get_view_direction(viewpoint)
        
        # Check component of view direction corresponding to partition axis
        view_component = view_dir[partition_axis]
        
        # Determine order: child with negative component (behind) first?
        # Note: Logic depends on coordinate system. 
        # If view_component < 0, the "left" child (lower indices) is behind?
        # Standard k-d tree split: Left child is lower values, Right child is higher values.
        # If viewing from +infinity towards -infinity (view_dir < 0), 
        # higher values are "in front". So render Right then Left.
        # If viewing from -infinity towards +infinity (view_dir > 0),
        # lower values are "in front". So render Left then Right.
        
        if view_component < 0:
            # Higher values are in front. Render Right (higher) first? 
            # Wait: "Behind" plane is traversed first.
            # If view_dir is negative (looking towards -x), the plane at x_p.
            # Region x < x_p is "behind" (further away)? No, if looking towards -x, 
            # objects with smaller x are further away.
            # So region x < x_p is behind.
            # Left child is x < x_p. Right child is x > x_p.
            # So traverse Left first, then Right.
            traverse_and_render(node.left_child, viewpoint, frame_buffer, transfer_function)
            traverse_and_render(node.right_child, viewpoint, frame_buffer, transfer_function)
        else:
            # view_component >= 0. Looking towards +x.
            # Region x > x_p is behind.
            # Right child is x > x_p.
            traverse_and_render(node.right_child, viewpoint, frame_buffer, transfer_function)
            traverse_and_render(node.left_child, viewpoint, frame_buffer, transfer_function)

    elif node_type == "Completely-Refined Grid-Part (CP)":
        # Traverse sub-tree
        traverse_and_render(node.subtree_pointer, viewpoint, frame_buffer, transfer_function)

    elif node_type == "Unrefined Grid-Part (CU)":
        # Render this grid patch using hardware-accelerated DVR
        render_grid_patch(node.grid_reference, node.bounds, viewpoint, frame_buffer, transfer_function)

def render_grid_patch(grid, bounds, viewpoint, frame_buffer, transfer_function):
    """
    Renders a single grid patch using standard hardware-accelerated DVR.
    """
    # Determine sampling density based on adaptive criteria [S1, unofficial]
    sample_distance = calculate_sample_distance(grid.resolution, viewpoint)
    
    # Apply transfer function scaling if necessary [S4, unofficial]
    tf = apply_scaling(transfer_function, grid.resolution)
    
    # Perform raycasting or texture-slicing DVR for this patch
    # The patch is a Cartesian grid, so standard DVR applies [S2, unofficial]
    rendered_image = hardware_dvr(grid, bounds, sample_distance, tf)
    
    # Composite into frame buffer using "over" operation [S2, unofficial]
    composite_over(frame_buffer, rendered_image)

def calculate_sample_distance(resolution, viewpoint):
    """
    Calculates sample distance based on view-dependent criteria [S1, unofficial].
    """
    # Example: pixels covered by a voxel
    # If pixels_per_voxel > threshold, increase sample distance (coarser)
    # Else, decrease sample distance (finer)
    # This is a placeholder for the specific heuristic used [S1, unofficial]
    return resolution / 2.0 # [G] Placeholder logic

def composite_over(frame_buffer, patch_image):
    """
    Performs alpha blending: C_out = C_patch * alpha_patch + C_buf * (1 - alpha_patch)
    """
    for each pixel in patch_image:
        alpha = patch_image.alpha
        color = patch_image.color
        buf_color = frame_buffer.color
        frame_buffer.color = color * alpha + buf_color * (1 - alpha)
        frame_buffer.alpha = alpha # Or max(alpha, buf_alpha) depending on implementation
```

### Parameters and Edge Cases
*   **Refinement Ratios:** Must be integers (typically 2 or 4) [S2, unofficial].
*   **Partial Refinement:** Not allowed; grid cells are never partially refined [S2, unofficial].
*   **Viewpoint Inside Domain:** The traversal algorithm ensures correct compositing even if the viewpoint is inside the AMR data set's domain [S2, unofficial].
*   **Precision:** Hardware-accelerated DVR may have precision limitations compared to software raycasting [S4, unofficial]. Adaptive sampling helps mitigate quality loss [S1, unofficial].
*   **Data Duplication:** Coarser levels may contain duplicated data from finer levels, which is less accurate but used for approximation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Grid homogenization is $O(N \log N)$ or similar, depending on the number of grids and tree depth [S2, unofficial]. Rendering is proportional to the number of grid patches and the sampling density [S1, unofficial].
*   **Memory Complexity:** Requires storing the AMR Partition Tree and the grid data. Grid patches are stored in contiguous memory regions [S2, unofficial].
*   **Performance:** Cited as the most efficient way to render AMR hierarchies, being computationally efficient and allowing the use of standard methods [S4, unofficial]. Tested on a star cluster formation dataset (Root level 32x32x32) [S4, unofficial].
*   **Strengths:**
    *   Enables hardware acceleration for AMR data [S3, unofficial].
    *   No resampling required [S2, unofficial].
    *   Interactive frame rates achievable via adaptive traversal [S1, unofficial].
    *   Correct compositing order guaranteed [S2, unofficial].
*   **Limitations:**
    *   Requires AMR data to satisfy specific constraints (integer refinement ratios, no partial refinement) [S2, unofficial].
    *   Quality may be lower than software cell-projection methods [S1, unofficial].
    *   Transfer function scaling may be needed for visual consistency across resolutions [S4, unofficial].
*   **When to Use:** When interactive preview of AMR data is required and the data satisfies the Berger–Colella constraints [S2, unofficial].
*   **When Not to Use:** When highest possible quality is required (use software cell-projection) [S1, unofficial], or when data does not meet the structural constraints [S2, unofficial].

## Background
*   **Origin:** The method was described by Weber et al. in 2001 [S1, S3, S4, unofficial].
*   **Development:** It was developed as an interactive, hardware-accelerated approach for generating previews of AMR data, complementing a higher-quality software cell-projection approach [S1, unofficial].
*   **Usage:** It is used for visualizing AMR data in scientific computing, particularly in astrophysics (e.g., star cluster formation simulations) [S4, unofficial].
*   **Comparison:** Homogenization is considered the most efficient method for rendering AMR hierarchies compared to other techniques like stitching cells or distributed rendering [S4, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
[S3] PDF Visualization of Adaptive Mesh Re nement Data - UC Davis, https://web.cs.ucdavis.edu/~hamann/WeberHagenHamannJoyLigockiMaShalf2001.pdf, fetched 2026-10-27 (unofficial)
[S4] Visualization Tools for Adaptive Mesh Refinement Data, https://www.vacet.org/publications/AMRVisJune2007.pdf, fetched 2026-10-27 (unofficial)
