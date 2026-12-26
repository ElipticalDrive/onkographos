# Octree-based AMR Data Splitting

Also called: Chopping up AMR data set, Overlaying with octree

## Overview
This method partitions hierarchical Adaptive Mesh Refinement (AMR) data into uniform, rectilinear blocks suitable for parallel rendering by overlaying the data domain with an octree aligned to the finest grid cells [S1, unofficial]. It sets itself apart from sibling methods by generating a static, view-independent octree structure that maps directly to uniform blocks, enabling straightforward hardware-accelerated texture uploads [S1, unofficial].

## How it works
**Inputs:** An AMR dataset containing a hierarchy of grid levels with varying resolutions [S1, unofficial].
**Outputs:** A set of uniform rectilinear grid blocks, each corresponding to an octree leaf, ready for distribution to processing nodes [S1, unofficial].

**Data Structures:**
*   **Octree Node:** Contains a bounding box aligned with the finest grid, a boolean flag indicating if it is a leaf, and a list of child nodes (if not a leaf) [G].
*   **Uniform Block:** A 3D array of scalar values corresponding to the data within the octree leaf's bounding box, aligned to the finest grid resolution [S1, unofficial].

**Steps:**
1.  **Overlay:** Define an octree structure over the entire data domain, aligned such that its finest possible resolution matches the finest grid cells in the AMR hierarchy [S1, unofficial].
2.  **Recursive Splitting:** Recursively split each octree node that is *not* completely overlaid by a single grid level [S1, unofficial]. If a node's bounding box is fully contained within a single grid level, it becomes a leaf; otherwise, subdivide it into eight children and recurse [S1, unofficial].
3.  **Leaf Correspondence:** Each resulting octree leaf corresponds to a uniform rectilinear grid of data values inside the AMR hierarchy [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, bounds, depth=0):
        self.bounds = bounds  # (min_x, min_y, min_z, max_x, max_y, max_z)
        self.depth = depth
        self.is_leaf = False
        self.children = []
        self.data = None

def split_amr_to_octree(amr_data, finest_cell_size):
    root = OctreeNode(bounds=amr_data.domain_bounds, depth=0)
    build_octree(root, amr_data, finest_cell_size)
    uniform_blocks = []
    collect_leaves(root, uniform_blocks)
    return uniform_blocks

def build_octree(node, amr_data, finest_cell_size):
    overlaid_grid = find_single_overlaid_grid(node.bounds, amr_data)
    if overlaid_grid is not None:
        node.is_leaf = True
        # Mapping grid values to the uniform block is implementation-specific [G].
        node.data = overlaid_grid.extract_region(node.bounds, finest_cell_size)
    else:
        node.is_leaf = False
        child_bounds = split_bounds(node.bounds)
        for cb in child_bounds:
            child = OctreeNode(bounds=cb, depth=node.depth + 1)
            node.children.append(child)
            build_octree(child, amr_data, finest_cell_size)

def find_single_overlaid_grid(node_bounds, amr_data):
    for grid in amr_data.grids:
        if bounds_contained_in(grid.bounds, node_bounds):
            return grid
    return None

def bounds_contained_in(grid_bounds, node_bounds):
    return (grid_bounds[0] <= node_bounds[0] and grid_bounds[3] >= node_bounds[3] and
            grid_bounds[1] <= node_bounds[1] and grid_bounds[4] >= node_bounds[4] and
            grid_bounds[2] <= node_bounds[2] and grid_bounds[5] >= node_bounds[5])

def split_bounds(bounds):
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    mid_x, mid_y, mid_z = (min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2
    return [
        (min_x, min_y, min_z, mid_x, mid_y, mid_z),
        (mid_x, min_y, min_z, max_x, mid_y, mid_z),
        (min_x, mid_y, min_z, mid_x, max_y, mid_z),
        (mid_x, mid_y, min_z, max_x, max_y, mid_z),
        (min_x, min_y, mid_z, mid_x, mid_y, max_z),
        (mid_x, min_y, mid_z, max_x, mid_y, max_z),
        (min_x, mid_y, mid_z, mid_x, max_y, max_z),
        (mid_x, mid_y, mid_z, max_x, max_y, max_z)
    ]

def collect_leaves(node, blocks):
    if node.is_leaf:
        blocks.append(node.data)
    else:
        for child in node.children:
            collect_leaves(child, blocks)
```

**Parameters:**
*   **Finest Grid Cells:** The smallest cells in the AMR hierarchy, used to align the octree [S1, unofficial]. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Partial Overlays:** If a node's bounds partially overlap with a grid cell, the recursive splitting continues until a fully contained single-grid region is found [S1, unofficial].
*   **Precision:** Aligning the octree with the finest grid cells requires precise floating-point arithmetic to avoid gaps or overlaps between blocks [G].

## Subtopics

### [Round-robin Leaf Assignment](12287-round-robin-leaf-assignment.md)
A parallel distribution strategy where octree leaves are assigned to processing nodes based on their index in an octree traversal, independent of the viewing direction. It sets itself apart from sibling methods by using a static, view-independent assignment, which reduces I/O overhead during viewpoint animation, whereas alternatives often require dynamic re-traversal or cell-level decomposition based on camera position. See [Round-robin Leaf Assignment](12287-round-robin-leaf-assignment.md).

### Back-to-front Cell Assignment
A parallel distribution strategy that breaks octree leaves down to the cell level, numbers them in viewing direction, and assigns contiguous ranges of cells to processing nodes for good load balancing [S1, unofficial]. It sets itself apart from [Round-robin Leaf Assignment](12287-round-robin-leaf-assignment.md) by providing better load balancing and simpler compositing, at the cost of view-dependent I/O overhead [S1, unofficial].

**Steps:**
1. Break octree leaves down to the cell level [S1, unofficial].
2. Traverse the resulting octree in viewing direction and number leaves on-the-fly [S1, unofficial].
3. In a second traversal, assign each processing node $i$ a range of leaves to render [S1, unofficial].

**Formula:**
Node $i$ renders leaves from index $(N*i)/n$ to $(N*(i+1))/n$, where $N$ is the total number of octree leaves and $n$ is the number of processing nodes [S1, unofficial].

**Pitfalls:**
Assignment depends on viewing direction, which might increase I/O overhead during viewpoint animation [S1, unofficial].

**Comparison:**
This approach provides very good load balancing because rendering cost can be estimated accurately, unlike round-robin leaf assignment [S1, unofficial]. Compositing is extremely simple because partial images can be composited in order of processing node numbers, unlike round-robin [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method is described as "very simple and efficient" [S1, unofficial]. Uniform blocks are uploaded to graphics hardware as stacks of axis-aligned 2D textures and rendered back-to-front using the OpenGL compositing operator [S1, unofficial].
*   **Strengths:** Converts unstructured AMR data into uniform blocks for parallel rendering [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** When rendering AMR data on parallel hardware that benefits from uniform data blocks [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method was developed in the context of volume visualization of AMR data, specifically for parallel rendering on graphics workstations [S1, unofficial]. The approach leverages the simplicity of uniform grids to facilitate hardware-accelerated rendering while maintaining the adaptive resolution benefits of AMR [S1, unofficial].

## Sources
[S1] Volume Visualization of AMR Data, https://graphics.cs.ucdavis.edu/~okreylos/Research/AMRVis/MainPage.html, fetched 2026-10-26 (unofficial)
