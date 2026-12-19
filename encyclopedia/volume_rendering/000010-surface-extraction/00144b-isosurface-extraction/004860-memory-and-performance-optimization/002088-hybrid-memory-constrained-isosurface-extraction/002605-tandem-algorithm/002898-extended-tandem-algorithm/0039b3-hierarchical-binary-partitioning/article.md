# Hierarchical Binary Partitioning

Also called: Hierarchical Dataset Subdivision, Parallel Binary Partitioning, Recursive splitting, Tree-based extraction

## Overview
Hierarchical Binary Partitioning is a parallel isosurface extraction method that recursively subdivides a volumetric dataset into sub-blocks to enable independent surface extraction and simplified merging [S1, S2]. It distinguishes itself from sibling methods by using a recursive binary tree structure based on the dataset's longest dimension, rather than a fixed regular grid, to balance workload and facilitate the aggregation of semi-simplified surfaces [S2].

## How it works
**Inputs:** A volumetric scalar field and an isovalue [G].
**Outputs:** A global simplified isosurface mesh [G].

**Data Structures:**
*   **Binary Tree:** Each node represents a sub-block of the dataset [S1, S2].
*   **Internal Nodes:** Represent a split between two child sub-blocks [S2].
*   **Leaf Nodes:** Represent sub-blocks small enough to be processed directly [S1, S2].
*   **Sub-block:** Defined by its 3D bounding box coordinates within the original dataset [G].
*   **Index File:** An auxiliary file mapping component IDs to offsets in the raw data file, allowing efficient access to subsets of components [S1].

**Parameters:**
*   **Threshold:** The minimum sub-block size below which splitting stops [S1]. The exact value is not specified in the sources [S1].
*   **Leaf Block Size:** Experimental sizes of $128^3$, $256^3$, or $512^3$ were used [S2]. Extraction timings do not significantly vary with these sizes [S2].

**Steps:**

1.  **Recursive Splitting:**
    *   Start with the root node containing the entire dataset [S1, S2].
    *   If the current sub-block size is greater than the threshold:
        *   Identify the longest dimension of the sub-block [S1, S2].
        *   Split the sub-block into two equal parts perpendicularly to that longest dimension [S1, S2].
        *   Create two child nodes in the binary tree [S1, S2].
        *   Recursively apply this step to both children [S1, S2].
    *   If the size is less than or equal to the threshold, mark the node as a leaf [S1, S2].

2.  **Leaf Extraction:**
    *   For each leaf node, perform isosurface extraction using the tandem algorithm combined with a dumping approach [S1, S2].
    *   **Boundary Constraint:** Edge collapse operations are not applied near the boundaries of the leaf block to enable later merging with adjacent blocks [S2].
    *   **Radius Constraint:** To prevent refinement dependencies and artifacts, the radius associated with a point $c$ (result of collapsing edge $ab$ to $c$) is calculated as:
        $$rad(c) = \frac{||a - b|| + rad(a) + rad(b)}{2}$$
        where $rad(x) = 1$ if $x$ is an original vertex of the isosurface [S2].
    *   The contraction of edge $ab$ is prevented as long as the sphere centered on the midpoint of $ab$ with radius $rad(c)$ is not totally included within the current block [S2].

3.  **Recursive Merging:**
    *   Traverse the binary tree from leaves up to the root [S1, S2].
    *   At each internal node, merge the isosurfaces extracted from its two children [S1, S2].
    *   Apply simplification to the merged surface to remove seams and reduce triangle count [S2].
    *   The merging process aggregates semi-simplified blocks as they become available, prioritizing early merging to keep the overall triangle count low [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

def extract(k, field, bounds, isovalue):
    """Standard Marching Cubes step for cross-section k [G]."""
    triangles = []
    # Generate triangles for grid cells intersecting cross-section k
    # using the scalar field and isovalue [G]
    return triangles

def delay(k, E0):
    """Defer simplification for cross-section k [G]."""
    E0["delayed"].append(k)

def activate(k, E0):
    """Enable simplification for cross-section k [G]."""
    if k in E0["delayed"]:
        E0["delayed"].remove(k)
    E0["active"].append(k)

def simplify(E0):
    """Perform edge collapse simplification on active cross-sections [G]."""
    for k in E0["active"]:
        # Standard quadric error metric or edge collapse step [G]
        pass

def dumping(E0):
    """Output generated components to raw data file [S1]."""
    # Write components to file and update index file [S1]
    pass

def collapse_edge(edge, c, E0):
    """Collapse edge to vertex c, updating mesh [G]."""
    E0["vertices"].append(c)
    # Update connectivity and remove edge [G]

def simplify_surface(mesh):
    """Global simplification to remove seams between merged blocks [G]."""
    # Apply standard mesh simplification [G]
    return mesh

def build_tree(x0, y0, z0, x1, y1, z1, threshold):
    node = {"x0": x0, "y0": y0, "z0": z0, "x1": x1, "y1": y1, "z1": z1}
    node["left"] = None
    node["right"] = None
    node["is_leaf"] = False
    node["surface"] = []
    
    # Use max dimension to align with longest-direction splitting [S1, S2]
    dim_x, dim_y, dim_z = x1 - x0, y1 - y0, z1 - z0
    if max(dim_x, dim_y, dim_z) > threshold:
        if dim_x >= dim_y and dim_x >= dim_z:
            mid = (x0 + x1) / 2
            node["left"] = build_tree(x0, y0, z0, mid, y1, z1, threshold)
            node["right"] = build_tree(mid, y0, z0, x1, y1, z1, threshold)
        elif dim_y >= dim_x and dim_y >= dim_z:
            mid = (y0 + y1) / 2
            node["left"] = build_tree(x0, y0, z0, x1, mid, z1, threshold)
            node["right"] = build_tree(x0, mid, z0, x1, y1, z1, threshold)
        else:
            mid = (z0 + z1) / 2
            node["left"] = build_tree(x0, y0, z0, x1, y1, mid, threshold)
            node["right"] = build_tree(x0, y0, mid, x1, y1, z1, threshold)
    else:
        node["is_leaf"] = True
    return node

def extract_leaf(node, field, isovalue, threshold):
    E0 = {"vertices": [], "edges": [], "triangles": [], "delayed": [], "active": []}
    num_sections = node["z1"] - node["z0"]
    
    for k in range(1, num_sections):
        E0["triangles"].extend(extract(k, field, (node["x0"], node["y0"], node["z0"], node["x1"], node["y1"], node["z1"]), isovalue))
        delay(k, E0)
        activate(k, E0)
        simplify(E0)
        dumping(E0)
        
    activate(float('inf'), E0)
    simplify(E0)
    dumping(E0)
    
    # Apply boundary constraint and radius calculation [S2]
    for edge in E0["edges"]:
        a, b = edge["vertices"]
        # Check if edge is near block boundary
        eps = 1e-6
        if (abs(a[0] - node["x0"]) < eps or abs(a[0] - node["x1"]) < eps or
            abs(b[0] - node["x0"]) < eps or abs(b[0] - node["x1"]) < eps or
            abs(a[1] - node["y0"]) < eps or abs(a[1] - node["y1"]) < eps or
            abs(b[1] - node["y0"]) < eps or abs(b[1] - node["y1"]) < eps or
            abs(a[2] - node["z0"]) < eps or abs(a[2] - node["z1"]) < eps or
            abs(b[2] - node["z0"]) < eps or abs(b[2] - node["z1"]) < eps):
            continue
            
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
        rad_a = 1.0 if a.get("is_original", False) else a.get("radius", 0.0)
        rad_b = 1.0 if b.get("is_original", False) else b.get("radius", 0.0)
        rad_c = (distance(a, b) + rad_a + rad_b) / 2.0
        
        # Check if sphere centered at c with radius rad_c is fully inside node
        if not (c[0] - rad_c >= node["x0"] and c[0] + rad_c <= node["x1"] and
                c[1] - rad_c >= node["y0"] and c[1] + rad_c <= node["y1"] and
                c[2] - rad_c >= node["z0"] and c[2] + rad_c <= node["z1"]):
            continue
            
        collapse_edge(edge, c, E0)
        
    return E0["triangles"]

def merge_surfaces(left_surf, right_surf):
    merged = left_surf + right_surf
    return simplify_surface(merged)

def hierarchical_binary_partitioning(dataset_bounds, field, isovalue, threshold):
    root = build_tree(*dataset_bounds, threshold)
    
    # Extract leaves
    def get_leaves(node):
        if node["is_leaf"]:
            yield node
        else:
            yield from get_leaves(node["left"])
            yield from get_leaves(node["right"])
            
    for leaf in get_leaves(root):
        leaf["surface"] = extract_leaf(leaf, field, isovalue, threshold)
        
    # Merge up
    def merge_up(node):
        if node["is_leaf"]:
            return node["surface"]
        left_surf = merge_up(node["left"])
        right_surf = merge_up(node["right"])
        node["surface"] = merge_surfaces(left_surf, right_surf)
        return node["surface"]
        
    return merge_up(root)
```

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources [S1, S2]. The splitting phase scales linearly with the number of voxels [G]. The extraction phase depends on the tandem algorithm complexity [G]. The merging phase involves simplification, which is generally sub-linear in the number of triangles but depends on the simplification algorithm used [S2].
*   **Memory Complexity:** Not explicitly given in the sources [S1, S2]. The hierarchical structure adds overhead for the tree nodes [G]. However, the use of the tandem algorithm with dumping allows for processing large datasets by streaming components, minimizing peak memory usage compared to storing the entire isosurface in memory [S1, S2].
*   **Performance:** Overall extraction timings do not significantly vary with leaf block sizes of $128^3$, $256^3$, or $512^3$ [S2].
*   **Strengths:** Enables parallel extraction by dividing the dataset into independent sub-blocks [S2]. The recursive binary partitioning adapts to the dataset shape, potentially balancing workload better than fixed grids [S2].
*   **Limitations:** Requires careful handling of boundary conditions to ensure correct merging [S2]. The merging process must be prioritized to keep triangle counts low, which may impact parallel efficiency if not managed correctly [S2].
*   **When to use:** Suitable for very large datasets where memory is a constraint and parallel processing is available [S1, S2].
*   **When not to use:** Not given in the sources.

## Background
*   **Origin:** The method was proposed for isosurface extraction and interpretation on very large datasets in geophysics [S1].
*   **History:** It builds upon the work of Müller and Stark (1993) for recursive splitting [S1, S2]. It extends the tandem algorithm by introducing a dumping function and a hierarchical merging strategy [S1, S2].
*   **Usage:** The method targets large volumetric datasets, as indicated by its original publication context [S1].

## Sources
[S1] Isosurface extraction and interpretation on very large datasets in geophysics, https://inria.hal.science/inria-00277070v1, fetched 2026-10-26
[S2] Parallel extraction and simplification of large isosurfaces using an extended tandem algorithm, https://doi.org/10.1016/j.cad.2009.04.016, fetched 2026-10-26
