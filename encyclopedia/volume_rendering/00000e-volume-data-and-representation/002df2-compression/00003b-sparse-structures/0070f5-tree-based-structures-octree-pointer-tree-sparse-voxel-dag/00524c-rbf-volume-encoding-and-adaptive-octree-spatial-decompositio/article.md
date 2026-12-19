# RBF Volume Encoding and Adaptive Octree Spatial Decomposition

Also called: Adaptive Octree for RBFs, RBF Encoding

## Overview
This method encodes volumetric scalar data as a weighted sum of Radial Basis Functions (RBFs) to eliminate the need for large computational grids [S1]. It uses an adaptive octree to store lists of relevant basis functions per spatial region, reducing the evaluation count during rendering [S1]. It builds on [Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)](4139-tree-based-structures-octree-pointer-tree-sparse-voxel-dag.md).

## How it works
**Inputs:** A set of input data points $(x_j, y_j, z_j, v_j)$ representing the scalar field, and a user-defined error tolerance $\epsilon$ [S1].
**Outputs:** An adaptive octree data structure containing lists of RBF parameters and error bounds, ready for GPU fragment shader evaluation [S1].

**Data Structures:**
1.  **RBF Parameter:** A tuple $(\mathbf{c}_i, \sigma_i, w_i, \mu)$ where $\mathbf{c}_i = (x_i, y_i, z_i)$ is the center, $\sigma_i$ is the width, $w_i$ is the weight, and $\mu$ is the global bias [S1].
2.  **Octree Cell:** Represents a spatial region [G]. Contains:
    *   Bounding box coordinates [G].
    *   A list of indices pointing to RBF parameters whose radius of influence intersects this cell [S1].
    *   Error values stored at the 8 corner points of the cell for interpolation [S1].
    *   Child pointers (if not a leaf) [G].

**Algorithm Steps:**

1.  **RBF Encoding:**
    a.  Initialize the RBF representation with a global bias $\mu$ [S1].
    b.  Compute encoding errors as the difference between the original value $v_j$ and the evaluated RBF representation at each input data point $j$:
        $$ E_j = v_j - \left( \sum_{k} w_k \phi(\|\mathbf{x}_j - \mathbf{c}_k\|) + \mu \right) $$
    c.  Minimize the sum squared error $\sum E_j^2$ for all data points using the Levenberg-Marquardt method [S1] or the Pseudo-inverse method [Alb72] to compute individual RBF weights $w_i$ and update the global bias $\mu$.
    d.  Add RBFs in clusters with the largest errors until the user-specified error criteria (tolerance $\epsilon$) is satisfied [S1].
    e.  Discard the original computational grid; the series of RBFs reproduces the original scalar field within accuracy tolerance $\epsilon$ [S1].

2.  **Adaptive Octree Construction:**
    a.  Create an adaptive octree using non-uniform spatial subdivision based on basis function center locations [S1].
    b.  For each cell in the tree, calculate the list of contributing basis functions by determining if their radius of influence $r_i$ intersects the cell [S1].
    c.  For Gaussian basis functions, the radius of influence $r_i$ is calculated as:
        $$ r_i = \sigma_i \sqrt{2 \ln \left( \frac{|w_i|}{\epsilon} \right)} $$
        where $\epsilon$ is the user-defined error tolerance [S1].
    d.  Terminate subdivision when:
        *   The number of basis functions per cell is less than a threshold $n$ (maximum RBFs per cell), OR
        *   Further subdivision does not significantly reduce the number of basis functions for the eight children cells [S1].

3.  **Error Estimation and Storage:**
    a.  Calculate the error introduced by only evaluating the $n$ most significant basis functions per fragment [S1].
    b.  Store the calculated error at each of the 8 corner points of the cell in the cell data structure [S1].

4.  **Interactive Reconstruction:**
    a.  During rasterization of 2D slices, the GPU fragment processor performs on-the-fly reconstruction of the RBF-encoded data [S1].
    b.  For each fragment, determine the active leaf cell in the octree [G].
    c.  Retrieve the list of contributing RBFs for that cell [S1].
    d.  Evaluate the RBF sum for the fragment's 3D position [S1].
    e.  Interpolate the stored error values from the cell's corner points to estimate the error bound for the fragment [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class OctreeNode:
    def __init__(self, min_x, min_y, min_z, max_x, max_y, max_z):
        self.min = (min_x, min_y, min_z)
        self.max = (max_x, max_y, max_z)
        self.children = None
        self.rbf_indices = []
        self.error_corners = [0.0] * 8

def intersects_box_and_sphere(box, center, radius):
    dx = max(0.0, max(center[0] - box.max[0], box.min[0] - center[0]))
    dy = max(0.0, max(center[1] - box.max[1], box.min[1] - center[1]))
    dz = max(0.0, max(center[2] - box.max[2], box.min[2] - center[2]))
    return dx*dx + dy*dy + dz*dz <= radius*radius

def calculate_error_bounds(cell, rbf_list, contributing_indices, n):
    # Sort contributing RBFs by absolute weight to pick top-n
    sorted_indices = sorted(contributing_indices, key=lambda i: abs(rbf_list[i][4]), reverse=True)
    top_n_indices = set(sorted_indices[:n])
    
    errors = []
    for i in range(8):
        cx = cell.min[0] if i & 1 else cell.max[0]
        cy = cell.min[1] if i & 2 else cell.max[1]
        cz = cell.min[2] if i & 4 else cell.max[2]
        
        full_val = 0.0
        trunc_val = 0.0
        for idx in contributing_indices:
            cx_rbf, cy_rbf, cz_rbf, sigma, w = rbf_list[idx]
            dist_sq = (cx-cx_rbf)**2 + (cy-cy_rbf)**2 + (cz-cz_rbf)**2
            val = w * math.exp(-(dist_sq) / (2 * sigma**2))
            full_val += val
            if idx in top_n_indices:
                trunc_val += val
        errors.append(abs(full_val - trunc_val))
    return errors

def traverse_octree(node, point):
    if node.children is None:
        return node
    for child in node.children:
        if (child.min[0] <= point[0] <= child.max[0] and
            child.min[1] <= point[1] <= child.max[1] and
            child.min[2] <= point[2] <= child.max[2]):
            return traverse_octree(child, point)
    return node

def interpolate_error(cell, point):
    # Trilinear interpolation of 8 corner errors
    def lerp(a, b, t): return a + (b - a) * t
    tx = (point[0] - cell.min[0]) / (cell.max[0] - cell.min[0]) if cell.max[0] != cell.min[0] else 0.0
    ty = (point[1] - cell.min[1]) / (cell.max[1] - cell.min[1]) if cell.max[1] != cell.min[1] else 0.0
    tz = (point[2] - cell.min[2]) / (cell.max[2] - cell.min[2]) if cell.max[2] != cell.min[2] else 0.0
    def corner(x, y, z): return cell.error_corners[x + 2*y + 4*z]
    return lerp(
        lerp(lerp(corner(0,0,0), corner(1,0,0), tx), lerp(corner(0,1,0), corner(1,1,0), tx), ty),
        lerp(lerp(corner(0,0,1), corner(1,0,1), tx), lerp(corner(0,1,1), corner(1,1,1), tx), ty),
        tz
    )

def optimize_rbf(data_points, errors, rbf_list):
    # Optimization step not detailed in the sources; typically uses Levenberg-Marquardt or pseudo-inverse to add RBF clusters at maximum error locations [S1].
    # Returns a new RBF cluster (center, sigma, weight) at the error maximum.
    pass

def encode_volume(data_points, epsilon):
    rbf_list = []
    bias = 0.0
    while True:
        errors = []
        for (x, y, z, v) in data_points:
            current_val = bias
            for (cx, cy, cz, sigma, w) in rbf_list:
                dist_sq = (x-cx)**2 + (y-cy)**2 + (z-cz)**2
                current_val += w * math.exp(-(dist_sq) / (2 * sigma**2))
            errors.append(v - current_val)
        if max(abs(e) for e in errors) < epsilon:
            break
        new_rbf = optimize_rbf(data_points, errors, rbf_list)
        rbf_list.append(new_rbf)
    return rbf_list, bias

def build_octree(rbf_list, epsilon, max_rbf_per_cell):
    root = OctreeNode(-10.0, -10.0, -10.0, 10.0, 10.0, 10.0) # Global domain initialization [G]
    queue = [root]
    while queue:
        cell = queue.pop(0)
        contributing_indices = []
        for i, (cx, cy, cz, sigma, w) in enumerate(rbf_list):
            radius = sigma * math.sqrt(2 * math.log(abs(w) / epsilon))
            if intersects_box_and_sphere(cell, (cx, cy, cz), radius):
                contributing_indices.append(i)
        cell.rbf_indices = contributing_indices
        if len(contributing_indices) <= max_rbf_per_cell:
            cell.error_corners = calculate_error_bounds(cell, rbf_list, contributing_indices, max_rbf_per_cell)
        else:
            # Second termination condition (significant reduction across children) not specified in sources [S1].
            dx, dy, dz = (cell.max[0]-cell.min[0])/2, (cell.max[1]-cell.min[1])/2, (cell.max[2]-cell.min[2])/2
            children = []
            for ox in range(2):
                for oy in range(2):
                    for oz in range(2):
                        children.append(OctreeNode(
                            cell.min[0]+ox*dx, cell.min[1]+oy*dy, cell.min[2]+oz*dz,
                            cell.min[0]+(ox+1)*dx, cell.min[1]+(oy+1)*dy, cell.min[2]+(oz+1)*dz
                        ))
            cell.children = children
            queue.extend(children)
    return root

def render_fragment(fragment_pos, octree_root, rbf_list, n):
    cell = traverse_octree(octree_root, fragment_pos)
    value = 0.0
    for idx in cell.rbf_indices:
        cx, cy, cz, sigma, w = rbf_list[idx]
        dist_sq = (fragment_pos[0]-cx)**2 + (fragment_pos[1]-cy)**2 + (fragment_pos[2]-cz)**2
        value += w * math.exp(-(dist_sq) / (2 * sigma**2))
    error_estimate = interpolate_error(cell, fragment_pos)
    return value, error_estimate
```

**Parameters:**
*   $\epsilon$: User-defined error tolerance. Used to calculate the radius of influence $r_i$ for Gaussian basis functions [S1].
*   $n$: Threshold for maximum RBFs per cell. Controls the trade-off between accuracy and performance [S1].

**Edge Cases and Pitfalls:**
*   **Linear Artifacts:** With very small values of $n$, linear interpolation of the stored error at cell corners may introduce linear artifacts [S1].

## Subtopics

### [RBF Encoding of Volume Data](14685-rbf-encoding-of-volume-data.md)
Encodes volumetric scalar data using a compact set of Radial Basis Functions (RBFs) to eliminate the need for large computational grids. It differs from sibling methods primarily in its reconstruction strategy: while splatting with varying footprint sizes is incompatible with hierarchical decomposition due to significant overlap of RBF influence regions, this method mandates a per-fragment procedural reconstruction approach. Choose it when memory bandwidth is a bottleneck and interactive procedural evaluation is preferred.

### [Interactive RBF Reconstruction via Volume Slicing](14698-interactive-rbf-reconstruction-via-volume-slicing.md)
Visualizes volumetric scalar data encoded as a weighted sum of RBFs by eliminating 3D texture storage. It sets itself apart from standard texture-based volume slicing by computing field values procedurally per fragment during 2D slice rasterization, allowing the encoding to remain hidden from the rendering pipeline. Choose it for arbitrary visualization algorithms like cutting planes or isosurfaces without precomputing textures.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Eliminates the need for large 3D texture maps; reduces CPU-to-GPU data transfer; allows interactive visualization of large datasets by evaluating only relevant RBFs per fragment [S1].
*   **Limitations:** Requires complex optimization during encoding; linear interpolation of error can introduce artifacts if $n$ is too small; not suitable for splatting-based rendering due to RBF overlap [S1].
*   **When to use:** Interactive visualization of large volumetric scalar fields where memory bandwidth is a bottleneck and on-the-fly reconstruction is acceptable [S1].
*   **When not to use:** When high accuracy is required without approximation (requires evaluating all RBFs, losing interactivity); when splatting-based rendering is preferred [S1].

## Background
The method was introduced by Jang, Weiler, Hopf, Huang, Ebert, Gaither, and Ertl in "Interactively Visualizing Procedurally Encoded Scalar Fields" [S1]. It builds on earlier work on RBF optimization [PFTV92] and pseudo-inverse methods [Alb72] [S1]. The approach leverages the programmability of the GPU fragment processor to perform on-the-fly reconstruction, eliminating the need for 3D texture storage [S1].

## Sources
[S1] Interactively Visualizing Procedurally Encoded Scalar Fields, https://doi.org/10.2312/vissym/vissym04/035-044, fetched 2026-10-26
