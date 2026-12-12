# RBF Volume Encoding and Adaptive Octree Spatial Decomposition

Also called: Adaptive Octree for RBFs, RBF Encoding

## Overview
This method encodes volumetric scalar data as a weighted sum of Radial Basis Functions (RBFs) to eliminate the need for large computational grids and reduce CPU-to-GPU data transfer bottlenecks [S1]. It differs from sibling methods like [Interactive RBF Reconstruction via Volume Slicing](14698-interactive-rbf-reconstruction-via-volume-slicing.md) primarily in its reconstruction strategy: while splatting with varying footprint sizes is incompatible with hierarchical decomposition due to significant overlap of RBF influence regions, this method mandates a per-fragment procedural reconstruction approach [S1].

## How it works
**Inputs:** A set of volumetric scalar data points $(x_j, y_j, z_j, v_j)$ [S1].
**Outputs:** An adaptive octree data structure containing lists of RBF parameters (centers, widths, weights) and error bounds, plus the RBF parameters themselves stored in textures or memory [S1].

**Data Structures:**
1. **RBF Parameter Set:** A list of basis functions. Each function $i$ is defined by center $\mathbf{c}_i$, width $\sigma_i$, weight $w_i$, and a global bias $\mu$ [S1].
2. **Adaptive Octree Node:** Contains a bounding box, a list of indices pointing to relevant RBFs from the global set, and error values stored at the 8 corner points of the cell for interpolation [S1]. Child pointers are used if not a leaf.

**Algorithm Steps:**

1. **RBF Encoding (Approximation):** The goal is to find weights $w_i$, widths $\sigma_i$, and bias $\mu$ such that the RBF sum approximates the input data within a tolerance [S1].
   $$ f(\mathbf{x}) = \sum_{i=1}^{N} w_i \phi_i(\mathbf{x}) + \mu $$
   where $\phi_i(\mathbf{x})$ is the basis function (e.g., Gaussian) [S1].
   * Initialize RBF centers at input data points [G].
   * Compute encoding errors: $e_j = v_j - f(\mathbf{p}_j)$ for all input points $j$ [S1].
   * Minimize the sum squared error $\sum e_j^2$ using the Levenberg-Marquardt method for nonlinear optimization of widths $\sigma_i$ [S1].
   * Compute individual RBF weights $w_i$ and global bias $\mu$ by minimizing the sum squared error using the Pseudo-inverse method (linear least squares) [S1].
   * Repeat adding RBFs in clusters with the largest errors until the user-specified error criteria is satisfied [S1].

2. **Radius of Influence Calculation:** For each Gaussian basis function $i$, calculate its radius of influence $r_i$ [S1].
   $$ r_i = \sigma_i \sqrt{2 \ln \left( \frac{|w_i|}{\epsilon} \right)} $$
   where $\epsilon$ is a user-defined error tolerance [S1].

3. **Adaptive Octree Construction:**
   * Create an octree covering the volume domain [G].
   * Use non-uniform spatial subdivision based on basis function center locations [S1].
   * For each cell, determine the list of contributing basis functions by checking if their radius of influence $r_i$ intersects the cell [S1].
   * **Termination Condition:** Subdivision stops when the number of basis functions per cell is less than a threshold $n$ (maximum RBFs per cell), or when further subdivision does not significantly reduce the number of basis functions for the eight children cells [S1].

4. **Error Estimation and Storage:**
   * For each leaf cell, identify the $n$ most significant basis functions (largest weights or contributions) [S1].
   * Calculate the error introduced by ignoring the remaining basis functions for any point within that cell [S1].
   * Store this error value at each of the 8 corner points of the cell in the cell data structure [S1].

5. **Interactive Reconstruction (Rendering):**
   * Rasterize 2D slices of the volume [S1].
   * For each fragment, determine which octree leaf cell contains the sample point [G].
   * Retrieve the list of relevant RBFs for that cell [S1].
   * Evaluate the RBF sum for the fragment's position [S1].
   * Interpolate the pre-computed error values from the cell corners to estimate the error bound for the fragment [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def encode_volume(data_points, epsilon, max_error):
    rbf_list = []
    centers = [p[:3] for p in data_points] # Initialize RBF centers at input data points [G]
    
    while True:
        errors = []
        for p, v in data_points:
            approx = evaluate_rbf_sum(p, rbf_list)
            errors.append((v - approx)**2)
        
        if sum(errors) < max_error:
            break
            
        max_err_idx = max(range(len(errors)), key=lambda k: errors[k])
        p_max, v_max = data_points[max_err_idx]
        
        # Optimize width using Levenberg-Marquardt method [S1]
        sigma = optimize_width(p_max, rbf_list, data_points)
        
        # Compute weights and bias using Pseudo-inverse method [S1]
        weights = compute_pseudo_inverse_weights(rbf_list, data_points)
        
        rbf_list.append({
            'center': p_max,
            'sigma': sigma,
            'weight': weights[-1]
        })
        
    return rbf_list

def evaluate_rbf_sum(point, rbf_list):
    val = 0.0
    for rbf in rbf_list:
        dist_sq = sum((point[k] - rbf['center'][k])**2 for k in range(3))
        val += rbf['weight'] * math.exp(-dist_sq / (2 * rbf['sigma']**2))
    return val

def optimize_width(center, rbf_list, data_points):
    # Levenberg-Marquardt nonlinear optimization for sigma [S1]
    # Standard implementation omitted; sources do not provide details.
    return 1.0 

def compute_pseudo_inverse_weights(rbf_list, data_points):
    # Linear least squares / pseudo-inverse to compute w_i and mu [S1]
    # Standard implementation omitted; sources do not provide details.
    return [1.0] * len(rbf_list)

def calculate_radius(rbf, epsilon):
    w = rbf['weight']
    sigma = rbf['sigma']
    if abs(w) <= epsilon:
        return 0.0
    return sigma * math.sqrt(2 * math.log(abs(w) / epsilon))

def subdivide(bbox):
    # Splits a 3D bounding box [min_pt, max_pt] into 8 children octants
    min_p, max_p = bbox
    mid = [(min_p[k] + max_p[k]) / 2 for k in range(3)]
    children = []
    for i in range(8):
        new_min = [min_p[k] if (i & (1 << k)) == 0 else mid[k] for k in range(3)]
        new_max = [mid[k] if (i & (1 << k)) == 0 else max_p[k] for k in range(3)]
        children.append((new_min, new_max))
    return children

def intersects_sphere_box(center, radius, bbox):
    min_p, max_p = bbox
    closest = [max(min_p[k], min(center[k], max_p[k])) for k in range(3)]
    dist_sq = sum((center[k] - closest[k])**2 for k in range(3))
    return dist_sq <= radius**2

def calculate_cell_error_bounds(cell, rbf_list, n_threshold):
    corners = get_corners(cell['bbox'])
    errors = []
    for corner in corners:
        full_val = evaluate_rbf_sum(corner, rbf_list)
        relevant = [rbf_list[i] for i in cell['relevant_rbf_indices']]
        top_n = sorted(relevant, key=lambda r: abs(r['weight']), reverse=True)[:n_threshold]
        approx_val = evaluate_rbf_sum(corner, top_n)
        errors.append(abs(full_val - approx_val))
    return errors

def get_corners(bbox):
    min_p, max_p = bbox
    corners = []
    for i in range(8):
        pt = [min_p[k] if (i & (1 << k)) == 0 else max_p[k] for k in range(3)]
        corners.append(pt)
    return corners

def build_octree(rbf_list, domain_bounds, n_threshold, epsilon):
    root = {'bbox': domain_bounds, 'children': [], 'relevant_rbf_indices': [], 'error_corners': [0.0]*8}
    queue = [root]
    
    while queue:
        node = queue.pop(0)
        
        relevant_rbf_indices = []
        for i, rbf in enumerate(rbf_list):
            r = calculate_radius(rbf, epsilon)
            if intersects_sphere_box(rbf['center'], r, node['bbox']):
                relevant_rbf_indices.append(i)
        
        node['relevant_rbf_indices'] = relevant_rbf_indices
        
        # Termination: less than n RBFs or subdivision doesn't significantly reduce count [S1]
        if len(relevant_rbf_indices) < n_threshold:
            node['error_corners'] = calculate_cell_error_bounds(node, rbf_list, n_threshold)
            continue
            
        node['children'] = subdivide(node['bbox'])
        for child in node['children']:
            queue.append(child)
            
    return root

def find_leaf_cell(node, point):
    if not node['children']:
        return node
    for child in node['children']:
        if point_in_bbox(point, child['bbox']):
            return find_leaf_cell(child, point)
    return node

def point_in_bbox(point, bbox):
    min_p, max_p = bbox
    return all(min_p[k] <= point[k] <= max_p[k] for k in range(3))

def interpolate_error(cell, point):
    # Trilinear interpolation of error_corners [G]
    corners = get_corners(cell['bbox'])
    errors = cell['error_corners']
    t = [(point[k] - cell['bbox'][0][k]) / (cell['bbox'][1][k] - cell['bbox'][0][k]) for k in range(3)]
    val = 0.0
    for i in range(8):
        weight = 1.0
        for k in range(3):
            weight *= t[k] if (i & (1 << k)) else (1 - t[k])
        val += weight * errors[i]
    return val

def render_slice(slice_plane, octree_root, rbf_list):
    for fragment in slice_plane.fragments:
        cell = find_leaf_cell(octree_root, fragment.position)
        relevant = [rbf_list[i] for i in cell['relevant_rbf_indices']]
        value = evaluate_rbf_sum(fragment.position, relevant)
        error_bound = interpolate_error(cell, fragment.position)
        yield fragment.position, value, error_bound
```

**Parameters:**
*   $\epsilon$: User-defined error tolerance used to calculate the radius of influence for Gaussian basis functions [S1].
*   $n$: Threshold for maximum RBFs per cell. Controls the trade-off between rendering speed and accuracy [S1].
*   Max Error: User-specified error criteria for the encoding phase [S1].

**Edge Cases and Pitfalls:**
*   **Linear Artifacts:** With very small values of $n$, linear interpolation of the stored error bounds may introduce linear artifacts [S1].
*   **Precision:** The radius formula requires $|w_i| > \epsilon$ to avoid domain errors in the logarithm [S1].
*   **Overlap:** RBF influence regions overlap significantly, which is why standard splatting is incompatible with the hierarchical decomposition; per-fragment evaluation is required [S1].

## Subtopics

### [RBF Encoding of Volume Data](14685-rbf-encoding-of-volume-data.md)
Focuses on the compact encoding of scalar data using RBFs to eliminate computational grids. It differs by emphasizing the elimination of CPU-to-GPU transfer bottlenecks and mandates per-fragment procedural reconstruction.

### [Interactive RBF Reconstruction via Volume Slicing](14698-interactive-rbf-reconstruction-via-volume-slicing.md)
Focuses on visualizing RBF-encoded data by eliminating 3D texture storage. It sets itself apart by using the GPU fragment processor for on-the-fly reconstruction during 2D slice rasterization, supporting arbitrary visualization algorithms like cutting planes.

## Operating characteristics
*   **Time Complexity:** Encoding is computationally expensive due to iterative optimization (Levenberg-Marquardt) and pseudo-inverse calculations [S1]. Rendering is $O(K)$ per fragment, where $K$ is the number of relevant RBFs in the leaf cell (bounded by $n$) [S1].
*   **Memory Complexity:** Storage is proportional to the number of RBFs $N$ plus the octree size [S1].
*   **Strengths:** Eliminates large texture memory requirements; allows interactive visualization of large datasets by transferring only RBF parameters; adaptive resolution via octree reduces evaluation count [S1].
*   **Limitations:** Encoding is computationally intensive; linear interpolation of error bounds can cause artifacts if $n$ is too small; not suitable for highly discontinuous data without many RBFs [S1].
*   **When to use:** Interactive visualization of large scalar fields where texture memory is limited or transfer bandwidth is a bottleneck [S1].
*   **When not to use:** When high accuracy is required without approximation errors, or for data with sharp discontinuities that require many RBFs [S1].

## Background
The method was introduced by Jang, Weiler, Hopf, Huang, Ebert, Gaither, and T. Ertl in the paper "Interactively Visualizing Procedurally Encoded Scalar Fields" (2004) [S1]. It builds on earlier work using RBFs for scalar field representation [S1]. The approach was developed to address the limitations of texture-based volume rendering, specifically the high memory usage and data transfer costs associated with large 3D textures [S1].

## Sources
[S1] Interactively Visualizing Procedurally Encoded Scalar Fields, https://doi.org/10.2312/vissym/vissym04/035-044, fetched 2026-10-26
