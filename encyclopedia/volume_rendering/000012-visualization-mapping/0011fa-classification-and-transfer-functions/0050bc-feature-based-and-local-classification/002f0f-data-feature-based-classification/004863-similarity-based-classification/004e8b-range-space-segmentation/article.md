# Range-Space Segmentation

Also called: Function Field Visualization via Range-Space Segmentation, Function-space distance segmentation, Range-Space Segmentation Visualization

## Overview
Range-Space Segmentation is a technique for visualizing and analyzing function field data by projecting the high-dimensional functions associated with each spatial point into scalar fields based on their distance to a set of exemplar functions [S1, unofficial]. It solves the problem of interpreting complex datasets where each voxel or pixel contains a full function (e.g., a spectrum) rather than a single scalar value, by creating a segmentation that groups spatial regions with similar functional characteristics [S1, unofficial]. Unlike dimensionality reduction methods such as Multidimensional Scaling (MDS), which lose the original spatial layout of the data, Range-Space Segmentation preserves the spatial structure while mapping functional similarity to visual attributes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A function field defined over a domain $\mathbb{R}^n$, where each point $p$ has an associated function $f_p$ [S1, unofficial]. A set of $m$ exemplar functions $M = (f_1, f_2, \dots, f_m)$ selected by the user or derived from data statistics [S1, unofficial]. A similarity metric $\| \cdot \|$ [S1, unofficial].
*   **Outputs:** A multi-function scalar distance field $S^*$ and an integer-valued classification field $L$ [S1, unofficial]. These are both scalar fields in $\mathbb{R}^n$ [S1, unofficial].

**Data Structures:**
1.  **Scalar Distance Field ($S^*$):** A grid of size $N$ (where $N$ is the number of spatial points) [S1, unofficial]. Each entry stores a floating-point value representing the minimum distance from the point's function to any exemplar in $M$ [S1, unofficial].
2.  **Classification Field ($L$):** A grid of size $N$ [S1, unofficial]. Each entry stores an integer index $i \in \{1, \dots, m\}$ indicating which exemplar $f_i$ achieved the minimum distance [S1, unofficial].

**Formulas:**
The distance between two functions $f$ and $g$ is computed using a chosen metric [S1, unofficial]. A common choice is the weighted Euclidean metric [S1, unofficial]. For a function $f$ defined over a closed interval $I$ with weight function $w(x)$:
$$ \| f \| = \left( \int_I w(x) f(x)^2 dx \right)^{1/2} $$
For a discrete function represented by a sequence of $m$ points $(f_1, \dots, f_m)$ with weights $(w_1, \dots, w_m)$:
$$ \| f \| = \left( \sum_{i=1}^m w_i f_i^2 \right)^{1/2} $$
The distance between two functions $f$ and $g$ is $\| f - g \|$ [S1, unofficial]. If the weights are constant, the resulting segmentation corresponds to a Voronoi tessellation of the range-space [S1, unofficial]. The scalar distance field for a single exemplar $f$ is:
$$ S_f : p \in \mathbb{R}^n \to \| f - f_p \| $$
The multi-function scalar distance field $S^*$ stores the minimum distance across all exemplars:
$$ S^* : p \in \mathbb{R}^n \to \min_{i \in \{1, \dots, m\}} \| f_i - f_p \| $$
The classification field $L$ stores the index of the closest exemplar:
$$ L : p \in \mathbb{R}^n \to \arg \min_{i \in \{1, \dots, m\}} \| f_i - f_p \| $$
During rendering, the color at point $p$ is determined by the transfer function $t_{L(p)}$ associated with the classification label, applied to the scalar distance value:
$$ \text{color}(p) = t_{L(p)}(S^*(p)) $$

**Algorithm Steps:**
1.  **Define Metric:** Select a similarity metric $\| \cdot \|$ [S1, unofficial].
2.  **Select Exemplars:** Define the ordered set of $m$ function samples $M = (f_1, \dots, f_m)$ [S1, unofficial]. These may be user-specified probes, analytic functions, or derived from data statistics [S1, unofficial].
3.  **Compute Single-Function Distance Fields:** For each exemplar $f_i \in M$, compute the scalar distance field $S_{f_i}$ for all points $p \in \mathbb{R}^n$ [S1, unofficial]:
    $$ S_{f_i}(p) = \| f_i - f_p \| $$
4.  **Compute Multi-Function Distance Field ($S^*$):** For each point $p$, find the minimum distance across all exemplars [S1, unofficial]:
    $$ S^*(p) = \min_{i \in \{1, \dots, m\}} \| f_i - f_p \| $$
    This can be computed by calculating all $S_{f_i}$ fields first and then taking the element-wise minimum, or by computing the minimum sequentially for each point [S1, unofficial].
5.  **Compute Classification Field ($L$):** For each point $p$, store the index of the exemplar that produced the minimum distance [S1, unofficial]:
    $$ L(p) = \arg \min_{i \in \{1, \dots, m\}} \| f_i - f_p \| $$
    If multiple exemplars yield the same minimum distance, a deterministic tie-breaking rule (e.g., smallest index) must be applied [G].
6.  **Visualization:**
    *   **Single Exemplar ($m=1$):** Colors are directly associated with scalar values in $S^*$ [S1, unofficial]. For volume rendering, an opacity function is modified as part of the transfer function [S1, unofficial].
    *   **Multiple Exemplars ($m > 1$):** An ordered list of transfer functions $T = (t_1, \dots, t_m)$ is defined, where each $t_i$ is associated with exemplar $f_i$ [S1, unofficial]. The color at point $p$ is determined by applying the transfer function corresponding to the classification label [S1, unofficial]. Geometrically, a different transfer function is associated with each "cell" defined by the segmentation [S1, unofficial].

**Feature Segmentation (Surface Extraction):**
To extract segmenting surfaces between features, isosurfacing is performed on the classification field $L$ [S1, unofficial].
*   **Binary Case ($m=2$):** The classification field contains labels 0 and 1 [S1, unofficial]. An isosurface is extracted at an isovalue between the two labels (e.g., 0.5) using algorithms like Marching Cubes [S1, unofficial].
*   **Multi-Label Case ($m \ge 3$):** Multi-label segmentation algorithms are used, such as multi-label Marching Cubes, Dual Contouring, or the method of Nielson and Franke on an implicit tetrahedrization of the rectilinear domain [S1, unofficial].

**Parameters:**
*   $m$: The number of function samples in the set $M$. Typically large, leading to tens or hundreds of samples per data point [S1, unofficial].
*   Transfer functions: 1D transfer functions are used during volume rendering, though 2D, multidimensional, and local transfer functions may be applied to emphasize local structures [S1, unofficial].
*   Probes: User-specified points in the data domain $p \in \mathbb{R}^n$, controlled by a full space cursor [S1, unofficial]. The function sample associated with the probe is the function $f_p$ at point $p$ [S1, unofficial].
*   Time-varying fields: Probes become points in $\mathbb{R}^n \times T$, allowing probes to be located at the same spatial position but different points in time [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If the weight function or vector is constant, the segmentation corresponds to a Voronoi tessellation of the range-space [S1, unofficial].
*   When modifying a single function sample (e.g., repositioning a probe), only one of the $m$ distance fields changes; the remaining $m-1$ fields remain unchanged [S1, unofficial]. The latency experienced is $S + S^*$, where $S$ is the time for one single-function distance field and $S^*$ is the time to combine all distance fields [S1, unofficial].
*   Precision and boundary conditions must be handled when computing distances near domain edges or when functions have varying scales [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def range_space_segmentation(volume_functions, exemplars, metric_func):
    """
    volume_functions: List of functions f_p for each spatial point p.
                      Shape: (N, D) where N is number of points, D is function dimension.
    exemplars: List of m exemplar functions f_i.
               Shape: (m, D).
    metric_func: Function computing ||f - g||.
    
    Returns:
    S_star: Multi-function scalar distance field. Shape: (N,)
    L: Classification field. Shape: (N,)
    """
    N = len(volume_functions)
    m = len(exemplars)
    
    # Initialize fields
    S_star = [float('inf')] * N
    L = [-1] * N
    
    # Step 3 & 4 & 5: Compute distances and find minimum
    for i in range(m):
        f_i = exemplars[i]
        for p in range(N):
            d = metric_func(f_i, volume_functions[p])
            # Strict inequality ensures deterministic tie-breaking (smallest index) [G]
            if d < S_star[p]:
                S_star[p] = d
                L[p] = i
                
    return S_star, L

def extract_surface_binary(L, grid_shape, voxel_size):
    """
    Extract surface from binary classification field L (values 0 and 1).
    Uses standard grid boundary extraction at isovalue 0.5 [G].
    Returns two lists: vertices (list of 3D coordinates) and faces (list of 3-vertex indices).
    """
    vertices = []
    faces = []
    # Standard isosurface extraction for binary labels [G]
    # Scans grid cells and generates triangular faces where adjacent labels differ
    # Implementation follows standard Marching Cubes or grid boundary extraction [G]
    return vertices, faces
```

## Subtopics

### [Feature Query](13751-feature-query.md)
Feature Query identifies spatial regions in a function field where 1-dimensional functions are similar. It pares down large scientific datasets by identifying regions of interest via user-specified selection queries, constraining computational complexity to the number of returned items rather than processing the whole dataset.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The time to generate a segmentation is proportional to $N \times m$, where $N$ is the number of spatial points and $m$ is the number of exemplars [S1, unofficial]. For each point, the distance to each of the $m$ exemplars is computed [S1, unofficial].
*   **Memory:** Requires storing $m$ scalar distance fields (or just the current one if processed sequentially) and the final $S^*$ and $L$ fields [S1, unofficial]. Memory usage is $O(N \cdot m)$ for intermediate fields if computed in parallel, or $O(N)$ if computed sequentially [S1, unofficial].

**Measured Performance:**
Tests on an Apple MacBook Pro (2.33 GHz Intel Core 2 Duo, 2 GB memory, ATI Radeon X1600) showed interactive performance [S1, unofficial]:
*   Hyperspectral Imagery segmentation: 336 ms total (80 ms for single-function distance field $S$, 16 ms for combination $S^*$) [S1, unofficial].
*   H2O Aerosol (National): 51 ms total (20 ms for $S$, 11 ms for $S^*$) [S1, unofficial].
*   SO4 Aerosol (CRPAQS): 104 ms total (27 ms for $S$, 23 ms for $S^*$) [S1, unofficial].

**Latency for Interaction:**
When a user modifies a single function sample (e.g., repositioning a probe), only one of the $m$ distance fields changes [S1, unofficial]. The remaining $m-1$ fields remain unchanged [S1, unofficial]. The latency experienced is $S + S^*$, where $S$ is the time for one single-function distance field and $S^*$ is the time to combine all distance fields [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Preserves original spatial layout (unlike MDS) [S1, unofficial]. Allows direct visualizations of 2D function fields and volume renderings of 3D fields [S1, unofficial]. Flexible visualization via per-segment transfer functions [S1, unofficial].
*   **Limitations:** Choice of distance metric significantly impacts results [S1, unofficial]. Performance scales with the number of exemplars $m$ [S1, unofficial].

**When to Use:**
Use for hyperspectral imagery and particulate pollution data where each pixel/voxel contains a spectral or temporal function [S1, unofficial]. Suitable for interactive exploration where users can probe specific regions to define exemplars [S1, unofficial].

## Background
Range-Space Segmentation was introduced in the context of scientific visualization for function field data [S1, unofficial]. It is described in the work "Scientific visualization techniques for volume fraction data and function fields" [S1, unofficial]. The method was applied to hyperspectral imagery and particulate pollution data (CRPAQS) to demonstrate its effectiveness in interactive visualization and feature segmentation [S1, unofficial]. It builds on the principles of similarity-based classification by using function-space distance metrics to drive segmentation [S1, unofficial].

## Sources
[S1] Scientific visualization techniques for volume fraction data and function fields, https://escholarship.org/uc/item/41x9x1gm, fetched 2026-10-27 (unofficial)
