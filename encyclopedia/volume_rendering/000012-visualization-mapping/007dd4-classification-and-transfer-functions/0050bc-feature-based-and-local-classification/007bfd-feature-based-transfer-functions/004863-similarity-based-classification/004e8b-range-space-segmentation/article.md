# Range-Space Segmentation

Also called: Function Field Visualization via Range-Space Segmentation, Function-space distance segmentation, Range-Space Segmentation Visualization

## Overview
Range-Space Segmentation is a technique for visualizing and analyzing function field data by projecting multidimensional functions defined at spatial points into scalar fields based on their distance to a set of exemplar functions [S1, unofficial]. It solves the problem of interpreting high-dimensional spectral or temporal data by creating a segmentation that combines a distance field and an integer-valued classification field, allowing for direct volume rendering or surface extraction [S1, unofficial]. Unlike Multidimensional Scaling (MDS), which loses spatial layout, this method preserves the original spatial structure of the data while segmenting it based on functional similarity [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A function field $V$ defined over a spatial domain $\mathbb{R}^n$, where each point $\mathbf{p}$ has an associated function $f_\mathbf{p}$ [S1, unofficial].
*   **Input:** An ordered set of $m$ exemplar functions $M = (f_1, f_2, \dots, f_m)$ selected by the user via spatial probes or data statistics [S1, unofficial].
*   **Input:** A similarity metric $\|\cdot\|$ [S1, unofficial].
*   **Output:** A multi-function scalar distance field $S^*$ and an integer-valued classification field $L$, both defined on $\mathbb{R}^n$ [S1, unofficial].

**Data Structures**
*   **Function Field:** A grid or unstructured mesh where each vertex/node stores a vector of values representing the function $f_\mathbf{p}$ [S1, unofficial].
*   **Exemplar Set $M$:** A list of $m$ vectors, each of the same dimension as the functions in the field [S1, unofficial].
*   **Distance Fields ($S_{f_i}$):** $m$ scalar fields, one for each exemplar $f_i \in M$ [S1, unofficial].
*   **Classification Field ($L$):** An integer field storing the index $i \in \{1, \dots, m\}$ of the closest exemplar [S1, unofficial].
*   **Multi-function Distance Field ($S^*$):** A scalar field storing the minimum distance value [S1, unofficial].

**Algorithm Steps**
1.  **Define Metric:** Choose a distance metric $\|f - g\|$ to measure similarity between functions [S1, unofficial].
2.  **Select Exemplars:** The user specifies $m$ exemplar functions $M = \{f_1, \dots, f_m\}$, often by placing spatial probes in the domain; the function at probe location $\mathbf{p}_j$ becomes $f_j$ [S1, unofficial].
3.  **Compute Distance Fields:** For each exemplar $f_i \in M$ and for every spatial point $\mathbf{p}$ in the domain, calculate the distance $d_i(\mathbf{p}) = \| f_i - f_\mathbf{p} \|$ [S1, unofficial]. The multi-function distance field $S^*$ is formed by taking the minimum across all exemplars, either by storing all intermediate fields first or by computing the minimum sequentially per point [S1, unofficial].
4.  **Compute Classification Field ($L$):** For every spatial point $\mathbf{p}$, find the index of the exemplar that produced the minimum distance: $L(\mathbf{p}) = \arg \min_{i \in \{1, \dots, m\}} \| f_i - f_\mathbf{p} \|$ [S1, unofficial].
5.  **Visualization:**
    *   **Volume Rendering:** Define a list of transfer functions $T = \{t_1, \dots, t_m\}$, one for each exemplar [S1, unofficial]. For a sample at $\mathbf{p}$, determine the transfer function $t_{L(\mathbf{p})}$ based on the classification field [S1, unofficial]. Apply this transfer function to the scalar value $S^*(\mathbf{p})$ to determine color and opacity: $\text{color}(\mathbf{p}) = t_{L(\mathbf{p})}(S^*(\mathbf{p}))$ [S1, unofficial].
    *   **Surface Extraction:** To extract boundaries between features, perform isosurfacing on the classification field $L$ [S1, unofficial]. For $m=2$, use an isovalue of 0.5 with standard Marching Cubes [S1, unofficial]. For $m>2$, use multi-label segmentation algorithms (e.g., multi-label Marching Cubes, Dual Contouring) [S1, unofficial].

**Formulas**
*   **Weighted Euclidean Metric (Continuous):** $\| f \| = \left( \int_I w(x) f(x)^2 \, dx \right)^{1/2}$, where $I$ is the closed interval of the functional domain and $w(x)$ is a weight function [S1, unofficial].
*   **Weighted Euclidean Metric (Discrete):** $\| f \| = \left( \sum_{j=1}^{D} w_j f_j^2 \right)^{1/2}$, where $f$ is represented by $D$ samples $(f_1, \dots, f_D)$ and $w_j$ are weights (denoted as $m$ in the source) [S1, unofficial].
*   **Distance between functions:** $\| f - g \|$ is computed using the chosen metric [S1, unofficial].
*   **Scalar Field for single exemplar $f$:** $S_f : \mathbf{p} \in \mathbb{R}^n \rightarrow \| f - f_\mathbf{p} \|$ [S1, unofficial].
*   **Multi-function Scalar Distance Field:** $S^* : \mathbf{p} \in \mathbb{R}^n \rightarrow \min_{i \in \{1, \dots, m\}} \| f_i - f_\mathbf{p} \|$ [S1, unofficial].

**Parameters**
*   **$m$ (Number of Exemplars):** Typically large, ranging from tens to hundreds of samples per data point [S1, unofficial].
*   **Weights ($w_j$):** If constant, the segmentation corresponds to a Voronoi tessellation of the range-space [S1, unofficial].
*   **Transfer Functions:** Usually 1D, but 2D, multidimensional, or local transfer functions may be used [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Voronoi Tessellation:** If the weight function/vector is constant, the resulting segmentation is a Voronoi tessellation of the function space [S1, unofficial].
*   **Interactive Latency:** When a user modifies a single exemplar (e.g., moves a probe), only one distance field $S_{f_i}$ changes [S1, unofficial]. The remaining $m-1$ fields are unchanged [S1, unofficial]. The latency is $S + S^*$, where $S$ is the time to compute one single-function distance field and $S^*$ is the time to combine all fields [S1, unofficial].
*   **Metric Choice:** The choice of distance metric (e.g., Earth Mover’s Distance, Chang’s spectral distance) significantly impacts segmentation results [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def weighted_euclidean_distance(a, b, weights):
    """Computes the weighted Euclidean distance between two vectors a and b."""
    return math.sqrt(sum(w * (x - y) ** 2 for w, x, y in zip(weights, a, b)))

def range_space_segmentation(data, exemplars, weights):
    """
    Computes range-space segmentation for a function field.
    
    Args:
        data: list of lists, shape (N, D). Each inner list is a function f_p.
        exemplars: list of lists, shape (m, D). Each inner list is an exemplar f_i.
        weights: list of floats, shape (D,). Weights for the distance metric.
        
    Returns:
        S_star: list of floats, shape (N,). Multi-function scalar distance field.
        L: list of ints, shape (N,). Integer classification field (indices 0 to m-1).
    """
    N = len(data)
    m = len(exemplars)
    D = len(weights)
    
    S_star = [float('inf')] * N
    L = [-1] * N
    
    for i in range(m):
        f_i = exemplars[i]
        for p in range(N):
            f_p = data[p]
            dist = weighted_euclidean_distance(f_i, f_p, weights)
            if dist < S_star[p]:
                S_star[p] = dist
                L[p] = i
                
    return S_star, L
```

## Subtopics

### [Feature Query](13751-feature-query.md)
Identifies spatial regions in a function field where 1-dimensional functions are similar. It pares down large scientific datasets by identifying regions of interest via user-specified selection queries, constraining computational complexity to the number of returned items rather than processing the whole dataset.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Performance testing on an Apple MacBook Pro (2.33 GHz Intel Core 2 Duo, 2 GB memory, ATI Radeon X1600) shows interactive speeds: hyperspectral imagery segmentation took 336 ms total (80 ms for $S$, 16 ms for $S^*$) [S1, unofficial]. H2O Aerosol (National) data took 51 ms total (20 ms for $S$, 11 ms for $S^*$) [S1, unofficial]. SO4 Aerosol (CRPAQS) data took 104 ms total (27 ms for $S$, 23 ms for $S^*$) [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The method stores $m$ distance fields if computed naively, or computes the minimum on the fly [S1, unofficial]. The output fields $S^*$ and $L$ require storage proportional to the number of spatial points [S1, unofficial].
*   **Interactive Latency:** Modifying a single probe (exemplar) only requires recomputing one distance field $S$ and combining it ($S^*$), resulting in latency $S + S^*$, which is significantly faster than recomputing the entire segmentation [S1, unofficial].
*   **Strengths:** Preserves spatial layout; interactive; flexible metric choice; supports time-varying fields by treating time as an additional dimension in the probe space ($\mathbb{R}^n \times T$) [S1, unofficial].
*   **Limitations:** Performance depends on the number of exemplars $m$ and function dimension $D$; choice of metric and exemplars is user-dependent and critical for meaningful results [S1, unofficial].

## Background
Range-Space Segmentation was introduced as a method for interactive visualization of function field data, such as hyperspectral imagery and particulate pollution data [S1, unofficial]. It addresses the limitations of dimension reduction techniques like Multidimensional Scaling (MDS), which lose spatial context [S1, unofficial]. The method allows users to define exemplars via spatial probes, creating a segmentation that can be visualized using standard volume rendering or surface extraction techniques [S1, unofficial]. It has been applied to datasets including hyperspectral imagery of Moffett Field and San Francisco Bay, and time-varying 3D function fields of H2O and SO4 aerosol concentrations [S1, unofficial].

## Sources
[S1] Scientific visualization techniques for volume fraction data and function fields, https://escholarship.org/uc/item/41x9x1gm, fetched 2026-10-27 (unofficial)
