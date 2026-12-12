# Improved Order Independent Transparency for Opaque Kernels

## Overview
This method improves the rendering of opaque kernels by incorporating the contribution of the closest sample into the transparency accumulation, reducing transparency artifacts compared to standard Order Independent Transparency (OIT) [S1, unofficial]. It addresses the limitation of basic OIT, which introduces noticeable transparency artifacts in close-up views because it is not precise enough to distinguish pairs of neighboring kernels [S1, unofficial]. By re-introducing depth information via the closest sample, it avoids these artifacts while maintaining performance close to geometry instancing [S1, unofficial].

## How it works
The method combines a direct contribution from the closest kernel with a weighted average contribution from all other kernels.

**Inputs and Outputs:**
*   **Input:** A set of kernel clusters $\mathcal{C}_i$ for $i = 0 \dots N-1$. For each cluster, the color contribution $L_{\mathcal{C}_i}$ and the transparency values $T(\mathbf{p}_j)$ for all sample points $\mathbf{p}_j$ within the cluster [S1, unofficial]. The closest kernel sample $\mathbf{p}_f$ and its transparency $\alpha_f$ are identified using a depth test [S1, unofficial].
*   **Output:** The final color $L$ for the pixel [S1, unofficial].

**Data Structures:**
*   $N$: The number of kernel clusters or slices [S1, unofficial].
*   $\mathcal{C}_i^*$: The set of sample points in cluster $i$ [S1, unofficial].
*   $L_{\mathcal{C}_i}$: The accumulated color contribution from cluster $i$ [S1, unofficial].
*   $T(\mathbf{p}_j)$: The transparency at sample point $\mathbf{p}_j$ [S1, unofficial].
*   $\mathbf{p}_f$: The impulse (sample point) corresponding to the closest kernel [S1, unofficial].
*   $\alpha_f$: The transparency of the closest kernel [S1, unofficial].
*   $\tilde{K}(\mathbf{d}, \mathbf{p}_f)$: The kernel value at the closest sample point $\mathbf{p}_f$ with direction $\mathbf{d}$ [S1, unofficial].

**Parameters:**
*   $N$: Number of clusters. In the source experiments, 32 samples per ray per evaluated kernel were used [S1, unofficial].

**Steps:**
1. Identify the closest kernel sample $\mathbf{p}_f$ and its transparency $\alpha_f$ using a depth test [S1, unofficial].
2. Calculate the direct contribution of the closest kernel: $\tilde{K}(\mathbf{d}, \mathbf{p}_f) \alpha_f$ [S1, unofficial].
3. Compute the weighted average color of all other kernels by summing the color contributions $L_{\mathcal{C}_i}$ for all clusters $i=0 \dots N-1$ [S1, unofficial].
4. Compute the sum of transparencies for all sample points $\mathbf{p}_j$ in all clusters: $\sum_{i=0}^{N-1} \sum_{\mathbf{p}_j \in \mathcal{C}_i^*} T(\mathbf{p}_j)$ [S1, unofficial].
5. Divide the sum of color contributions by the sum of transparencies to get the average color [S1, unofficial].
6. Multiply this average color by the remaining opacity $(1 - \alpha_f)$ [S1, unofficial].
7. Sum the direct contribution from step 2 and the weighted average contribution from step 6 to get the final color $L$ [S1, unofficial].

**Formula:**
$$L \approx \tilde{K}(\mathbf{d}, \mathbf{p}_f) \alpha_f + \left( \frac{\sum_{i=0}^{N-1} L_{\mathcal{C}_i}}{\sum_{i=0}^{N-1} \sum_{\mathbf{p}_j \in \mathcal{C}_i^*} T(\mathbf{p}_j)} \right) (1 - \alpha_f) \quad (1)$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_color(closest_kernel_value, closest_transparency, cluster_colors, cluster_transparencies):
    """
    Computes the final color using Improved OIT for Opaque Kernels.
    
    Args:
        closest_kernel_value (float): K(d, p_f), the kernel value at the closest sample.
        closest_transparency (float): alpha_f, the transparency of the closest kernel.
        cluster_colors (list of float): L_C_i, color contributions for each cluster i.
        cluster_transparencies (list of list of float): T(p_j) for each sample point in each cluster.
        
    Returns:
        float: L, the final color.
    """
    # Step 1: Direct contribution of the closest kernel
    direct_contribution = closest_kernel_value * closest_transparency
    
    # Step 2: Sum of color contributions from all other clusters
    sum_color = sum(cluster_colors)
    
    # Step 3: Sum of transparencies from all sample points in all clusters
    sum_transparency = 0.0
    for cluster_trans in cluster_transparencies:
        for t in cluster_trans:
            sum_transparency += t
            
    # Handle division by zero if no other transparencies exist
    if sum_transparency == 0:
        average_color = 0.0
    else:
        # Step 4: Weighted average color of all other kernels
        average_color = sum_color / sum_transparency
        
    # Step 5: Multiply by remaining opacity
    remaining_opacity_contribution = average_color * (1.0 - closest_transparency)
    
    # Step 6: Sum direct and average contributions
    final_color = direct_contribution + remaining_opacity_contribution
    
    return final_color
```

**Edge Cases and Pitfalls:**
*   If the sum of transparencies is zero, the average color term is undefined. The pseudocode handles this by setting the average color to 0.0 [G].
*   The method relies on the correct identification of the closest kernel $\mathbf{p}_f$ via a depth test [S1, unofficial].
*   The method assumes that the closest kernel's contribution is distinct from the "average" contribution of the rest [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires summing over all clusters and sample points, which is $O(N \cdot S)$ where $N$ is the number of clusters and $S$ is the average number of samples per cluster [S1, unofficial].
*   **Memory Complexity:** Requires storing color and transparency accumulators for each cluster and sample point [S1, unofficial].
*   **Performance:** The method runs at roughly half the framerate of geometry instancing [S1, unofficial]. In experiments, it achieved 5 to 60+ fps depending on kernel density and viewpoint, with specific examples like 400k impulses running at approximately 1.5 fps [S1, unofficial]. Geometry instancing offered 60 fps for 800k kernels and 3 fps for 10M kernels [S1, unofficial].
*   **Strengths:** Avoids aliasing artifacts (z-fighting) associated with geometry instancing [S1, unofficial]. Handles semi-transparency, which geometry instancing cannot [S1, unofficial]. Reduces transparency artifacts in close-up views compared to basic OIT [S1, unofficial].
*   **Limitations:** Performance is lower than geometry instancing [S1, unofficial].
*   **When to use:** When rendering opaque kernels where depth sorting is too expensive or storage-intensive, and basic OIT produces visible artifacts [S1, unofficial]. When semi-transparency is required but geometry instancing is insufficient due to aliasing [S1, unofficial].
*   **When not to use:** When maximum performance is critical and aliasing artifacts are acceptable (use geometry instancing) [S1, unofficial].

## Background
The method was proposed as a compromise between geometry instancing and basic OIT to render procedural noise models composed of opaque kernels [S1, unofficial]. The authors noted that while geometry instancing was fast, it suffered from z-fighting and could not handle semi-transparency [S1, unofficial]. Basic OIT was faster than depth-sorted methods but introduced transparency artifacts [S1, unofficial]. This improved OIT method was proposed as a compromise, offering better visual quality than basic OIT for opaque kernels while maintaining reasonable performance [S1, unofficial].

## Sources
[S1] Volumetric Spot Noise for Procedural 3D Shell Texture Synthesis, https://hal.science/hal-02413269v1, fetched 2026-10-26 (unofficial)
