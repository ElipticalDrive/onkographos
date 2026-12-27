# Multi Resolution Alpha Blending
## Overview
Multi Resolution Alpha Blending is a per-pixel accumulation strategy used in hierarchical point-based volume rendering to resolve depth ambiguity and occlusion across multiple resolution levels [S1]. It solves the problem of correctly blending fragments from points at different hierarchical depths that project to the same screen pixel [S1]. Unlike global sorting approaches, it employs per-pixel sorting limited to a fixed maximum list size, which optimizes for the high volume of small point sets typical in multi-resolution splatting [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of splatted points organized in a multi-resolution hierarchy (layers $l_0$ to $l_n$) [S1].
*   **Output:** A final color image $C_\Lambda$ [S1].

**Data Structures:**
*   **Per-Pixel Fragment Lists ($\Lambda_{l_i, x_i, y_i}$):** For each pixel $(x_i, y_i)$ and resolution layer $l_i$, a dynamic list stores fragments [S1].
*   **Fragment Element:** Contains depth $z$, color $c$, opacity $\alpha$, and an index $i$ referencing stored point data [S1].
*   **List Capacity:** Clamped to a maximum size of 16 elements [S1].

**Algorithm Steps:**

1.  **Fragment Collection:**
    For each point in the hierarchy, determine the pixels it covers [G]. For each covered pixel $(x, y)$, append the point's fragment to the per-pixel list $\Lambda_{l, x, y}$ [S1]. Points are written to multiple pixels [S1]. In implementations involving neural networks, a splatting pass may duplicate each point to store a pair of $(z, i)$ in each pixel's list [S1].

2.  **Depth Sorting (GPU-Friendly):**
    Sort each list $\Lambda_{l, x, y}$ by depth $z$ in front-to-back order [S1]. Lists are clamped to a maximum of 16 elements [S1]. The method uses warp-local sorting (32 threads) and shuffle-based bitonic sorts, iteratively replacing the last 16 elements with new unsorted fragments until all fragments are processed or the limit is reached [S1]. Sorting and accumulation are performed in the same pass because relevant elements reside in registers [S1].

3.  **Alpha Blending:**
    Compute the final color $C_\Lambda$ for each pixel using front-to-back alpha blending over the sorted fragments in $\Lambda$ [S1].

**Formulas:**

The final color $C_\Lambda$ is computed as [S1]:

$$
C_\Lambda = \sum_{m=1}^{|\Lambda|} T_m \cdot \alpha_m \cdot c_m
$$

The transmittance $T_m$ for fragment $m$ is defined as [S1]:

$$
T_m = \prod_{i=1}^{m-1} (1 - \alpha_i)
$$

Where:
*   $|\Lambda|$ is the number of fragments in the list (up to 16) [S1].
*   $m$ is the index of the current fragment in the sorted list (1-based) [S1].
*   $\alpha_m$ is the opacity of fragment $m$ [S1].
*   $c_m$ is the color of fragment $m$ [S1].
*   $\alpha_i$ is the opacity of fragment $i$ [S1].

**Parameters:**
*   **Max List Size:** 16 elements [S1].
*   **Minimum Weight:** To prevent contribution from disappearing for points at finer levels, a minimum weight contribution of $\epsilon = 0.25$ is ensured [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion in Dense Scenes:** In scenes with large deviations in point density, occlusion may not be correctly evaluated by subsequent neural networks if only fine-layer points are used [S1]. To mitigate this, points from coarser layers are included during blending, adding minimal cost (< 0.5ms) [S1].
*   **Precision:** The clamping to 16 elements is an approximation; however, no loss of quality was identified because the blending contribution of later points is very low [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_resolution_alpha_blending(points, image_width, image_height):
    # Lambda[layer][x][y] stores fragments as tuples (z, c, alpha, index)
    Lambda = [[[] for _ in range(image_width)] for _ in range(image_height)]

    # 1. Collect Fragments
    for layer_idx, layer_points in enumerate(points):
        for point in layer_points:
            # Determine pixels covered by point based on projected size [G]
            covered_pixels = [(point.x, point.y)]
            for (x, y) in covered_pixels:
                fragment = (point.z, point.color, point.opacity, point.id)
                Lambda[layer_idx][x][y].append(fragment)

    # 2. Sort and Blend
    final_image = [[0.0, 0.0, 0.0] for _ in range(image_height)]

    for layer_idx in range(len(points)):
        for x in range(image_width):
            for y in range(image_height):
                frag_list = Lambda[layer_idx][x][y]

                # GPU-friendly sorting: warp-local and shuffle-based bitonic sorts [S1]
                # Clamped to max 16 elements, replacing older entries when full
                frag_list.sort(key=lambda f: f[0])
                if len(frag_list) > 16:
                    frag_list = frag_list[:16]

                # 3. Alpha Blending
                T = 1.0
                color_sum = [0.0, 0.0, 0.0]

                for z, c, alpha, idx in frag_list:
                    # Contribution: T_m * alpha_m * c_m
                    color_sum = [color_sum[i] + T * alpha * c_val for i, c_val in enumerate(c)]

                    # Update transmittance: T_m = product(1 - alpha_i)
                    T *= (1.0 - alpha)

                    # Early exit if transmittance is negligible [G]
                    if T < 1e-6:
                        break

                final_image[y][x] = color_sum

    return final_image
```

## Subtopics

### [Neural Reconstruction Network](12121-neural-reconstruction-network.md)
A compact neural network that consolidates a feature image pyramid of $n$ layers into a single full-resolution image. It builds on Multi Resolution Alpha Blending by processing the renderer's multi-resolution output [G]. Unlike established hole-filling networks, it is smaller and more efficient because the underlying renderer autonomously fills gaps and generates smooth output via trilinear splatting, allowing the network to focus on high-quality texture reconstruction and minimal outlier removal.

## Operating characteristics
*   **Time Complexity:** Dominated by the per-pixel sorting step [S1].
*   **Memory Complexity:** Proportional to the number of pixels times the maximum list size (16) [S1].
*   **Performance:** Per-pixel sorting is faster than global sorting for this approach due to the higher amount and smaller sizes of points [S1].
*   **Strengths:** Handles depth ambiguity correctly; efficient GPU implementation; low memory overhead due to list clamping [S1].
*   **Limitations:** The clamping to 16 elements is an approximation; occlusion evaluation may fail in extreme density variations without coarse-layer inclusion [S1].

## Background
Multi Resolution Alpha Blending is a core component of the TRIPS (Trilinear Point Splatting for Real-Time Radiance Field Rendering) method [S1]. It was introduced to address the inefficiencies of global sorting in point-based radiance field rendering, specifically leveraging the characteristics of multi-resolution point hierarchies [S1].

## Sources
[S1] TRIPS: Trilinear Point Splatting for Real‐Time Radiance Field Rendering, https://doi.org/10.1111/cgf.15012, fetched 2026-10-27
