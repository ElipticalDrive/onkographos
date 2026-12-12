# Contribution-based ordering

Also called: Contribution score, Contribution-based progressive rendering, Euclidean distance from center, Gcontr, PRoGS Contribution Metric

## Overview
Contribution-based ordering is a method for prioritizing 3D Gaussian Splatting (3DGS) primitives based on their visual importance to the scene, enabling progressive rendering where high-contribution splats are loaded and rendered first [S1]. It differs from viewport-independent baselines like Global Significance Score (GSG) sorting by calculating a metric derived from the actual rendering contribution of each Gaussian across training views, ensuring that the most impactful primitives for scene reconstruction are transmitted first [S1, S2].

## How it works
**Inputs:** A trained set of $M$ 3D Gaussians, each defined by position $\mathbf{x}$, covariance matrix $\Sigma$, opacity $\alpha$, and spherical harmonics coefficients for color $c$ [G]. A set of training viewpoints $V$ [S1].
**Outputs:** A sorted list of Gaussian IDs ordered by descending contribution score [S1].

**Data Structures:**
*   **Contribution Map:** A dictionary or array mapping Gaussian ID to a scalar float value $B_{id}$ [S1].
*   **Pixel Contribution Buffer:** For each pixel in each training view, store the top $K$ contributing Gaussian IDs and their weights $T_i \alpha_i$ [S1].

**Steps:**

1.  **Render Training Views:** Render all training viewpoints $V$ using the standard 3DGS volume rendering equation [S1].
2.  **Calculate Pixel Contribution:** For each pixel $p$ in each view $v$, identify the $N$ overlapping Gaussians. Calculate the transmittance $T_i$ and the contribution weight for each Gaussian $i$:
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    $$ \text{Contribution}_{i,p,v} = T_i \alpha_i $$
    where $\alpha_j$ is the opacity of the $j$-th Gaussian in the depth-sorted order overlapping pixel $p$ [S1].
3.  **Aggregate Global Contribution:** Sum the contributions of each Gaussian across all pixels and all views to compute the total bid $B_{id}$ for each Gaussian ID:
    $$ B_{id} = \sum_{v \in V} \sum_{p \in P} (T_{id} \alpha_{id}) $$
    where $P$ is the set of all pixels in view $v$ [S1].
4.  **Refinement (Optional Octree):** To prevent bias towards densely captured areas, insert Gaussians into an octree. Selecting the top contributing Gaussians per leaf node results in the splats being more evenly spread across the scene [S1].
5.  **Sorting:** Sort all Gaussians by $B_{id}$ in descending order [S1].

**Alternative Metric (Euclidean Distance):**
If rendering all views is computationally prohibitive, a proxy metric $G_{contr}$ can be used, defined as the Euclidean distance from the Gaussian center to the scene center $(0,0,0)$ [S1]:
$$ G_{contr} = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2 + (z_2 - z_1)^2} $$
where $(x_1, y_1, z_1) = (0,0,0)$ and $(x_2, y_2, z_2)$ is the Gaussian center [S1]. The rendering-based approach outperforms this Euclidean distance metric [S1].

**Parameters:**
*   $K$: The number of highest contributing Gaussians per pixel considered for ordering. Typical value: 20 [S1].
*   Octree Depth: If using octree refinement, typical depth is 3 [S1].

**Pitfalls:**
*   **Large Splat Bias:** Large splats contributing to multiple pixels inherently receive higher scores and are sent first. Smaller splats are disadvantaged because each pixel's contribution is capped at 1, requiring small splats to have a large total contribution to receive a high score [S1]. This is considered desired behavior as large splats define the coarse structure [S1].
*   **Density Bias:** Without octree refinement, Gaussians in densely captured areas receive higher scores simply because they are seen more often, potentially under-reconstructing sparsely captured parts [S1].

## Subtopics

### [Contribution-based compression integration](8785-contribution-based-compression-integration.md)
Integrates contribution-based ordering into compression pipelines (e.g., Niedermayr et al.) to improve Time to First Paint (TFP) by streaming high-contribution primitives first. It ensures that spatial or Morton ordering for storage efficiency does not overwrite the semantic importance ordering derived from rendering contribution.

### Global Significance Score (GSG) Sorting
A baseline method that sorts Gaussian splats by their Global Significance Score (GSG) from LightGaussians, progressively retrieving them during download [S2]. Unlike contribution-based ordering, GSG is viewport-independent and does not adjust to the user's current viewing direction [S2]. This results in poor visual quality for scenes with limited splats, as selection is not determined by view-dependence [S2].

## Operating characteristics
*   **Time Complexity:** $O(M \cdot V \cdot N)$, where $M$ is the number of Gaussians, $V$ is the number of training views, and $N$ is the average number of overlapping Gaussians per pixel [G]. The aggregation step is $O(M \cdot V \cdot P)$, where $P$ is pixels per view [G].
*   **Memory Complexity:** $O(M)$ to store the contribution scores [G]. Additional memory required for rendering buffers is proportional to the resolution of training views [G].
*   **Strengths:** Significantly improves perceptual quality during progressive loading compared to viewport-independent methods [S1, S2]. Outperforms Euclidean distance from center metrics [S1].
*   **Limitations:** Requires rendering all training views to compute accurate scores, which is computationally expensive for large scenes [S1]. Large splats dominate the ordering, potentially delaying the appearance of fine details [S1].
*   **When to use:** When progressive rendering or streaming is required, and the computational cost of pre-computing contribution scores is acceptable [S1].
*   **When not to use:** When viewport-dependent dynamic ordering is needed (use L3GS instead) or when pre-computation time is strictly limited [S2].

## Background
Originated in the PRoGS (Progressive Rendering of Gaussian Splats) paper [S1], which adapted the contribution metric previously used in EAGLES for pruning during training to post-training ordering for progressive streaming [S1]. The method was developed to address the need for efficient delivery of 3D Gaussian Splats over networks, allowing clients to render a qualitative approximation of the scene with minimal data [S1].

## Sources
[S1] PRoGS: Progressive Rendering of Gaussian Splats, https://doi.org/10.1109/wacv61041.2025.00308, fetched 2026-10-26
[S2] L3GS: Layered 3D Gaussian Splats for Efficient 3D Scene Delivery, https://doi.org/10.1145/3680207.3723485, fetched 2026-10-27
