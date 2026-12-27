# View Adapted Stepping Distances

Also called: Adaptive Stepping Distances, Adaptive Termination with Bilinear Interpolation, Jump Bilinear, View Adapted Stepping

## Overview
View Adapted Stepping Distances accelerates volume rendering by dynamically adjusting the ray marching step size $\Delta t$ so that sample points align with voxel cube faces, enabling bilinear interpolation instead of trilinear interpolation [S1]. Unlike standard methods that sample anywhere within a voxel cube requiring 8-neighbor lookups, this method reduces computational cost by approximately 50% per sample by using only 4 face-neighboring voxels [S1]. It builds on [Dynamic Sampling Distance Adjustment](20978-dynamic-sampling-distance-adjustment.md) by specifically tying the step size to the view direction to enforce geometric alignment for interpolation efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, volume data grid $V$, transfer function (opacity $\alpha$, color $C$) [S1].
*   **Output:** Composited color and opacity for the pixel [S1].

**Data Structures:**
*   **Volume Grid:** 3D array of scalar values [G].
*   **Ray State:** Current position $\mathbf{p}$, current voxel coordinates $(x, y, z)$, fractional offsets $(r_i, r_j)$ on the face [S1].

**Algorithm Steps:**

1.  **Determine Fastest Axis:** Identify the axis along which the ray travels the furthest for a given length. This is the axis with the largest absolute component in the direction vector $\mathbf{d} = (d_x, d_y, d_z)$ [S1]. Let this axis be $k \in \{x, y, z\}$ [S1].
    *   If $|d_x| \ge |d_y|$ and $|d_x| \ge |d_z|$, $k=x$ [S1].
    *   If $|d_y| \ge |d_x|$ and $|d_y| \ge |d_z|$, $k=y$ [S1].
    *   Otherwise, $k=z$ [S1].

2.  **Calculate Stepping Distance ($\Delta t$):** Scale the stepping distance so that the step along the fastest axis $k$ is exactly 1 unit in voxel space [S1].
    $$ \Delta t = \frac{1}{|d_k|} $$
    The actual Euclidean distance traveled varies between 1 (axis-aligned view) and $\sqrt{3}$ (view at 45 degrees to all axes) [S1].

3.  **Initialize Ray Position:** Adjust the ray start position to lie exactly on the voxel face perpendicular to the fastest axis $k$ [S1].
    *   Calculate the entry point into the volume [G].
    *   Determine the fractional offset of the entry point along the fastest axis [S1].
    *   Advance the ray by $\Delta t$ if necessary to snap the position of the fastest axis component to an integer boundary (face boundary) [S1].
    *   The fractional offsets $r_i$ and $r_j$ for the other two axes are preserved from the snapped position [S1].

4.  **Ray Marching Loop:** Iterate along the ray using the fast voxel traversal algorithm (e.g., Amanatides and Woo) with step size $\Delta t$ [S1].
    *   At each step, the sample point $\mathbf{p}$ lies on a face perpendicular to axis $k$ [S1].
    *   The coordinate along axis $k$ is an integer (face boundary) [S1].
    *   The coordinates along the other two axes, say $u$ and $v$, have fractional parts $r_u$ and $r_v$ [S1].

5.  **Bilinear Interpolation:** For each sample, retrieve the 4 voxel values from the face neighbors [S1]. Let the voxel values at the four corners of the face be $v_0, v_1, v_2, v_3$ (arranged appropriately for the face orientation) [S1]. Perform bilinear interpolation using offsets $r_i$ and $r_j$ (the fractional parts of the two non-fastest axes) [S1]:
    $$ t_0 = (v_1 - v_0)r_i + v_0 $$
    $$ t_1 = (v_3 - v_2)r_i + v_2 $$
    $$ v_{sample} = (t_1 - t_0)r_j + t_0 $$
    This requires 3 subtractions, 3 additions, and 3 multiplications, plus 4 voxel lookups [S1].

6.  **Normal Calculation (Optional for Shading):** If lighting is used, calculate the gradient normal $\mathbf{G}$ at the sample point [S1]. Because the sample is on a face, only 4 neighbors are needed instead of 8 [S1]. Calculate central differences using the 4 face-neighboring voxels [S1]. For example, if on the X-face, use neighbors in Y and Z directions [G]. Normalize the gradient [S1]:
    $$ l = \sqrt{g_x^2 + g_y^2 + g_z^2} $$
    $$ \mathbf{G}' = \left( \frac{g_x}{l}, \frac{g_y}{l}, \frac{g_z}{l} \right) $$
    This reduces normal calculation operations by 50% compared to trilinear [S1].

7.  **Compositing:** Apply front-to-back alpha compositing [G]. The interval length $\Delta t$ does not appear in the standard compositing formula; opacity depends on the number of samples $n$ [S1].
    $$ o_{out} = (1 - o_i)o_{in} + o_i $$
    where $o_i$ is the opacity at sample $i$ [S1].

**Parameters:**
*   **Epsilon ($\epsilon$):** Adaptive termination threshold, typically 0.1 [S1].
*   **Stepping Distance:** Variable, determined by view direction [S1].

**Pitfalls:**
*   **Opacity Shift:** Larger interval sizes ($m > 1$) result in fewer samples for the same physical distance. Since the compositing formula depends on sample count $n$ rather than interval length, the volume may appear more transparent than with a unit interval size [S1]. This is considered acceptable as opacity is subjective [S1].
*   **View Angle Sensitivity:** The number of samples varies with viewing angle. Axis-aligned views take fewer samples (interval 1) than diagonal views (interval $\sqrt{3}$), potentially causing visual inconsistency if not managed [S1].

## Subtopics

### Adaptive Perspective Volume Rendering
A technique that adapts slab thickness along the viewing direction to maintain constant error bounds, relieving geometry processor work for perspective viewing with a large field of view [S2, unofficial]. If a slab in the back is twice as far from the viewpoint as a slab in the front, it projects to half the size; thus, it can be twice as thick and still have the same amount of error [S2, unofficial]. While this optimization relieves the geometry processor, the volume processor must still process the same amount of data [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces computational cost by approximately 50% per sample due to fewer operations (bilinear vs. trilinear) and fewer neighbor lookups (4 vs. 8) [S1]. Normal calculation operations are also reduced by 50% [S1].
*   **Measured Performance:**
    *   On a 133MHz Dec Alpha with Hydrogen data set at angle 45,45,45: Standard Ray Termination time is 113.16s, Jump Bilinear is 39.10s, a gain of 26.6% [S1].
    *   On a 133MHz Dec Alpha with CThead data set at angle 45,45,45: Standard Ray Termination time is 365.85s, Jump Bilinear is 141.71s, a gain of 36.9% [S1].
    *   Overall computation time reduction is about 30%-40% [S1].
    *   On the CThead dataset, the method achieved a 30%-40% reduction in computation time compared to standard methods and was over 7 times faster than the method without optimizations [S1].
*   **Scaling:** The method is scalable; time increases with image size, unlike template methods which are constant time but produce coarse images [S1].
*   **Strengths:** Excellent balance between image quality and computation time; very little extra computation to initiate; works for arbitrary viewing directions [S1]. Avoids large storage requirements of precomputed normals (e.g., 200MB for 256^3 dataset) by calculating normals on the fly [S1].
*   **Limitations:** The interval size varies with viewing angle, affecting sample count and potentially perceived opacity [S1].

## Background
The method was presented by Mark W. Jones from the Department of Computer Science, University of Wales Swansea [S1]. It addresses the high computational cost of volume rendering, specifically the dominance of normal calculations and trilinear interpolation [S1]. The work compares against standard ray termination and adaptive termination methods [S1]. It also contrasts with template methods regarding scalability [S1].

## Sources
[S1] Volume Rendering Using View Adapted Stepping Distances, https://zenodo.org/records/14186166, fetched 2026-10-26
[S2] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
