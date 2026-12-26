# Sharp Conservative Offset for Marching Cubes
Also called: Sharp Enclosure Offset

## Overview
This method determines the sharp infimum offset $\sigma_\star$ for a grid-sampled 1-Lipschitz function such that the true zero-level set is strictly contained within the interior of the Marching Cubes mesh extracted at any level $\sigma > \sigma_\star$ [S1, unofficial]. It solves the problem of ensuring strict geometric containment for safety-critical applications like collision detection, where standard Marching Cubes may fail to enclose the true surface if the offset is too small [S1, unofficial]. Unlike methods that bound the distance between a trilinearly interpolated surface and the mesh, this method proves enclosure directly for the planar Marching Cubes mesh using a convex lift of the cell corners [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1-Lipschitz function $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ sampled on a regular Cartesian grid $h\mathbb{Z}^3$ with spacing $h > 0$ [S1, unofficial]. The region $f < 0$ is defined as "inside" and $f > 0$ as "outside" [S1, unofficial].
*   **Output:** The sharp infimum offset $\sigma_\star$ and the guarantee that for any $\sigma > \sigma_\star$, the zero-level set $f^{-1}(0)$ is contained in $\text{inside}(\mathcal{M}_\sigma)$, where $\mathcal{M}_\sigma$ is the watertight Marching Cubes mesh [S1, unofficial].

**Data Structures:**
*   **Grid:** A regular Cartesian grid with nodes $v \in h\mathbb{Z}^3$ [S1, unofficial].
*   **Function Values:** Scalar values $f(v)$ stored at each grid node [S1, unofficial].
*   **Cell Corners:** For each unit cell $[0, h]^3$, the 8 corner vertices $v_i$ and their function values $f(v_i)$ [S1, unofficial].

**Numbered Steps:**
1.  **Sample Function:** Evaluate the 1-Lipschitz function $f$ at all nodes of the Cartesian grid $h\mathbb{Z}^3$ [S1, unofficial].
2.  **Select Level:** Choose an extraction level $\sigma$ such that $\sigma > \sigma_\star$ [S1, unofficial].
3.  **Extract Vertices:** For every grid edge connecting nodes $a$ and $b$:
    *   Check if the classification $f_a < \sigma$ differs from $f_b < \sigma$ [S1, unofficial].
    *   If they differ, compute the linear interpolation parameter $t$ such that the vertex $q$ lies on the edge:
        $$ q = (1 - t)a + tb $$
        $$ \sigma = (1 - t)f(a) + tf(b) $$
    *   Emit vertex $q$. Node $a$ is the low-side vertex ($f_a < \sigma$) and $b$ is the high-side vertex ($f_b \geq \sigma$) [S1, unofficial].
4.  **Extract Faces:** Within each grid cell, connect the emitted edge-crossing vertices into triangles according to the standard Marching Cubes case resolution [S1, unofficial]. The resulting mesh $\mathcal{M}_\sigma$ is a watertight, sign-respecting separator [S1, unofficial].
5.  **Guarantee:** The interior of $\mathcal{M}_\sigma$ (the union of all per-cell low-side regions) contains the true zero-level set $f^{-1}(0)$ [S1, unofficial].

**Formulas:**
For a uniform grid with spacing $h$ and a 1-Lipschitz function, the sharp infimum is:
$$ \sigma_\star = \frac{\sqrt{3}}{2}h $$
Generalizations:
*   Anisotropic grid spacing $h_x, h_y, h_z$: $\sigma_\star = \frac{1}{2}\sqrt{h_x^2 + h_y^2 + h_z^2}$ [S1, unofficial].
*   Dimension $d$: $\sigma_\star = \frac{h\sqrt{d}}{2}$ [S1, unofficial].
*   $K$-Lipschitz function: $\sigma_\star = \frac{h K \sqrt{3}}{2}$ [S1, unofficial].

**Parameters:**
*   $h$: Grid spacing. Must be $h > 0$ [S1, unofficial].
*   $\sigma$: The isosurface level. Must satisfy $\sigma > \sigma_\star$ for the enclosure guarantee [S1, unofficial].
*   $K$: Lipschitz constant. Default is $K=1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Insufficient Offset:** If $\sigma < \frac{\sqrt{3}}{2}h$, the guarantee fails [S1, unofficial]. For example, a signed distance function to a small sphere at the cell center with radius $r < \frac{\sqrt{3}}{2}h - \sigma$ will have all grid vertices on the high side, resulting in no triangles being emitted, while the true sphere $f=0$ exists inside the cell [S1, unofficial].
*   **Lipschitz Assumption:** The method requires $f$ to be 1-Lipschitz [S1, unofficial]. If $f$ is not Lipschitz, the bound does not hold [S1, unofficial].
*   **Grid Regularity:** The formula assumes a regular Cartesian grid [S1, unofficial]. For anisotropic grids, the generalized formula must be used [S1, unofficial].

**Proof Sketch:**
The proof constructs a convex set $P$ for each cell, defined as the set of points $x$ that can be written as a convex combination of the 8 cell corners $v_i$ with weights $\alpha_i \geq 0$ summing to 1, such that the weighted average of the function values is at least $\sigma$:
$$ x \in P \iff \exists \alpha \text{ such that } \begin{cases} x = \sum_{i=1}^8 \alpha_i v_i, \\ \alpha_i \geq 0, \sum_{i=1}^8 \alpha_i = 1, \\ \sum_{i=1}^8 \alpha_i f(v_i) \geq \sigma. \end{cases} $$
Both the high-side cell corners and the edge-crossing vertices lie in $P$ [S1, unofficial]. The boundary of the high-side region $R$ (bounded by planar faces connecting these vertices) is contained in the projection of $P$ [S1, unofficial]. If a point $p$ with $f(p)=0$ existed in the high-side region, it would imply:
$$ \sigma \leq \sum_{i=1}^8 \alpha_i f(v_i) \leq \sum_{i=1}^8 \alpha_i \|v_i - p\| \leq \sqrt{\sum_{i=1}^8 \alpha_i \|v_i - p\|^2} \leq \frac{\sqrt{3}}{2}h $$
The last inequality follows from Jensen's inequality and the variance bound of the cube corners [S1, unofficial]. Thus, if $\sigma > \frac{\sqrt{3}}{2}h$, no such point $p$ can exist in the high-side region, ensuring $f^{-1}(0)$ is inside the mesh [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Provides a strict mathematical guarantee of containment for the zero-level set, which is critical for collision detection and safety-critical applications [S1, unofficial]. It is computationally inexpensive as it relies on the standard Marching Cubes algorithm [S1, unofficial].
*   **Limitations:** The guarantee only holds for 1-Lipschitz functions [S1, unofficial]. The required offset $\sigma_\star$ may be large relative to the grid spacing, potentially leading to a coarser representation of the surface if a small offset is desired [S1, unofficial].
*   **When to Use:** When strict containment of the true geometry is required, such as in cage construction for decimation engines or swept volume extraction for collision tasks [S1, unofficial].
*   **When Not to Use:** When the function is not Lipschitz, or when a tighter surface approximation is needed and containment is not a strict requirement [S1, unofficial].

## Background
The method was introduced by Alec Jacobson from the University of Toronto [S1, unofficial]. It addresses the limitations of standard Marching Cubes, which can fail to enclose the true zero-level set if the extraction level is too close to the grid values [S1, unofficial]. The proof utilizes a convex lift of the corner samples and Jensen's inequality to establish the sharp bound [S1, unofficial]. The technique is related to Lipschitz pruning in rendering, where the same bound is used to reject grid cells that do not contain the zero-level set [S1, unofficial].

## Sources
[S1] A Sharp Conservative Offset for Marching Cubes, https://arxiv.org/abs/2609.13430v1, fetched 2026-10-26 (unofficial)
