# TraGraph-GS

Also called: Trajectory Graph-based Gaussian Splatting

## Overview
TraGraph-GS is a rendering method for arbitrary large-scale scenes that replaces flat Gaussian lists with graph-based adaptive spatial partitioning and regularization constraints [S1]. It solves the memory overflow and boundary artifact issues of global 3D Gaussian Splatting (3DGS) by segmenting scenes into connected regions and using a progressive rendering strategy for novel viewpoints [S1]. Unlike [FlexGS](16110-flexgs.md) which uses hierarchical trees, TraGraph-GS relies on camera connectivity graphs to define spatial regions [S1].

## How it works
**Inputs:** A set of disordered scene photographs (images) [S1].
**Outputs:** Rendered images for training views and novel viewpoints [S1].

**Data Structures:**
1.  **Camera Connectivity Graph:** $G = (V, E, w)$ [S1].
    *   $V = \{v_1, ..., v_n\}$: Vertices representing input images [S1].
    *   $E = \{(v_i, v_j)\}$: Edges connecting image pairs [S1].
    *   $w: E \to \mathbb{R}$: Edge weights equal to the count of feature matches between images [S1].
2.  **Regions:** A partition of $V$ into $k$ sets $\{P_i\}_{i=1}^k$ [S1]. Each region contains a subset of images and their associated local 3D Gaussians [S1].
3.  **Local Gaussians:** For each region $P_i$, a set of 3D Gaussians is trained independently [S1]. Each Gaussian $G_i$ has position $\mu$, covariance $\Sigma$, opacity $\alpha$, and color $c$ [S1].
4.  **Global Gaussians:** A coarse set of Gaussians trained on downsampled point clouds and images, without densification [S1].

**Algorithm Steps:**

1.  **Graph Construction:** Compute feature matches between all image pairs. Construct $G$ where edge weight $w_{ij}$ is the number of matches [S1].
2.  **Graph Segmentation:** Divide $G$ into $k$ regions using BFS-based segmentation [S1]:
    *   Initialize unassigned nodes $U = V$ [S1].
    *   While $U$ is not empty:
        *   Select node $n \in U$ with the highest degree as seed [S1].
        *   Perform BFS from $n$, adding nodes to current region until size $|V|/k$ is reached [S1].
        *   For remaining unassigned nodes, calculate score $s_i$ relative to existing regions and assign to maintain balance [S1].
3.  **Local Training:** Train local 3D Gaussians for each region independently [S1].
    *   **Multi-View Constraint:** For textureless regions, render depth/normal maps [S1]. Use homography warping to project pixels $p$ to neighborhood views $p'$ [S1]. Compute Normalized Cross Correlation (NCC) [S1]. Add loss:
        $$L_{mv} = \sum_{p \in P_i} (1 - \text{NCC}(p, p'))$$
    *   **Multi-Scale Constraint:** Adjust Gaussian scales based on viewer distance [S1]. Define scale factor $\gamma(\mu)$:
        $$\gamma(\mu) = \begin{cases} 1 & \text{if } \|\mu - c\|_2 < 2r \\ \|\mu - c\|_2 / r - 1 & \text{if } \|\mu - c\|_2 \ge 2r \end{cases}$$
        where $r$ is scene radius and $c$ is camera center [S1]. If max scale $< g \cdot \gamma(\mu)$, clone; else split [S1]. Prune if opacity is low [S1].
    *   **Total Loss:**
        $$L = (1 - \lambda)L_1 + \lambda L_{SSIM} + L_{mv}$$
        where $L_1$ and $L_{SSIM}$ are standard 3DGS losses [S1].
4.  **Global Training:** Train coarse global Gaussians on downsampled data [S1]. Avoid densification to prevent excessive memory consumption [S1].
5.  **Novel View Rendering:**
    *   Render novel view using local Gaussians and global Gaussians separately [S1].
    *   Compute matching score $S$ for each local-global pair:
        $$S = (1 - \lambda)L_1 + \lambda L_{SSIM}$$
        Higher $S$ indicates higher visibility [S1].
    *   Sort local Gaussians by $S$ descending: $G_1, ..., G_k$ [S1].
    *   Compute projection opacity $o_i(p)$ for pixel $p$:
        $$o_i(p) = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$$
        (Corrected from source typo in Eq. 9 to match standard alpha blending).
    *   Compute weights $w_i$ based on accumulated opacity threshold $\beta$:
        $$w_i = \begin{cases} o_i(p) & \text{if } \sum_{j=1}^{i-1} o_j(p) < \beta \\ 0 & \text{if } \sum_{j=1}^{i-1} o_j(p) \ge \beta \end{cases}$$
    *   Final color $c(p)$:
        $$c(p) = \sum_{i=1}^{k} w_i c_i(p)$$
        where $c_i(p)$ is color from local Gaussian $G_i$ [S1].

**Parameters:**
*   $k$: Number of regions (Not given in the sources).
*   $\lambda$: Weight for SSIM loss (Not given in the sources).
*   $r$: Scene radius (Not given in the sources).
*   $c$: Camera center (Not given in the sources).
*   $g$: Scaling factor for cloning/splitting threshold (Not given in the sources).
*   $\beta$: Overlapped opacity threshold for progressive rendering (Not given in the sources).

**Edge Cases:**
*   **Memory Overflow:** Prevented by local training and global downsampling [S1].
*   **Boundary Artifacts:** Mitigated by progressive rendering which prioritizes high-contribution local Gaussians [S1].
*   **Textureless Regions:** Addressed by multi-view constraint using NCC [S1].

## Operating characteristics
*   **Time Complexity:** Depends on graph segmentation ($O(V+E)$ for BFS) and local training [S1].
*   **Memory Complexity:** Reduced compared to global 3DGS by partitioning [S1]. Global representation is coarse [S1].
*   **Performance:** Evaluated on large-scale aerial and ground datasets (e.g., Rubble, Building, SmallCity) with thousands of images [S1].
*   **Strengths:** Handles arbitrary large-scale scenes, maintains real-time performance, reduces boundary artifacts [S1].
*   **Limitations:** Requires feature matching for graph construction; performance depends on segmentation quality [S1].

## Background
TraGraph-GS was proposed in "TraGraph-GS: Trajectory Graph-based Gaussian Splatting for Arbitrary Large-Scale Scene Rendering" [S1]. It addresses limitations of previous methods like VastGaussian [14] and global 3DGS in handling large-scale scenes with varying scales and lighting [S1].

## Sources
[S1] TraGraph-GS: Trajectory Graph-based Gaussian Splatting for Arbitrary Large-Scale Scene Rendering., https://doi.org/10.1109/tpami.2026.3709368, fetched 2026-10-26
