# Cross-Structure Collaboration Module
## Overview
The Cross-Structure Collaboration Module (CSCM) is a feature extraction mechanism for 3D Gaussian Splatting that integrates global tri-plane features with local context-aware grid features to generate Hierarchical Dense Embedded (HDE) features [S1]. It addresses feature misalignment and insufficient geometric constraints in large-scale scenes by preserving global coherence while capturing local detail [S1]. It differs from standard tri-plane methods by incorporating a context grid interpolation step, and from pure grid methods by maintaining a static global tri-plane backbone [S1].
## How it works
The CSCM divides training into three levels (coarse to fine) to reduce feature misalignment caused by the disparity between tri-plane feature map size and grid resolution [S1]. It consists of three components: Tri-plane Feature Acquisition, Context Interpolation, and Cross-Structure Hierarchical Compensation [S1].
**Inputs and Outputs**
*   **Input:** A query 3D point $p$ (Gaussian center), the current point cloud state, and the tri-plane feature maps [S1].
*   **Output:** The Hierarchical Dense Embedded feature $f_h$ for the query point [S1].
**Data Structures**
1.  **Tri-Plane Features ($F$):** A static 3D instance of k-planes factorization [S1]. It consists of three $m$-channel feature plane maps $F \in \mathbb{R}^{w \times h \times m}$ corresponding to the axis-aligned planes: $xy$, $xz$, and $yz$, with spatial resolution $w \times h$ [S1].
2.  **Context Grid ($G$):** A resolution grid created for the current point cloud based on a given resolution parameter $\alpha$ [S1].
3.  **Vertex Features ($f_g$):** Features associated with the vertices $v$ of the grid $G$ [S1]. Defined as $f_g = [f_p, p, O, s]$, where $f_p$ is the inherent features of the query point, $p$ is position, $O$ is the offset of the neural Gaussian center, and $s$ is the scale [S1].
**Steps**
1.  **Tri-plane Feature Acquisition:** Generate attention-enhanced tri-plane features $F^T_A$ using a tri-plane attention module $TA$ [S1]. The attention operation $TA$ for dimension $i \in \{xy, xz, yz\}$ is defined as:
    $$ F^T_{A,i} = TA(F_i) = \rho_i (S_A(C_A(||_{j \in \{xy,xz,yz\}} (F_j)))) $$
    Where $||_{j \in \{xy,xz,yz\}} (\cdot)$ concatenates feature planes along the channel dimension in the order $xy, xz, yz$ [S1]. $C_A(\cdot)$ is the channel attention operation [S1]. $S_A(\cdot)$ is the spatial attention operation [S1]. $\rho_i(\cdot)$ extracts the feature map for dimension $i$ from the concatenated result [S1]. Next, project the query point $p$ onto the planes using projection function $\pi_i(\cdot)$ and perform bi-linear interpolation $\psi(\cdot)$ on both the original features $F_i$ and the attention-enhanced features $F^T_{A,i}$ [S1]. Concatenate the interpolated features from all three orientations along the channel dimension and pass them through the tri-plane decoder $\phi_t$ to obtain the tri-plane feature $f_t$:
    $$ f_t = \phi_t (||_{i \in \{xy,xz,yz\}} (\psi(F_i, \pi_i(p)), \psi(F^T_{A,i}, \pi_i(p)))) $$
2.  **Context Interpolation:** Create the resolution grid $G$ for the current point cloud based on resolution $\alpha$ [S1]. Identify the vertices $v$ of the grid $G$ that contain the query point $p$ [S1]. Calculate the weight $w_v$ for each vertex $v$ based on the normalized absolute distance between $p$ and $v$ along each axis:
    $$ w_v = \prod_{dim \in \{x,y,z\}} (1 - \{p_{dim} - v_{dim}\}) $$
    Where $\{\cdot\}$ computes the normalized absolute distance along each axis [S1]. Perform weighted aggregation of the vertex features $f_g$ and decode using $\phi_c$ to obtain the contextual feature $f_c$:
    $$ f_c = \phi_c \left( \frac{\sum_{v \in G} w_v \times f_g}{\sum_{v \in G} w_v} \right) $$
3.  **Cross-Structure Hierarchical Compensation:** Concatenate the tri-plane feature $f_t$ and the contextual feature $f_c$ to form the final Hierarchical Dense Embedded (HDE) feature $f_h$:
    $$ f_h = [f_t, f_c] $$
**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hde_feature(p, F_planes, G, alpha):
    # 1. Tri-plane Feature Acquisition
    # Concatenate all three planes along channel dimension
    F_concat = concat(F_planes['xy'], F_planes['xz'], F_planes['yz'], dim=channel)
    # Apply channel attention, then spatial attention
    F_att = spatial_attention(channel_attention(F_concat))
    # Extract attention features for each plane
    F_A = [extract_plane(F_att, dim) for dim in ['xy', 'xz', 'yz']]
    # Project p onto each plane and interpolate original + attention features
    feats = []
    for dim in ['xy', 'xz', 'yz']:
        proj = project(p, dim)
        f_orig = bilinear_interpolate(F_planes[dim], proj)
        f_att = bilinear_interpolate(F_A[dim], proj)
        feats.append(concat(f_orig, f_att, dim=channel))
    # Decode to get tri-plane feature
    f_t = tri_plane_decoder(concat(feats, dim=channel))

    # 2. Context Interpolation
    # Find vertices v of grid G containing p
    vertices = get_grid_vertices(G, p)
    # Compute weights based on normalized absolute distance
    weights = []
    for v in vertices:
        w = 1.0
        for dim in ['x', 'y', 'z']:
            w *= (1.0 - normalized_abs_dist(p[dim], v[dim]))
        weights.append(w)
    # Weighted aggregation of vertex features
    agg_feat = sum(w * get_vertex_features(v) for w, v in zip(weights, vertices)) / sum(weights)
    # Decode to get contextual feature
    f_c = context_decoder(agg_feat)

    # 3. Cross-Structure Hierarchical Compensation
    f_h = concat(f_t, f_c, dim=channel)
    return f_h
```
**Parameters**
*   **Resolution $\alpha$:** Determines the granularity of the context grid $G$ [S1]. Not given in the sources.
*   **Tri-plane Resolution ($w, h$):** Spatial resolution of the feature planes [S1]. Not given in the sources.
*   **Channels ($m$):** Number of channels in the tri-plane feature maps [S1]. Not given in the sources.
**Edge Cases and Pitfalls**
*   **Feature Misalignment:** Caused by the size difference between tri-plane feature maps and grid resolution [S1]. Mitigated by the coarse-to-fine training levels [S1].
*   **Geometric Validity:** Gaussians may cluster extremely close to the camera plane, lacking geometric validity for novel viewpoints [S1]. This is exacerbated in large-scale scenes with limited viewpoint overlap [S1].
## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Significantly improves the quality of rendering details in subsequent novel view synthesis [S1].
*   **Strengths:** Integrates global perception (tri-plane) with local sensitivity (context grid) [S1]. Reduces feature misalignment via hierarchical compensation [S1].
*   **Limitations:** Requires maintaining both tri-plane structures and dynamic context grids [S1].
*   **When to use:** Applicable to large-scale scenes where detail preservation and global coherence are required [S1].
## Background
The CSCM was proposed in "SplatCo: Structure-View Collaborative Gaussian Splatting for Detail-Preserving Rendering of Large-Scale Unbounded Scenes" [S1]. It is inspired by Feature Pyramid Networks (FPN) [S1].
## Sources
[S1] SplatCo: Structure-View Collaborative Gaussian Splatting for Detail-Preserving Rendering of Large-Scale Unbounded Scenes, https://doi.org/10.48550/arXiv.2505.17951, fetched 2026-10-27
