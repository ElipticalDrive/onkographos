# Soft Rasterizer

Also called: SoftRas, Smooth Z-buffer, Liu et al. method, C ∞ Smooth Renderer, Smooth Differentiable Renderer, Soft Rasterization (General)

## Overview
The Soft Rasterizer is a differentiable rendering method that replaces the deterministic, binary visibility test of traditional rasterization with a probabilistic aggregation of all projected triangles, including occluded ones [S1][S3, unofficial][S4]. By treating triangles as probabilistic clouds and blending their contributions based on screen-space distance and depth, it ensures that pixel color is a smooth, differentiable function of vertex positions, allowing gradients to flow through occlusions and dis-occlusions [S2, unofficial][S4]. It is distinguished from siblings like [Generalized Differentiable Renderer (GenDR)](11684-generalized-differentiable-renderer-gendr.md) by its probabilistic aggregation rather than explicit visibility sorting, and from [HardSoftRas](10744-hardsoftras.md) by its purely soft blending which allows gradients to flow to occluded triangles [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A mesh defined by vertex positions $V \in \mathbb{R}^{N \times 3}$ and triangle connectivity $F \in \mathbb{R}^{M \times 3}$; per-triangle colors $C \in \mathbb{R}^{M \times 3}$; camera intrinsics and extrinsics; image resolution $H \times W$; edge smoothness parameter $s$; opacity parameter $o$ [S2, S3, unofficial][S5].
*   **Outputs:** A rendered image tensor $I \in \mathbb{R}^{H \times W \times 3}$ and its gradients with respect to $V$ and other parameters [S1, S4].

**Data Structures:**
*   **Projected Vertices:** For each triangle $j$, the 2D screen coordinates of its vertices are computed via perspective projection: $p_{j,k} = (x_{j,k}, y_{j,k})$ for $k \in \{1,2,3\}$ [S3, unofficial].
*   **Visibility Tensor:** A tensor $V \in [0,1]^{H \times W \times M}$ where $V_{h,w,j}$ represents the probability that triangle $j$ contributes to pixel $(h,w)$ [S2, unofficial][S4].
*   **Depth Values:** The camera distance $z_j$ of each triangle is stored to compute visibility weights [S2, unofficial].

**Steps:**
1.  **Projection:** Project all mesh vertices from 3D world space to 2D screen space using the camera matrix [S3, unofficial].
2.  **Pixel-Triangle Coverage Probability:** For each pixel $(h,w)$ and each triangle $j$, determine the probability that the triangle covers the pixel using a sigmoid of the directed distance to the triangle edges, scaled by the edge smoothness parameter $s$ [S2, unofficial][S5]. Let $d_{h,w,j,e}$ be the directed distance from pixel $(h,w)$ to edge $e$ of triangle $j$ in screen space. The coverage probability is computed as the product of sigmoids for positive and negative distances to ensure orientation invariance:
    $$ V_{h,w,j} = \prod_{e \in \text{edges}} \sigma(s \cdot d_{h,w,j,e}) \cdot \sigma(s \cdot (-d_{h,w,j,e})) $$
    where $\sigma(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid function [S2, unofficial][S5]. For a disk, $d$ is the radial distance and the formula simplifies to $\sigma(r - d)$ [S5].
3.  **Depth Weighting (Soft Z-Buffer):** Compute a weight for each triangle based on its depth relative to other triangles covering the same pixel, replacing the hard z-buffer [S2, unofficial]. Let $z_j$ be the camera distance of triangle $j$ [S2, unofficial]. The visibility weight $W_{h,w,j}$ is computed using a weighted SoftMin of the depths, modulated by the coverage probability $V_{h,w,j}$ [S2, unofficial]:
    $$ W_{h,w,j} = \text{wSoftMin}(o \cdot z_j, V_{h,w,\cdot}) $$
    where the weighted SoftMax and SoftMin are defined as [S2, unofficial]:
    $$ \text{wSoftMax}_i(x, w) = \frac{\exp(x_i) \cdot w_i}{\sum_k \exp(x_k) \cdot w_k} = \text{SoftMax}_i(x_i + \log w_i) $$
    $$ \text{wSoftMin}(x, w) = \text{wSoftMax}(-x, w) $$
4.  **Color Aggregation:** Compute the final pixel color as a weighted sum of the colors of all contributing triangles [S3, unofficial][S4]. The pixel color $I_{h,w}$ is:
    $$ I_{h,w} = \sum_{j=1}^{M} W_{h,w,j} \cdot C_j $$
    The opacity parameter $o$ modulates the depth weighting, allowing background visibility when triangles have similar distances [S2, unofficial].

**Parameters:**
*   $s$: Edge smoothness parameter. Higher values produce sharper edges; lower values produce blurrier edges [S2, unofficial]. Typical values are not specified in the sources.
*   $o$: Opacity parameter. Controls the strength of the SoftMin function and transparency [S2, unofficial].
*   $\epsilon$: Stability constant for distance calculation (e.g., $10^{-6}$) [S5].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def soft_rasterize(vertices, faces, colors, camera_intrinsics, camera_extrinsics, image_size, edge_smoothness=10.0, opacity=1.0):
    """
    Soft Rasterizer implementation matching the probabilistic cloud and wSoftMin formulation [S2, unofficial].
    
    Args:
        vertices: Tensor of shape (N, 3), vertex positions.
        faces: Tensor of shape (M, 3), triangle indices.
        colors: Tensor of shape (M, 3), per-triangle colors.
        camera_intrinsics: 3x3 intrinsic matrix.
        camera_extrinsics: 3x4 extrinsic matrix [R|t].
        image_size: Tuple (H, W).
        edge_smoothness: Parameter s for the sigmoid edge softening.
        opacity: Parameter o for triangle transparency.
        
    Returns:
        rendered_image: Tensor of shape (H, W, 3).
    """
    H, W = image_size
    N, _ = vertices.shape
    M, _ = faces.shape
    device = vertices.device

    # 1. Project vertices to screen space [S3, unofficial]
    vertices_cam = (camera_extrinsics[:3, :3] @ vertices.t()).t() + camera_extrinsics[:3, 3]
    z_cam = vertices_cam[:, 2:3]
    x_screen = (camera_intrinsics[0, 0] * vertices_cam[:, 0:1] / z_cam) + camera_intrinsics[0, 2]
    y_screen = (camera_intrinsics[1, 1] * vertices_cam[:, 1:2] / z_cam) + camera_intrinsics[1, 2]
    vertices_screen = torch.cat([x_screen, y_screen], dim=1)

    # Compute triangle camera distances (z-dist) [S2, unofficial]
    depths = vertices_cam[faces][:, :, 2].mean(dim=1) # (M,)

    # Initialize accumulators
    V = torch.zeros(H, W, M, device=device)
    color_accum = torch.zeros(H, W, 3, device=device)

    # Pixel grid [S5]
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    ys = ys.float().unsqueeze(-1)
    xs = xs.float().unsqueeze(-1)
    pixels = torch.cat([xs, ys], dim=-1) # (H, W, 2)

    for j in range(M):
        v1, v2, v3 = vertices_screen[faces[j, 0]], vertices_screen[faces[j, 1]], vertices_screen[faces[j, 2]]
        v1, v2, v3 = v1.unsqueeze(0), v2.unsqueeze(0), v3.unsqueeze(0) # (1, 1, 2)

        # 2. Compute directed distance to triangle edges [S2, unofficial]
        def directed_distance_2d(p, v_start, v_end):
            return (p[..., 0] - v_start[..., 0]) * (v_end[..., 1] - v_start[..., 1]) - \
                   (p[..., 1] - v_start[..., 1]) * (v_end[..., 0] - v_start[..., 0])

        d1 = directed_distance_2d(pixels, v1, v2)
        d2 = directed_distance_2d(pixels, v2, v3)
        d3 = directed_distance_2d(pixels, v3, v1)

        # Sigmoid coverage for each edge, product gives triangle coverage [S2, unofficial]
        # Add negative distances for orientation invariance [S2, unofficial]
        sig1 = torch.sigmoid(edge_smoothness * d1) * torch.sigmoid(-edge_smoothness * d1)
        sig2 = torch.sigmoid(edge_smoothness * d2) * torch.sigmoid(-edge_smoothness * d2)
        sig3 = torch.sigmoid(edge_smoothness * d3) * torch.sigmoid(-edge_smoothness * d3)
        V[:, :, j] = sig1 * sig2 * sig3

        # 3. Depth weighting using wSoftMin [S2, unofficial]
        z_j = depths[j]
        z_all = depths.unsqueeze(0).unsqueeze(0) # (1, 1, M)
        V_all = V # (H, W, M)
        
        # wSoftMax_i(x, w) = (exp(x_i) * w_i) / sum(exp(x_k) * w_k)
        # wSoftMin(x, w) = wSoftMax(-x, w)
        weights = torch.exp(-opacity * z_all) * V_all
        W = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        W_j = W[:, :, j]

        # 4. Color aggregation [S3, unofficial][S4]
        C_j = colors[j]
        color_accum += W_j.unsqueeze(-1) * C_j

    return color_accum
```

**Edge Cases and Pitfalls:**
*   **Zero Gradients:** Using hard coverage (e.g., `distance < radius`) results in zero gradients for all parameters, preventing optimization [S5].
*   **Occlusion Discontinuities:** Traditional differentiable renderers fail to provide reasonable gradients for reversing erroneous self-intersections because they cannot differentiate with respect to occlusion [S2, unofficial][S4]. Soft Rasterizer avoids this by blending visibility [S2, unofficial][S4].
*   **Cyclical Overlaps:** Cyclical overlapping polygons causing depth ordering errors are handled implicitly; when polygons have similar distance, their opacity is similar, making both front and back polygons visible rather than causing abrupt changes [S2, unofficial].
*   **Performance:** Without z-culling, all triangles contribute to all pixels, which can be computationally expensive for high triangle counts [S1, S4].

## Subtopics

### [HardSoftRas](10744-hardsoftras.md)
A hardware-accelerated differentiable rasterization method that propagates gradients from screen space to far-range vertex attributes by combining hard face rasterization with soft face expansion. It solves the problem of pseudo-occlusion artifacts and sparse, discontinuous gradients common in prior soft rasterizers (like SoftRas) and geometric anti-aliasing methods (like Nvdiffrast) when using a small number of depth peeling buffers. Unlike its siblings, it uses a hybrid hard/soft depth test and uniform edge pixel blending to ensure dense, smooth gradients for inverse rendering.

## Operating characteristics
*   **Time Complexity:** $O(H \cdot W \cdot M)$ in the naive implementation, where $H, W$ are image dimensions and $M$ is the number of triangles, because the method does not adapt the z-culling mechanism and evaluates all triangles per pixel [S1, S4].
*   **Memory Complexity:** $O(H \cdot W \cdot M)$ to store the visibility tensor $V$ if computed explicitly, or $O(H \cdot W)$ if computed on the fly and aggregated [S2, unofficial].
*   **Measured Performance:** Jrender's SoftRas implementation takes 7.0ms for forward rendering + gradient on a 280-triangle bowl at 256x256 resolution, compared to 7.2ms for official SoftRas [S4]. Performance scales with resolution and triangle count [S4].
*   **Strengths:** Allows gradients to flow to occluded and far triangles, which helps geometry optimization converge faster [S1, S4]. It is $C^\infty$ smooth, avoiding discontinuities at occlusions [S2, unofficial].
*   **Limitations:** Produces inherent spatial blurring from the probabilistic approach [S3, unofficial]. Does not use z-culling, which can be inefficient for complex scenes [S1].
*   **When to Use:** Suitable for tasks needing to refine object vertices and requiring gradients through occlusions, such as single-view mesh reconstruction and image-based shape-fitting [S1, S4].
*   **When Not to Use:** When real-time performance is critical and the scene has many triangles, or when sharp, non-differentiable edges are desired [S1, S4].

## Background
The Soft Rasterizer was introduced by Liu et al. in 2019 as part of the SoftRas method [S5]. It was designed to address the non-differentiability of traditional rasterization, particularly at occlusion boundaries [S2, unofficial][S5]. The method has been widely adopted in differentiable rendering libraries such as PyTorch3D [S1, S4] and Jrender [S1, S4]. It is used in applications like single-view mesh reconstruction, image-based shape-fitting, and 3D reconstruction from images [S1, S5].

## Sources
[S1] Jrender: An efficient differentiable rendering library based on Jittor, https://doi.org/10.1016/j.gmod.2023.101202, fetched 2026-10-27
[S2] Pix2Vex: Image-to-Geometry Reconstruction using a Smooth Differentiable Renderer, https://doi.org/10.48550/arxiv.1903.11149, fetched 2026-10-26 (unofficial)
[S3] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S4] Jrender: An efficient differentiable rendering library based on Jittor, https://www.sciencedirect.com/science/article/pii/S1524070323000322?via%3Dihub, fetched 2026-11-01
[S5] Differentiable Rendering - 可微渲染：从2D 学习3D, https://www.ultralytics.com/zh/glossary/differentiable-rendering, fetched 2026-10-30
[S6] Дифференцируемый рендеринг: обучение 3D по 2D, https://www.ultralytics.com/ru/glossary/differentiable-rendering, fetched 2026-10-30
