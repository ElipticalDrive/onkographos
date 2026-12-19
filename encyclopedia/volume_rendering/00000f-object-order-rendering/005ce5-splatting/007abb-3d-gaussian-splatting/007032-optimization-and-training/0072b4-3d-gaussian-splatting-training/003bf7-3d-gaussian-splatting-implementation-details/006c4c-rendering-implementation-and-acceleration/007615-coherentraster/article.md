# CoherentRaster


## Overview
CoherentRaster is a real-time 3D Gaussian Splatting (3DGS) rendering framework optimized for Light Field Displays (LFDs) [S1]. It solves the computational bottleneck of dense multi-view synthesis by leveraging subpixel-level rasterization to eliminate redundant computations across adjacent viewpoints and resolve uncoalesced memory access patterns inherent to subpixel rendering [S1]. Unlike Subpixel-3DGS, which suffers from redundant cross-view computation and irregular memory access, or MPI-based frameworks, which scale poorly with resolution due to depth plane traversal, CoherentRaster achieves real-time performance on high-resolution scenes by exploiting view coherence [S1].

## How it works
CoherentRaster operates on a set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ [G]. The method consists of two primary optimization strategies: Cross-view Coherent Attribute Reuse and View-coherent Remapping [S1].

### Inputs and Outputs
*   **Inputs:** A cluster of $|V|$ viewpoints $\mathcal{V} = \{V_1, V_2, \dots, V_{|V|}\}$ representing adjacent views in the light field [S1]. A target resolution for each view (e.g., 2K or 4K) [S1].
*   **Outputs:** A set of rendered images, one for each viewpoint in $\mathcal{V}$, with high-fidelity color and alpha values [S1].

### Data Structures
*   **Gaussian Attributes:** Standard 3DGS attributes (mean, covariance, opacity, spherical harmonics coefficients) stored in global memory [G].
*   **View Cluster:** A batch of $|V|$ camera matrices and projection parameters [S1].
*   **Tile Grid:** The image plane is divided into non-overlapping tiles (typically $16 \times 16$ pixels) to localize processing [G].

### Steps
1.  **Cluster Formation:** Group adjacent viewpoints into clusters of size $|V|$ [S1]. The optimal cluster size is determined to be $|V|=8$ to balance efficiency and quality [S1].
2.  **Cross-view Coherent Attribute Reuse:** Compute the 2D projection parameters (mean $\mu_{2D}$, covariance $\Sigma_{2D}$) for the first viewpoint $V_1$ in the cluster [S1]. Exploit the local consistency between adjacent views to reuse inter-view attributes for neighboring views $V_j$ ($j > 1$) within the cluster, eliminating redundant computation for Gaussians that project similarly across adjacent views [S1].
3.  **View-coherent Remapping:** Subpixel-level rasterization generates non-contiguous memory accesses when mapping screen pixels to Gaussian contributions [S1]. Apply a remapping strategy to reorder or pack the Gaussian contributions and pixel indices such that memory accesses become coalesced across the threads processing the view cluster [S1].
4.  **Rasterization and Blending:** For each tile in each view of the cluster, identify contributing Gaussians using culling (frustum and tile overlap) [G], sort contributing Gaussians by view-space depth (front-to-back) [G], and perform alpha blending to compute final color and opacity for each pixel [G]. Use the remapped data structures to ensure coalesced global memory writes [S1].
5.  **Output Assembly:** Combine the rendered tiles for all views in the cluster to form the final light field output [S1].

### Parameters
*   **Cluster Size ($|V|$):** The number of viewpoints processed together. $|V|=8$ is recommended as it achieves the best performance across datasets [S1]. Increasing $|V|$ improves speed but may reduce fidelity [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coherent_rasterize(gaussians, view_cluster, tile_size=16):
    """Render a cluster of views using CoherentRaster."""
    num_views = len(view_cluster)
    images = [None] * num_views

    # Step 1: Cross-view Coherent Attribute Reuse
    V1 = view_cluster[0]
    projected_v1 = []
    for G in gaussians:
        mu_2d, sigma_2d = project_gaussian_2d(G, V1)
        projected_v1.append({'G': G, 'mu_2d': mu_2d, 'sigma_2d': sigma_2d, 'alpha': G.alpha, 'color': G.color})

    all_projected = []
    for v_idx in range(num_views):
        current_view_gaussians = []
        for proj_G in projected_v1:
            # Reuse attributes for adjacent views based on local consistency [S1]
            current_view_gaussians.append(proj_G)
        all_projected.append(current_view_gaussians)

    # Step 2: View-coherent Remapping
    # Reorder data structures to ensure coalesced memory access [S1]
    remapped_data = remap_for_coalescing(all_projected, view_cluster)

    # Step 3: Rasterization per Tile
    for v_idx in range(num_views):
        V_j = view_cluster[v_idx]
        img_h, img_w = get_resolution(V_j)
        tiles = generate_tiles(img_w, img_h, tile_size)
        tile_buffers = []

        for tile in tiles:
            contributing = cull_gaussians(all_projected[v_idx], tile)
            contributing.sort(key=lambda g: g['G'].depth)
            tile_pixels = rasterize_tile(contributing, tile, V_j)
            tile_buffers.append(tile_pixels)

        images[v_idx] = assemble_image(tile_buffers, img_w, img_h)

    return images

def project_gaussian_2d(G, camera):
    """Project 3D Gaussian to 2D screen space."""
    # Transform mean and covariance to camera space and apply perspective projection
    return G.mu_2d, G.sigma_2d

def cull_gaussians(projected_gaussians, tile):
    """Filter Gaussians that do not overlap with the tile."""
    return [g for g in projected_gaussians if overlaps(g, tile)]

def rasterize_tile(contributing_gaussians, tile, camera):
    """Alpha blend Gaussians onto the pixels of a tile."""
    pixels = [[(0.0, 0.0, 0.0) for _ in range(tile.width)] for _ in range(tile.height)]
    for y in range(tile.y0, tile.y1):
        for x in range(tile.x0, tile.x1):
            alpha_acc = 0.0
            color_acc = (0.0, 0.0, 0.0)
            for g in contributing_gaussians:
                pdf = evaluate_gaussian_pdf(g.mu_2d, g.sigma_2d, (x, y))
                contrib_alpha = g.alpha * pdf
                color = g.color
                color_acc = tuple(c1 * (1.0 - c2) + c3 * c2 for c1, c2, c3 in zip(color_acc, contrib_alpha, color))
                alpha_acc += contrib_alpha * (1.0 - alpha_acc)
            pixels[y - tile.y0][x - tile.x0] = color_acc
    return pixels

def remap_for_coalescing(all_projected_gaussians, view_cluster):
    """Reorder Gaussian contributions and pixel indices for coalesced access [S1]."""
    # Reorganize data so adjacent threads access adjacent memory
    pass

def get_resolution(camera):
    return camera.image_height, camera.image_width

def generate_tiles(width, height, tile_size):
    tiles = []
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            tiles.append({'x0': x, 'y0': y, 'x1': min(x + tile_size, width), 'y1': min(y + tile_size, height), 'width': min(tile_size, width - x), 'height': min(tile_size, height - y)})
    return tiles

def assemble_image(tile_buffers, width, height):
    image = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    for tile_buf in tile_buffers:
        for y in range(tile_buf.height):
            for x in range(tile_buf.width):
                image[tile_buf.y0 + y][tile_buf.x0 + x] = tile_buf.pixels[y][x]
    return image
```

### Edge Cases and Pitfalls
*   **High-Frequency Specular Effects:** The Cross-view Coherent Attribute Reuse strategy relies on local consistency within view clusters. Scenes with high-frequency specular effects may exhibit visual artifacts because the assumption of attribute coherence breaks down [S1].
*   **Dynamic Scenes:** The current framework is restricted to static scenes and does not support dynamic content [S1].
*   **Cluster Size Trade-off:** Increasing the cluster size $|V|$ improves rendering speed but may reduce high-fidelity rendering quality [S1].

## Operating characteristics
*   **Time Complexity:** The method reduces redundant computation by reusing attributes across adjacent views, leading to significant speedups compared to full-frame 3DGS [S1]. On the Synthetic Blender dataset at 2K resolution, it achieves 88 FPS, compared to 34 FPS without reuse and 67 FPS without remapping [S1].
*   **Memory Complexity:** The View-coherent Remapping step optimizes memory access patterns, reducing latency from uncoalesced accesses [S1].
*   **Measured Performance:**
    *   **Synthetic Blender 2K:** 88 FPS (Full), 34 FPS (w/o Reuse), 67 FPS (w/o Remap) [S1].
    *   **Synthetic Blender 4K:** 56 FPS (Full), 22 FPS (w/o Reuse), 41 FPS (w/o Remap) [S1].
    *   **Mip-NeRF 360 2K:** 30 FPS (Full), 12 FPS (w/o Reuse), 21 FPS (w/o Remap) [S1].
    *   **Mip-NeRF 360 4K:** 16 FPS (Full), 6.4 FPS (w/o Reuse), 11 FPS (w/o Remap) [S1].
*   **Quality:** CoherentRaster achieves higher PSNR than MPI-based frameworks (e.g., 20.84/21.28 dB on Synthetic Blender at 2K/4K for MPI) by avoiding discretization artifacts from limited depth planes [S1].
*   **Strengths:** Real-time rendering on high-resolution LFDs (beyond 2K for real-world scenes); eliminates redundant multi-view computation; resolves uncoalesced memory access [S1].
*   **Limitations:** Restricted to static scenes; potential artifacts in scenes with high-frequency specular effects due to view coherence assumptions [S1].

## Background
CoherentRaster was introduced as a real-time 3DGS-based light field rendering framework for Light Field Displays (LFDs) [S1]. It addresses the limitations of previous methods like Subpixel-3DGS (redundant computation, uncoalesced memory) and MPI-based frameworks (poor scaling, discretization artifacts) [S1]. The method was developed to enable real-time rendering for high-resolution multi-view displays, a task previously unattainable with standard 3DGS pipelines due to computational redundancy [S1].

## Sources
[S1] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
