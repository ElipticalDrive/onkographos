# Voronoi Ray Tracing

Also called: VoroTracing

## Overview
Voronoi Ray Tracing is a differentiable ray-based rendering method for novel view synthesis that co-designs scene representation, optimization, and GPU execution to achieve real-time throughput by reducing traversal length, per-cell work, and memory traffic [S1, unofficial]. It replaces global bounding volume hierarchy (BVH) intersections with local adjacency traversal through a fixed-budget Voronoi partition, using compact octahedral appearance textures and surface-concentrated opacity to enable early termination [S1, unofficial]. It is distinguished from its parent [Voronoi Diagram Traversal with Local Adjacency](23245-voronoi-diagram-traversal-with-local-adjacency.md) by its specific optimization of per-cell costs (exponential density, octahedral textures) and its inference stack (Morton ordering, warp-coherent tiling, cell skipping), and from its sibling [Voronoi Grid Radiative Transfer](23840-voronoi-grid-radiative-transfer.md) by its focus on differentiable novel view synthesis with fixed-budget point initialization rather than grid-based radiative transfer [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ camera rays (origin $\mathbf{o}$, direction $\mathbf{d}$), a fixed set of $K$ Voronoi sites (centers) $\{\mathbf{c}_i\}_{i=1}^K$, and associated per-site attributes (density, appearance textures) [S1, unofficial].
*   **Outputs:** Color $\mathbf{C}$ and accumulated depth $\mathbf{D}$ for each pixel [G].

**Data Structures:**
1.  **Voronoi Sites:** A list of $K$ sites. Each site $i$ contains:
    *   Center position $\mathbf{c}_i \in \mathbb{R}^3$ [S1, unofficial].
    *   Density parameter $\alpha_i \in \mathbb{R}$ (optimized) [S1, unofficial].
    *   Diffuse texture coordinates and data [S1, unofficial].
    *   View-dependent texture coordinates and data [S1, unofficial].
    *   Adjacency list: Indices of neighboring sites sharing a Voronoi face [S1, unofficial].
2.  **Octahedral Textures:**
    *   **Diffuse Map:** Resolution $R_d \times R_d$ (typically $8 \times 8$) [S1, unofficial]. Stores spatially varying diffuse color.
    *   **View-Dependent Map:** Resolution $R_v \times R_v$ (typically $8 \times 8$) [S1, unofficial]. Stores view-dependent residual color.
    *   Coordinates are mapped from the 3D site position to the 2D octahedral texture space using standard octahedral mapping [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize $K=2,000,000$ sites from dense image matching [S1, unofficial].
    *   Do not prune, densify, or downsample [S1, unofficial].
    *   Optimize site positions, density parameters $\alpha_i$, and texture values using a differentiable renderer [S1, unofficial].

2.  **Density Parameterization:**
    *   Compute density $\sigma$ from parameter $\alpha$ using an exponential parameterization [S1, unofficial]:
        $$ \sigma = \exp(\alpha) $$
    *   This formulation concentrates opacity on surfaces, encouraging transparent free space and early termination at compact surfaces [S1, unofficial].

3.  **Ray Traversal (Local Adjacency):**
    *   Start ray at origin $\mathbf{o}$ [G].
    *   Find the initial cell containing $\mathbf{o}$ by finding the nearest site $\mathbf{c}_{start}$ [G].
    *   While ray is within bounds and accumulated opacity $< 1 - \epsilon$:
        a.  **Evaluate Current Cell:**
            i.  Compute distance $t$ from ray origin to the current cell boundary in direction $\mathbf{d}$ [G].
            ii. Sample diffuse texture at the intersection point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ using octahedral mapping [S1, unofficial].
            iii. Sample view-dependent texture at $\mathbf{p}$ and view direction $\mathbf{d}$ [S1, unofficial].
            iv. Compute color $\mathbf{C}_{cell}$ and opacity $\tau_{cell}$ for the segment [G].
            v.  **Cell Skipping:** If the contribution of the cell is below threshold $\theta = 10^{-3}$, skip further evaluation of this cell [S1, unofficial].
        b.  **Composite:**
            $$ \mathbf{C}_{out} = \mathbf{C}_{cell} \tau_{cell} + \mathbf{C}_{in} (1 - \tau_{cell}) $$
            $$ \mathbf{D}_{out} = \mathbf{D}_{in} (1 - \tau_{cell}) + t \tau_{cell} $$
        c.  **Advance:**
            i.  Move ray origin to $\mathbf{o} + t\mathbf{d}$ [G].
            ii. Identify the next cell by traversing the local adjacency list of the current site [S1, unofficial].
            iii. Update current site to the neighbor [S1, unofficial].

4.  **GPU Acceleration:**
    *   **Morton Cell Ordering:** Sort cells by Morton code to improve spatial locality [S1, unofficial].
    *   **Warp-Coherent Tiling:** Schedule rays in warps such that rays in the same warp traverse similar spatial regions [S1, unofficial].
    *   **Aligned Texture Loads:** Ensure texture coordinates are aligned to minimize bank conflicts [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def octahedral_map(x, y, z):
    """Map 3D point to 2D octahedral texture coordinates [0, 1]."""
    abs_sum = abs(x) + abs(y) + abs(z)
    if abs_sum < 1e-8:
        return 0.5, 0.5
    u = (x / abs_sum + 1.0) * 0.5
    v = (y / abs_sum + 1.0) * 0.5
    return u, v

def sample_2d_texture(tex, u, v, width, height):
    """Bilinear sample a 2D texture array at normalized coordinates."""
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    u_idx = int(u * (width - 1))
    v_idx = int(v * (height - 1))
    # Return RGB tuple (simplified for clarity)
    return tex[v_idx][u_idx]

def compute_density(alpha):
    """Exponential density parameterization."""
    return math.exp(alpha)

def traverse_voronoi_ray(ray_origin, ray_direction, sites, adjacencies, 
                         diffuse_maps, vd_maps, diffuse_res, vd_res, 
                         skip_threshold=1e-3):
    """
    Traverse a single ray through the Voronoi partition.
    
    Args:
        ray_origin: (x, y, z)
        ray_direction: (x, y, z) normalized
        sites: List of site dicts with keys: pos, alpha, diffuse_uv, vd_uv
        adjacencies: List of lists, adjacencies[i] contains indices of neighbors of site i
        diffuse_maps: List of 2D arrays for diffuse textures
        vd_maps: List of 2D arrays for view-dependent textures
        diffuse_res: (W, H) for diffuse maps
        vd_res: (W, H) for view-dependent maps
        skip_threshold: Threshold for low-contribution cell skipping
        
    Returns:
        color: (r, g, b)
        depth: float
    """
    # 1. Find initial site (nearest neighbor)
    min_dist = float('inf')
    current_site_idx = 0
    for i, site in enumerate(sites):
        dx = site['pos'][0] - ray_origin[0]
        dy = site['pos'][1] - ray_origin[1]
        dz = site['pos'][2] - ray_origin[2]
        dist = dx*dx + dy*dy + dz*dz
        if dist < min_dist:
            min_dist = dist
            current_site_idx = i
            
    current_site = sites[current_site_idx]
    
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_depth = 0.0
    accumulated_opacity = 0.0
    
    # Ray marching loop
    while accumulated_opacity < 0.999:
        # 2. Compute intersection with current cell boundary
        min_t = float('inf')
        next_site_idx = -1
        
        for neighbor_idx in adjacencies[current_site_idx]:
            neighbor = sites[neighbor_idx]
            # Plane equation for bisector between current_site and neighbor
            nx = neighbor['pos'][0] - current_site['pos'][0]
            ny = neighbor['pos'][1] - current_site['pos'][1]
            nz = neighbor['pos'][2] - current_site['pos'][2]
            
            p0x = (current_site['pos'][0] + neighbor['pos'][0]) / 2.0
            p0y = (current_site['pos'][1] + neighbor['pos'][1]) / 2.0
            p0z = (current_site['pos'][2] + neighbor['pos'][2]) / 2.0
            
            denom = ray_direction[0]*nx + ray_direction[1]*ny + ray_direction[2]*nz
            
            if abs(denom) > 1e-6:
                t = ((p0x - ray_origin[0])*nx + (p0y - ray_origin[1])*ny + (p0z - ray_origin[2])*nz) / denom
                if t > 1e-4 and t < min_t:
                    min_t = t
                    next_site_idx = neighbor_idx
        
        if next_site_idx == -1:
            break # Ray escaped or no valid neighbor found
            
        # 3. Evaluate cell contribution
        intersection_point = (
            ray_origin[0] + min_t * ray_direction[0],
            ray_origin[1] + min_t * ray_direction[1],
            ray_origin[2] + min_t * ray_direction[2]
        )
        
        # Sample textures
        u_diff, v_diff = octahedral_map(intersection_point[0], intersection_point[1], intersection_point[2])
        u_vd, v_vd = octahedral_map(intersection_point[0], intersection_point[1], intersection_point[2])
        
        diffuse_color = sample_2d_texture(diffuse_maps[current_site_idx], u_diff, v_diff, diffuse_res[0], diffuse_res[1])
        vd_color = sample_2d_texture(vd_maps[current_site_idx], u_vd, v_vd, vd_res[0], vd_res[1])
        
        # Combine appearance (additive view-dependent component)
        cell_color = (
            diffuse_color[0] + vd_color[0],
            diffuse_color[1] + vd_color[1],
            diffuse_color[2] + vd_color[2]
        )
        
        # Compute opacity for segment of length min_t
        density = compute_density(current_site['alpha'])
        tau = 1.0 - math.exp(-density * min_t)
        
        # Cell skipping
        if tau < skip_threshold:
            pass
        else:
            # Composite
            alpha_term = tau * (1.0 - accumulated_opacity)
            accumulated_color = (
                accumulated_color[0] + cell_color[0] * alpha_term,
                accumulated_color[1] + cell_color[1] * alpha_term,
                accumulated_color[2] + cell_color[2] * alpha_term
            )
            accumulated_depth += min_t * alpha_term
            accumulated_opacity += alpha_term
            
        # Advance to next cell
        ray_origin = intersection_point
        current_site_idx = next_site_idx
        current_site = sites[current_site_idx]
        
    return accumulated_color, accumulated_depth
```

## Operating characteristics
*   **Time Complexity:** Dominated by traversal length (cells per ray) and per-cell work (texture sampling) [S1, unofficial]. Traversal length is reduced to approximately 50 cells per ray [S1, unofficial].
*   **Memory Complexity:** Fixed budget of 2M cells [S1, unofficial]. Memory footprint is determined by site attributes and texture sizes [S1, unofficial]. Octahedral diffuse map resolution of $8 \times 8$ is used, trading memory for fidelity [S1, unofficial].
*   **Performance:** On an NVIDIA RTX 5090, VoroTracing achieves 623 FPS on the Mip-NeRF 360 dataset [S1, unofficial]. This is 3.2× faster than the fastest prior ray-based method and 2.8× faster than 3D Gaussian Splatting [S1, unofficial]. It renders roughly 2× faster than listed rasterizers [S1, unofficial].
*   **Strengths:** Real-time throughput, flexibility of ray-based rendering (supports fisheye, rolling-shutter, motion-blur, depth-of-field), competitive appearance quality [S1, unofficial].
*   **Limitations:** Fixed budget of 2M cells, half the Radiant Foam budget on outdoor scenes, cannot add cells later to recover underrepresented regions [S1, unofficial].
*   **When to use:** When real-time novel view synthesis is required with ray-based flexibility and competitive quality [S1, unofficial].
*   **When not to use:** When dynamic scene adaptation (densification/pruning) is necessary to handle underrepresented regions, or when higher fidelity is required at the cost of speed [S1, unofficial].

## Background
Voronoi Ray Tracing builds on the Radiant Foam baseline [Govindarajan et al. 2025], which introduced representing the scene as a Voronoi partition with adjacency traversal [S1, unofficial]. VoroTracing optimizes per-cell costs by replacing spherical harmonics with octahedral textures, using exponential density parameterization, and applying a GPU-optimized inference stack [S1, unofficial]. It was introduced to show that differentiable ray tracing can match or exceed the throughput of rasterized novel-view-synthesis baselines [S1, unofficial].

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
