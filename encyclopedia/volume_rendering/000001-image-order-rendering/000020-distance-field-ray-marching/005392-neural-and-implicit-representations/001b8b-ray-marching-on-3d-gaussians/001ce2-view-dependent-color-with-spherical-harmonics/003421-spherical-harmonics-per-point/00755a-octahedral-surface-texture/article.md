# Octahedral Surface Texture

Also called: Paired Octahedral Surface and View-Dependent Textures

## Overview
Octahedral Surface Texture is a per-cell appearance representation that replaces spherical harmonics with an $8 \times 8$ RGB texture projected onto a Voronoi cell's surface [S1, unofficial]. It solves the problem of limited spatial appearance variation within a single primitive by allowing color to vary across the cell's image footprint, enabling larger cells to represent spatial detail that would otherwise require additional primitives [S1, unofficial]. It sets itself apart from its parent [Spherical Harmonics Per Point](7172-spherical-harmonics-per-point.md) by halving the appearance values required for each cell evaluation while providing a continuous, singularity-free directional mapping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The hit point $\mathbf{x}$ of a ray intersecting a Voronoi cell $V_i$, the site position $\mathbf{p}_i$ of that cell, and the per-cell texture $T_i$ [S1, unofficial].
*   **Output:** The sampled color $\mathbf{c}$ at the hit point [S1, unofficial].

**Data Structures:**
*   **Texture $T_i$:** An $8 \times 8$ grid of RGB values [S1, unofficial]. Each texel stores 3 floating-point components [S1, unofficial]. Total size: $64 \times 3$ floats per cell [S1, unofficial].

**Steps:**
1.  **Compute Direction:** Calculate the unit direction vector $\mathbf{d}$ from the site to the hit point:
    $$ \mathbf{d} = \frac{\mathbf{x} - \mathbf{p}_i}{\|\mathbf{x} - \mathbf{p}_i\|} $$
2.  **Project to Octahedron:** Project $\mathbf{d}$ onto the unit octahedron using $\ell_1$ normalization to obtain coordinates $\mathbf{q}$:
    $$ \mathbf{q} = \frac{\mathbf{d}}{|d_x| + |d_y| + |d_z|} $$
3.  **Map to Texture Coordinates:** Convert $\mathbf{q}$ to 2D texture coordinates $(u, v) \in [-1, 1]^2$ based on the sign of $d_z$:
    $$ (u, v) = \begin{cases} (q_x, q_y) & \text{if } d_z \geq 0 \\ ((1 - |q_y|) \operatorname{sign}(q_x), (1 - |q_x|) \operatorname{sign}(q_y)) & \text{if } d_z < 0 \end{cases} $$
    The upper hemisphere maps directly to the square texture, while the lower hemisphere unfolds to the surrounding region to maintain continuity across the texture boundary [S1, unofficial].
4.  **Sample Texture:** Rescale $(u, v)$ from $[-1, 1]^2$ to texel space and perform bilinear interpolation to retrieve the color $\mathbf{c}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sign(x):
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length)

def octahedral_surface_texture(hit_point, site, texture):
    # 1. Compute unit direction
    direction = (hit_point[0] - site[0], hit_point[1] - site[1], hit_point[2] - site[2])
    d = normalize(direction)

    # 2. Project to unit octahedron (l1 normalization)
    l1_norm = abs(d[0]) + abs(d[1]) + abs(d[2])
    q = (d[0] / l1_norm, d[1] / l1_norm, d[2] / l1_norm)

    # 3. Map to texture coordinates (u, v) in [-1, 1]
    if d[2] >= 0:
        u, v = q[0], q[1]
    else:
        u = (1.0 - abs(q[1])) * sign(q[0])
        v = (1.0 - abs(q[0])) * sign(q[1])

    # 4. Sample texture
    # Rescale u, v from [-1, 1] to [0, 1] for standard texture lookup
    u_norm = (u + 1.0) / 2.0
    v_norm = (v + 1.0) / 2.0

    # Bilinear interpolation on the 8x8 RGB texture
    u_idx = u_norm * 7.0
    v_idx = v_norm * 7.0
    u0, v0 = int(u_idx), int(v_idx)
    u1, v1 = min(u0 + 1, 7), min(v0 + 1, 7)
    du, dv = u_idx - u0, v_idx - v0

    c00 = texture[v0][u0]
    c10 = texture[v0][u1]
    c01 = texture[v1][u0]
    c11 = texture[v1][u1]

    color = [
        (1.0 - du) * (1.0 - dv) * c00[0] + du * (1.0 - dv) * c10[0] + (1.0 - du) * dv * c01[0] + du * dv * c11[0],
        (1.0 - du) * (1.0 - dv) * c00[1] + du * (1.0 - dv) * c10[1] + (1.0 - du) * dv * c01[1] + du * dv * c11[1],
        (1.0 - du) * (1.0 - dv) * c00[2] + du * (1.0 - dv) * c10[2] + (1.0 - du) * dv * c01[2] + du * dv * c11[2]
    ]
    return color
```

**Parameters:**
*   **Texture Size:** $8 \times 8$ RGB [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Direction:** If $\mathbf{x} = \mathbf{p}_i$, the direction is undefined [G]. A guard should handle division by zero in normalization [G].
*   **Boundary Continuity:** The mapping is designed to be continuous across the texture boundary [S1, unofficial]. Incorrect handling of the $\operatorname{sign}(0)$ case in the lower hemisphere mapping can cause artifacts [G].

## Subtopics

### Octahedral Appearance Textures
A technique to store view-dependent color using octahedral maps to add spatial and directional detail while keeping appearance traffic bounded, replacing spherical harmonics [S1, unofficial]. It is chosen when the primary goal is to reduce per-cell appearance cost while maintaining spatial variation within a cell, as opposed to using spherical harmonics which require more coefficients for similar directional accuracy [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per cell evaluation [S1, unofficial]. The operations involve a few vector arithmetic operations and a texture lookup [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per cell [S1, unofficial]. Each cell stores a fixed $8 \times 8$ RGB texture ($64 \times 3$ floats) [S1, unofficial]. This is significantly less than spherical harmonics, which require more coefficients for comparable directional accuracy [S1, unofficial].
*   **Performance:** The method reduces appearance traffic and per-cell evaluation cost compared to spherical harmonics [S1, unofficial]. It allows for larger cells, reducing the total number of primitives needed to represent spatial detail [S1, unofficial].
*   **Strengths:** Low distortion, no polar singularities, continuous across texture boundaries, reduced memory footprint compared to SH [S1, unofficial].
*   **Limitations:** The $8 \times 8$ resolution may not capture high-frequency spatial details as well as denser primitives or higher-resolution textures [S1, unofficial]. It is limited to the specific Voronoi cell structure where the site is interior and the map from direction to surface is a bijection [S1, unofficial].
*   **When to use:** When rendering with a fixed budget of primitives and needing to balance spatial and directional appearance detail with memory constraints [S1, unofficial].
*   **When not to use:** When extremely high-frequency spatial detail is required within a single cell, or when the primitive structure does not allow for a bijection between direction and surface point [S1, unofficial].

## Background
The approach is part of a broader effort to optimize explicit radiance-field methods by reducing per-cell appearance cost and enabling larger cells to represent spatial detail [S1, unofficial]. It builds on the concept of textured Gaussians [Chao et al. 2025] but adapts it for Voronoi-based rendering where appearance lookup is part of the per-cell traversal loop [S1, unofficial]. The octahedral mapping technique itself is based on [Cigolle et al. 2014] [S1, unofficial].

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
