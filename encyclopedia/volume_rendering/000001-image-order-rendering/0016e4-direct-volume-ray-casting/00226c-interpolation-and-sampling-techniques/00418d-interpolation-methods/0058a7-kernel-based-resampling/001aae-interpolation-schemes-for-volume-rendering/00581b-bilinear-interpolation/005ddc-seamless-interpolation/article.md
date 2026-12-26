# Seamless Interpolation

Also called: TileTree seamless interpolation, n-leaf interpolation

## Overview
Seamless Interpolation is a method for rendering smooth surfaces stored in hierarchical tile-based structures (TileTrees) that eliminates pixelated appearance and interpolation seams at tile boundaries [S1]. It solves the problem of discontinuous color transitions when sampling from partially covered faces or n-leaves by computing a weighted sum of contributions from up to three adjacent face tiles ($T_x, T_y, T_z$) based on the surface normal [S1]. It differs from standard bilinear interpolation by explicitly handling multi-face visibility via binary alpha flags and normal-based dampening to ensure continuity across adaptive resolution boundaries and partial coverage areas [S1].

## How it works
**Inputs and Outputs:**
- Input: A point $P$ in 3D space, the surface normal $\mathbf{n}$ at $P$, and the TileTree data structure containing tiles $T_x, T_y, T_z$ [S1].
- Output: A final color $c$ at $P$ [S1].

**Data Structures:**
- **Tile:** A block of texture data. Each sample within a tile stores:
  - Color $C$ (RGB) [S1].
  - Alpha flag $\alpha$ (binary or interpolated float): Indicates if the sample corresponds to the enclosed surface. Stored in the alpha channel [S1].
- **TileTree:** Hierarchical structure of tiles. Tiles may have different resolutions (adaptive resolution) [S1]. Neighboring tiles share a one-pixel border replication [S1].

**Steps:**

1. **Identify Contributing Tiles:**
   Determine the three tiles $T_x, T_y, T_z$ corresponding to the faces aligned with the surface normal $\mathbf{n}$ [S1]. At most three faces contribute, selected by the dominant components of $\mathbf{n}$ [S1].

2. **Fetch Samples and Flags:**
   For each contributing tile $T_i$ (where $i \in \{x, y, z\}$), fetch the color $c_i$ and the interpolated alpha flag $\alpha_i$ at the projection of $P$ onto the tile face [S1]. If a sample is undefined (e.g., in boundary-leaves or n-leaves interior where the surface does not cover the entire tile), fill the undefined color by reading from the neighboring leaf tile [S1]. The flag $\alpha_i$ is interpolated using hardware bilinear filtering [S1]. It equals 1 if the tile contains proper samples for the surface and drops to 0 when irrelevant [S1].

3. **Compute Dampening Factors:**
   To ensure robustness and prevent multiple flags from being 1 simultaneously, dampen the flags using the surface normal $\mathbf{n} = (n_x, n_y, n_z)$ [S1]:
   $$
   d_i = \frac{|n_i|}{\max(|n_x|, |n_y|, |n_z|)}
   $$
   where $i \in \{x, y, z\}$ [S1].

4. **Compute Weights:**
   Calculate the weights $w_x, w_y, w_z$ using the dampened flags [S1]. Add a small epsilon $\epsilon$ to $\alpha_i$ to avoid division by zero [S1]:
   $$
   w_x = \frac{\alpha_x d_x (1 - \alpha_y d_y) (1 - \alpha_z d_z)}{\alpha_x d_x (1 - \alpha_y d_y) (1 - \alpha_z d_z) + \alpha_y d_y (1 - \alpha_z d_z) (1 - \alpha_x d_x) + \alpha_z d_z (1 - \alpha_x d_x) (1 - \alpha_y d_y)}
   $$
   $$
   w_y = \frac{\alpha_y d_y (1 - \alpha_z d_z) (1 - \alpha_x d_x)}{\text{denominator}}
   $$
   $$
   w_z = \frac{\alpha_z d_z (1 - \alpha_x d_x) (1 - \alpha_y d_y)}{\text{denominator}}
   $$
   The denominator is the sum of the numerators [S1].

5. **Compute Final Color:**
   $$
   c = \frac{c_x w_x + c_y w_y + c_z w_z}{w_x + w_y + w_z}
   $$

6. **Adaptive Resolution Handling:**
   If tiles have different resolutions, force the color of higher-resolution border samples to match the bilinear interpolation of the lower-resolution samples to prevent high-frequency discontinuities [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bilinear_interpolate(grid, u, v):
    # Standard bilinear interpolation assuming grid is a 2D array of (color, alpha) tuples
    # u, v are normalized coordinates in [0, 1]
    w, h = grid.shape
    u0, v0 = int(u * (w - 1)), int(v * (h - 1))
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    fu, fv = u * (w - 1) - u0, v * (h - 1) - v0
    c00, a00 = grid[u0, v0]
    c10, a10 = grid[u1, v0]
    c01, a01 = grid[u0, v1]
    c11, a11 = grid[u1, v1]
    c = (1-fu)*(1-fv)*c00 + fu*(1-fv)*c10 + (1-fu)*fv*c01 + fu*fv*c11
    a = (1-fu)*(1-fv)*a00 + fu*(1-fv)*a10 + (1-fu)*fv*a01 + fu*fv*a11
    return c, a

def seamless_interpolation(point_p, surface_normal_n, tile_tree):
    nx, ny, nz = surface_normal_n
    max_abs_n = max(abs(nx), abs(ny), abs(nz))
    if max_abs_n < 1e-8:
        max_abs_n = 1e-8  # [G] Guard against zero-length normal

    # Access tiles aligned with the normal axes
    tile_x = tile_tree.get_tile(point_p, 'x')
    tile_y = tile_tree.get_tile(point_p, 'y')
    tile_z = tile_tree.get_tile(point_p, 'z')

    # Fetch samples via hardware bilinear filtering
    c_x, alpha_x = bilinear_interpolate(tile_x, point_p.u, point_p.v)
    c_y, alpha_y = bilinear_interpolate(tile_y, point_p.u, point_p.v)
    c_z, alpha_z = bilinear_interpolate(tile_z, point_p.u, point_p.v)

    # Fill undefined colors from neighboring leaf tiles
    if c_x is None: c_x, alpha_x = bilinear_interpolate(tile_x.neighbor, point_p.u, point_p.v)
    if c_y is None: c_y, alpha_y = bilinear_interpolate(tile_y.neighbor, point_p.u, point_p.v)
    if c_z is None: c_z, alpha_z = bilinear_interpolate(tile_z.neighbor, point_p.u, point_p.v)

    # Compute dampening factors
    d_x = abs(nx) / max_abs_n
    d_y = abs(ny) / max_abs_n
    d_z = abs(nz) / max_abs_n

    # Compute weights with epsilon added to flags
    epsilon = 1e-6  # [G] Small constant to prevent division by zero
    ad_x = (alpha_x + epsilon) * d_x
    ad_y = (alpha_y + epsilon) * d_y
    ad_z = (alpha_z + epsilon) * d_z

    num_x = ad_x * (1 - ad_y) * (1 - ad_z)
    num_y = ad_y * (1 - ad_z) * (1 - ad_x)
    num_z = ad_z * (1 - ad_x) * (1 - ad_y)

    denom = num_x + num_y + num_z
    if denom == 0:
        return c_x  # [G] Fallback if all dampened flags are zero

    w_x = num_x / denom
    w_y = num_y / denom
    w_z = num_z / denom

    # Compute final color
    final_color = (c_x * w_x + c_y * w_y + c_z * w_z) / (w_x + w_y + w_z)
    return final_color
```

**Parameters:**
- $\epsilon$: Small constant to prevent division by zero. Value not given in sources [G]. Typical value: $10^{-6}$ [G].
- Tile resolution: $2k+1$ pixels per side [S1].

**Edge Cases and Pitfalls:**
- **Multiple Flags = 1:** If multiple flags equal 1, weights become null/undefined. Solved by dampening with surface normal [S1].
- **All Flags = 0:** If all flags equal 0, weights are undefined. Solved by adding epsilon to flags [S1].
- **Discontinuous Normals:** The method is limited to smooth surfaces with continuous normal fields [S1].
- **Adaptive Resolution Boundaries:** Without specific treatment, boundaries between different resolution tiles produce high-frequency discontinuities. Solved by forcing higher-resolution border samples to match bilinear interpolation of lower-resolution samples [S1].

## Operating characteristics
- **Time Complexity:** Per-sample computation requires only a few multiplications and additions, relying on hardware bilinear filtering for flag interpolation [S1].
- **Memory Complexity:** Increases space overhead due to one-pixel border replication between neighboring tiles, especially for thick layers [S1].
- **Strengths:** Seamless interpolation over smooth surfaces; handles partial coverage and adaptive resolution; robust against geometric features between tile samples [S1].
- **Limitations:** Limited to smooth surfaces with continuous normal fields; increased memory usage for border replication; requires storing binary flags in alpha channel [S1].

## Background
Seamless Interpolation was introduced in the context of TileTrees, a hierarchical data structure for volume rendering [S1]. It was proposed to address the limitations of standard hardware interpolation when dealing with partially covered faces and n-leaves in tile-based volume rendering [S1]. The method relies on the graphics hardware interpolation capabilities and extends them with specific handling for tile boundaries and surface normals [S1].

## Sources
[S1] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
