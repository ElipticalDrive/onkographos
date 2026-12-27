# Texture Coordinate Generation for Volume

Also called: Half-texel offset coordinate generation, Texture Coordinate Generation for Display Region

## Overview
Generates normalized texture coordinates for the eight corners of a 3D volume box (or a sub-region thereof) to map the 3D texture correctly while applying half-texel offsets [S1, unofficial]. It solves the sampling misalignment problem in voxel rendering by ensuring texture lookups land in the center of texels rather than on their edges [S1, unofficial].

## How it works
**Inputs:**
1. `img_size`: A 3D integer vector $(W, H, D)$ representing the total dimensions of the texture space [S1, unofficial].
2. `min_corner`, `max_corner`: 3D integer vectors defining the sub-region bounds within `img_size` [S1, unofficial].

**Outputs:**
An array of eight normalized 3D texture coordinate vectors $(u, v, w)$ corresponding to the volume box vertices [S1, unofficial].

**Data Structures:**
- `fvec3`: A 3-component floating-point vector $(x, y, z)$ [S1, unofficial].
- `ivec3`: A 3-component integer vector [S1, unofficial].
- `texc`: An array of eight `fvec3` elements [S1, unofficial].

**Steps:**

1. **Validate Input:** Check if any dimension of `img_size` is zero. If so, abort and log an error [S1, unofficial].
2. **Compute Half-Texel Offsets:** Calculate the offset for each axis based on the inverse of the image dimensions [S1, unofficial]:
   $$
   dx = \frac{0.5}{W}, \quad dy = \frac{0.5}{H}, \quad dz = \frac{0.5}{D}
   $$
   Where $W, H, D$ are `img_size[0]`, `img_size[1]`, `img_size[2]` respectively [S1, unofficial].
3. **Compute Corner Coordinates:** Normalize the corner bounds to the $[0, 1]$ range and apply the half-texel offsets [S1, unofficial]:
   $$
   x_0 = \frac{\min\_corner[0]}{W} + dx, \quad x_1 = \frac{\max\_corner[0]}{W} - dx
   $$
   $$
   y_0 = \frac{\min\_corner[1]}{H} + dy, \quad y_1 = \frac{\max\_corner[1]}{H} - dy
   $$
   $$
   z_0 = \frac{\min\_corner[2]}{D} + dz, \quad z_1 = \frac{\max\_corner[2]}{D} - dz
   $$
   [S1, unofficial]
4. **Assign Texture Coordinates:** Populate the output array with the eight vertices in the following specific order [S1, unofficial]:
   1. $(x_0, y_0, z_1)$
   2. $(x_1, y_0, z_1)$
   3. $(x_1, y_1, z_1)$
   4. $(x_0, y_1, z_1)$
   5. $(x_0, y_0, z_0)$
   6. $(x_1, y_0, z_0)$
   7. $(x_1, y_1, z_0)$
   8. $(x_0, y_1, z_0)$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_texture_coordinates(img_size, min_corner, max_corner):
    W, H, D = img_size
    if W == 0 or H == 0 or D == 0:
        raise ValueError("Image size cannot contain zero dimensions.")
    dx = 0.5 / W
    dy = 0.5 / H
    dz = 0.5 / D
    x0 = (min_corner[0] / W) + dx
    x1 = (max_corner[0] / W) - dx
    y0 = (min_corner[1] / H) + dy
    y1 = (max_corner[1] / H) - dy
    z0 = (min_corner[2] / D) + dz
    z1 = (max_corner[2] / D) - dz
    return [
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
    ]
```

**Edge Cases and Pitfalls:**
- The source code contains a comment expressing uncertainty about why $z_1$ is used for the first four vertices and $z_0$ for the last four, suggesting the specific winding order or face culling requirements driving this arrangement are not well-documented [S1, unofficial].

## Subtopics

### [Texture Coordinate Margin Adjustment](17488-texture-coordinate-margin-adjustment.md)
A technique to fix white artifacts (empty texture spots) caused by rounding errors in shader texture lookups by modifying texture coordinates to add a small margin, preventing lookups outside the texture bounds. It addresses the issue where floating-point precision errors cause sampled coordinates to fall just outside the valid $[0, 1]$ range, resulting in sampling from empty or undefined regions, particularly in voxel engines using large texture atlases. Unlike [UV Contraction for Z-fighting Prevention](22185-uv-contraction-for-z-fighting-prevention.md), which shrinks the UV footprint to prevent bleed between atlas tiles, this method expands the valid lookup region slightly inward to tolerate boundary errors without altering the visual footprint of the texture.

## Operating characteristics
Not given in the sources.

## Background
Originated in the Visualization Library's `RaycastVolume` implementation, specifically in the `generateTextureCoordinates` method [S1, unofficial]. The method is used to bind geometry to 3D textures for raycasting volume rendering [S1, unofficial].

## Sources
[S1] RaycastVolume.cpp, https://visualizationlibrary.org/documentation/_raycast_volume_8cpp_source.html, fetched 2026-10-27 (unofficial)
