# Projective Space Texture Mapping with Multi-Resolution Templates

Also called: Inverse/Forward Projection Texture Indexing, Plenoptic Surface Texture Mapping, Projective Space Texture, Projective Texture Mapping for Volume, Pseudo-Solid Texturing

## Overview
This method assigns textures to any position within a volume object using a mathematical indexing function that connects 3D positions to 2D projective positions on a plenoptic surface [S1, unofficial]. It solves the problem of intermixing volumetric rendering with solid textures without requiring explicit $uv$-parameterization, avoiding the degradation of image quality often seen in procedural solid textures [S1, unofficial]. It sets itself apart from siblings like [Multi-constraints-based projective texture mapping](12075-multi-constraints-based-projective-texture-mapping.md) by explicitly utilizing multi-resolution intermediate templates and morphed texture images to mitigate aliasing artifacts known as the "cliff effect" [S1, unofficial].

## How it works
The method operates on a plenoptic surface parameterized by continuous variables $u \in [0, 1]$ and $v \in [0, 1]$ [S1, unofficial]. It uses a regular bounding shape (sphere, cylinder, or box) enclosing the volume as the projection target [S1, unofficial]. The core mechanism involves two phases: forward projection to generate multi-resolution intermediate templates, and inverse projection to map textures from a morphed image onto the volume [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volume object defined by voxels $p(X, Y, Z)$ [S1, unofficial].
    *   Plenoptic primitive centroid $O = (O_x, O_y, O_z)$ [S1, unofficial].
    *   Bounding shape enclosing the volume [S1, unofficial].
    *   Base texture image [S1, unofficial].
    *   Resolution parameters for intermediate templates ($x_d, y_d$) and morphed texture images [S1, unofficial].
*   **Outputs:**
    *   Textured volume rendering [S1, unofficial].

### Data Structures
*   **Intermediate Template:** A 2D image representing the plenoptic surface at a specific resolution [S1, unofficial].
    *   Dimensions: $x_d \times y_d$ [S1, unofficial].
    *   Resolution intervals: $\Delta u = 1/(x_d - 1)$ and $\Delta v = 1/(y_d - 1)$ [S1, unofficial].
    *   Pixel indexing: A pixel at continuous position $(u, v)$ is indexed by integral pair $(x, y)$ where $u = x \cdot \Delta u$ and $v = y \cdot \Delta v$ [S1, unofficial].
*   **Morphed Texture Image:** A 2D image resulting from warping/morphing operations on the base texture, aligned with the intermediate template [S1, unofficial].
*   **High-Resolution Patch:** A sub-region of the morphed texture image used for detailed rendering [S1, unofficial].
    *   Defined by vertices $(u_{a1}, v_{a1})$ and $(u_{a2}, v_{a2})$ where $u_{a1} < u_{a2}$ and $v_{a1} < v_{a2}$ [S1, unofficial].

### Steps

#### Phase 1: Forward Projection (Template Generation)
1.  **Define Plenoptic Surface:** Parameterize the surface using continuous variables $u \in [0, 1]$ and $v \in [0, 1]$ [S1, unofficial].
2.  **Adjust Ray Origin/Direction:** For a desired resolution interval $\Delta u, \Delta v$, adjust the origin and direction of the tracing ray in Direct Volume Rendering (DVR) or Direct Surface Rendering (DSR) [S1, unofficial].
3.  **Compute Ray Origin:** For a new high-resolution representation of a region with positions $(u_1, v_1)$ and $(u_2, v_2)$, and new resolution intervals $\Delta u_1 = 1/(x_{d1}-1)$ and $\Delta v_1 = 1/(y_{d1}-1)$, calculate the new origin of the tracing ray for integral coordinates $0 \le x_1 \le x_{d1}-1$ and $0 \le y_1 \le y_{d1}-1$:
    $$ Origin(u, v) = (u_1 + x_1 \cdot (u_2 - u_1) \cdot \Delta u_1, \ v_1 + y_1 \cdot (v_2 - v_1) \cdot \Delta v_1) $$
    [S1, unofficial]
4.  **Render Template:** Use DVR or DSR to generate the intermediate template at the specified resolution [S1, unofficial]. This equation (Eq. 1 in source) is used for adjusting the origin of the tracing ray in DVR/DSR to generate the plenoptic surface [S1, unofficial].

#### Phase 2: Inverse Projection (Texture Mapping)
1.  **Cast Ray:** For a voxel $p(X, Y, Z)$, cast a ray through the point and the plenoptic primitive centroid $(O_x, O_y, O_z)$ [S1, unofficial].
2.  **Determine Projective Position:** Determine the 2D projective position $(u, v)$ on the plenoptic surface where the ray intersects [S1, unofficial].
3.  **Map to Morphed Texture:** Map the continuous position $(u, v)$ to integral coordinates in the high-resolution patch of the morphed texture image [S1, unofficial].
4.  **Compute Patch Coordinates:** For a high-resolution patch positioned at rectangular area with vertices $(u_{a1}, v_{a1})$ and $(u_{a2}, v_{a2})$, calculate the position $(x_a, y_a)$ in the patch:
    $$ (x_a, y_a) = \left( \frac{u - u_{a1}}{\Delta u_a}, \ \frac{v - v_{a1}}{\Delta v_a} \right) $$
    where $\Delta u_a$ and $\Delta v_a$ are the resolution intervals of the high resolution patch, and $(u, v)$ are the coordinates of the position in the morphed texture image [S1, unofficial].
5.  **Sample Texture:** Sample the texture value at $(x_a, y_a)$ from the morphed texture image [S1, unofficial]. This equation (Eq. 2 in source) is used for projective space texture mapping during volume rendering (inverse projection) [S1, unofficial].

### Parameters
*   **Resolution of Morphed Texture Image:** Higher resolutions reduce aliasing artifacts [S1, unofficial]. Experiments show 128x128 pixels results in prominent cliff effects, while 1024x1024 pixels greatly improves image quality [S1, unofficial].
*   **Resolution of Intermediate Template:** Should match or exceed the morphed texture resolution to eliminate cliff-effect alias artifacts [S1, unofficial].

### Edge Cases and Pitfalls
*   **Cliff Effect:** A single pixel projected onto a surface almost parallel to the direction of projection is smeared over a relatively large area, introducing alias artifacts due to finite resolution [S1, unofficial]. This occurs even with procedural solid textures if the morphed texture image resolution is insufficient [S1, unofficial].
*   **Precision:** The method relies on continuous representation of the projective space texture model [S1, unofficial]. Finite resolution degrades quality [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def projective_space_texture_mapping(volume, centroid, bounding_shape, base_texture, morphed_texture, template_res):
    """
    Performs projective space texture mapping with multi-resolution templates.
    
    Args:
        volume: 3D list of voxels p(X, Y, Z).
        centroid: Tuple (Ox, Oy, Oz) representing the plenoptic primitive centroid.
        bounding_shape: Object defining the projection target (sphere, cylinder, box).
        base_texture: 2D list representing the base texture image.
        morphed_texture: 2D list resulting from warping/morphing base_texture.
        template_res: Tuple (xd, yd) for intermediate template resolution.
        
    Returns:
        Textured volume rendering as a 3D list.
    """
    # [G] Warping/morphing algorithm is not detailed in the sources.
    # We assume morphed_texture is provided as input.

    # Phase 1: Forward Projection (Template Generation)
    templates = {}
    for xd, yd in [template_res, (template_res[0] * 2, template_res[1] * 2)]:
        delta_u = 1.0 / (xd - 1)
        delta_v = 1.0 / (yd - 1)
        template = [[0.0] * yd for _ in range(xd)]

        for x1 in range(xd):
            for y1 in range(yd):
                # Calculate ray origin for forward projection (Eq. 1)
                u1, v1 = 0.0, 0.0
                u2, v2 = 1.0, 1.0
                origin_x = u1 + x1 * (u2 - u1) * delta_u
                origin_y = v1 + y1 * (v2 - v1) * delta_v

                # Ray direction towards centroid or determined by bounding shape intersection
                # [G] Specific ray direction calculation depends on bounding_shape geometry
                ray_origin = (origin_x, origin_y, 0.0)
                ray_direction = (centroid[0] - origin_x, centroid[1] - origin_y, centroid[2])

                # Render pixel value using DVR or DSR
                # [G] DVR/DSR implementation details are not provided in the sources.
                template[x1][y1] = render_pixel_dvr_dsr(ray_origin, ray_direction, volume, centroid)
        templates[(xd, yd)] = template

    # Phase 2: Inverse Projection (Texture Mapping)
    textured_volume = [[[[0.0] for _ in range(len(volume[0][0]))] for _ in range(len(volume[0]))] for _ in range(len(volume))]

    for X in range(len(volume)):
        for Y in range(len(volume[0])):
            for Z in range(len(volume[0][0])):
                p = (X, Y, Z)

                # Cast ray through voxel p and centroid
                ray_origin = p
                ray_direction = (centroid[0] - p[0], centroid[1] - p[1], centroid[2] - p[2])

                # Determine 2D projective position (u, v) on plenoptic surface
                # [G] Intersection logic with bounding_shape to find (u, v) is not detailed.
                u, v = compute_plenoptic_coordinates(ray_origin, ray_direction, bounding_shape)

                # Map (u, v) to morphed texture coordinates using a high-resolution patch
                # Assume the entire morphed texture acts as the patch for simplicity
                ua1, va1 = 0.0, 0.0
                ua2, va2 = 1.0, 1.0
                mx = len(morphed_texture[0])
                my = len(morphed_texture)
                delta_ua = 1.0 / (mx - 1)
                delta_va = 1.0 / (my - 1)

                # Compute patch coordinates (Eq. 2)
                xa = (u - ua1) / delta_ua
                ya = (v - va1) / delta_va

                # Clamp to valid texture range
                xa = max(0.0, min(xa, mx - 1))
                ya = max(0.0, min(ya, my - 1))

                # Sample texture
                textured_volume[X][Y][Z] = sample_texture_bilinear(morphed_texture, xa, ya)

    return textured_volume

def render_pixel_dvr_dsr(origin, direction, volume, centroid):
    # [G] DVR/DSR ray marching implementation. Returns color/value.
    return 0.0

def compute_plenoptic_coordinates(origin, direction, bounding_shape):
    # [G] Intersects ray with bounding shape to find continuous (u, v) in [0, 1].
    return 0.5, 0.5

def sample_texture_bilinear(texture, x, y):
    # Standard bilinear interpolation
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, len(texture[0]) - 1), min(y0 + 1, len(texture) - 1)
    fx, fy = x - x0, y - y0
    top = texture[y0][x0] * (1 - fx) + texture[y0][x1] * fx
    bottom = texture[y1][x0] * (1 - fx) + texture[y1][x1] * fx
    return top * (1 - fy) + bottom * fy
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Experiments show that a morphed texture image size of 128x128 pixels results in prominent cliff effects, while 1024x1024 pixels greatly improves image quality [S1, unofficial].
*   **Strengths:** Avoids degradation of rendered image quality compared to procedural solid textures; interpolates texture to resolutions exceeding that of the texture map; does not require $uv$-parameterization [S1, unofficial].
*   **Limitations:** Finite resolution of the morphed texture image can still degrade quality and introduce alias artifacts (cliff effect) if not sufficiently high [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method was introduced in "Texture Mapping Volume Objects" (2005) [S1, unofficial]. It builds on earlier work by Bier and Sloan (1986) on two-part texture mapping, which mapped texture onto a bounding intermediate surface and then projected it onto the object [S1, unofficial]. It also relates to solid textures as demonstrated by Winter [Win02] [S1, unofficial]. The method addresses the intermixing of volumetric rendering and solid textures, using plenoptic indexing functions as pseudo-procedure functional models [S1, unofficial].

## Sources
[S1] Texture Mapping Volume Objects, https://doi.org/10.2312/vvg.20051006, fetched 2026-10-30 (unofficial)
