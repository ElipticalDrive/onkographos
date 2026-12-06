# Textured Area Lights Sampling

Also called: Mipmapped Radiant Flux Sampling

## Overview
Textured Area Lights Sampling is a method to store and sample radiant flux information on area light surfaces using texture mapping and mipmapping to approximate the entire radiant flux of an intersection area [S2, unofficial]. It builds on [LPV Voxelization Sampling](15815-lpv-voxelization-sampling.md) by voxelizing light triangles into the LPV grid and creating Virtual Point Lights at intersection areas to simulate direct illumination [S1, unofficial]. It sets itself apart from [Radiance Distribution Approximation for Non-Homogeneous Lights](15820-radiance-distribution-approximation-for-non-homogeneous-ligh.md) and [AABB-based Emission Direction Sampling](20669-aabb-based-emission-direction-sampling.md) by using a pre-computed radiant flux map sampled via mipmaps to approximate the flux of the projected area [S2, unofficial].

## How it works
**Inputs:**
*   Triangle mesh representing the area light source [S1, unofficial].
*   Radiant flux map: A 2D texture storing radiant flux values mapped to the triangle surface [S1, unofficial].
*   LPV grid structure.
*   Intersection area: The projection of the light triangle onto a specific LPV face [S1, unofficial].

**Outputs:**
*   Radiant flux value for the intersection area, used to populate LPV cells [S2, unofficial].

**Data Structures:**
*   **Radiant Flux Map:** A 2D texture where texels store radiant flux values. The mapping from triangle surface to texture is defined by vertex texture coordinates [S1, unofficial].
*   **AABB:** Axis-Aligned Bounding Box of the intersection area projection on the LPV face [S1, unofficial].

**Steps:**
1.  Compute the AABB of the intersection area projection on the LPV face where the triangle is projected [S1, unofficial][S2, unofficial].
2.  Use texture coordinates at the vertices of the triangle and interpolate them to obtain the texture coordinate at any point inside the triangle [S1, unofficial][S2, unofficial].
3.  Compute the texture coordinate at the AABB center based on its barycentric coordinates relative to the triangle vertices [S1, unofficial][S2, unofficial].
4.  Compute the required mipmap level based on the texture coordinates in the corners of the AABB, following OpenGL standard specifications (Segal and Akeley, 1999) [S1, unofficial][S2, unofficial].
5.  Apply mipmapping to the radiant flux map at the center coordinate and computed level to quickly compute the entire radiant flux information of the intersection area [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_textured_area_light(triangle, radiant_flux_map, lpv_face):
    """
    Samples the radiant flux for an intersection area of a triangle on an LPV face.
    
    Args:
        triangle: List of 3 vertices. Each vertex has pos (x,y,z) and uv (u,v).
        radiant_flux_map: Texture object with sample(u, v, level) method.
        lpv_face: LPV face geometry defining the projection plane and cell bounds.
        
    Returns:
        float: Approximated radiant flux for the intersection area.
    """
    # [G] Project triangle vertices onto the 2D LPV face plane (e.g., XY plane)
    verts_2d = [(v.pos.x, v.pos.y) for v in triangle]
    
    # Compute AABB of the intersection area projection on the LPV face [S1, unofficial][S2, unofficial]
    aabb_min = (min(v[0] for v in verts_2d), min(v[1] for v in verts_2d))
    aabb_max = (max(v[0] for v in verts_2d), max(v[1] for v in verts_2d))
    
    # Compute AABB center in LPV face space
    center = ((aabb_min[0] + aabb_max[0]) / 2.0, (aabb_min[1] + aabb_max[1]) / 2.0)
    
    # Compute barycentric coordinates of center relative to triangle vertices [S1, unofficial][S2, unofficial]
    bary = compute_barycentric_2d(center, verts_2d[0], verts_2d[1], verts_2d[2])
    
    # Interpolate texture coordinates at AABB center [S1, unofficial][S2, unofficial]
    u_c = bary[0] * triangle[0].uv.x + bary[1] * triangle[1].uv.x + bary[2] * triangle[2].uv.x
    v_c = bary[0] * triangle[0].uv.y + bary[1] * triangle[1].uv.y + bary[2] * triangle[2].uv.y
    
    # Compute texture coordinates for AABB corners in texture space
    corners = [aabb_min, (aabb_max[0], aabb_min[1]), aabb_max, (aabb_min[0], aabb_max[1])]
    corner_uvs = []
    for c in corners:
        cb = compute_barycentric_2d(c, verts_2d[0], verts_2d[1], verts_2d[2])
        corner_uvs.append((
            cb[0] * triangle[0].uv.x + cb[1] * triangle[1].uv.x + cb[2] * triangle[2].uv.x,
            cb[0] * triangle[0].uv.y + cb[1] * triangle[1].uv.y + cb[2] * triangle[2].uv.y
        ))
    
    # Compute mipmap level based on AABB corners per OpenGL standard [S1, unofficial][S2, unofficial]
    u_min = min(u for u, v in corner_uvs)
    u_max = max(u for u, v in corner_uvs)
    v_min = min(v for u, v in corner_uvs)
    v_max = max(v for u, v in corner_uvs)
    du = u_max - u_min
    dv = v_max - v_min
    max_grad = max(du, dv)
    
    # [G] Standard OpenGL mipmap level approximation for an axis-aligned region in texture space
    level = max(0.0, math.log2(max_grad))
    level = min(level, radiant_flux_map.max_level())
    
    # Sample radiant flux map with computed mipmap level [S1, unofficial][S2, unofficial]
    flux = radiant_flux_map.sample(u_c, v_c, level)
    return flux

def compute_barycentric_2d(p, v0, v1, v2):
    # [G] Standard 2D barycentric coordinate calculation
    denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
    if denom == 0:
        return (0.0, 0.0, 1.0)
    w0 = ((v1[1] - v2[1]) * (p[0] - v2[0]) + (v2[0] - v1[0]) * (p[1] - v2[1])) / denom
    w1 = ((v2[1] - v0[1]) * (p[0] - v2[0]) + (v0[0] - v2[0]) * (p[1] - v2[1])) / denom
    w2 = 1.0 - w0 - w1
    return (w0, w1, w2)
```

**Parameters:**
*   Mipmap level: Computed dynamically based on the size of the intersection area in texture space [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Z-axis Intersection:** Computing a single radiant flux sample for all LPV cells intersected along the z-axis can cause minor visual errors [S1, unofficial][S2, unofficial]. The intersection area must be processed for every intersected LPV cell separately if it covers multiple cells along the projection axis [S1, unofficial][S2, unofficial].
*   **Mipmap Approximation Error:** Due to the approximation made by the mipmapping technique, radiant flux information can be introduced from areas outside the intersection area [S1, unofficial][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Textured Area Lights Sampling was introduced in the context of Light Propagation Volumes (LPV) for real-time global illumination [S1, unofficial]. The method was proposed to address the lack of a strategy in the original LPV technique to sample the surface of area light sources efficiently [S1, unofficial]. It builds on the concept of voxelizing light triangles into the LPV grid and using texture mapping to store and retrieve flux information [S1, unofficial]. The approach references the OpenGL standard specifications for mipmap level calculation (Segal and Akeley, 1999) [S1, unofficial][S2, unofficial].

## Sources
[S1] , https://www.scitepress.org/publishedPapers/2022/108416/pdf/index.html, fetched 2026-10-29 (unofficial)
[S2] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2022/108416/, fetched 2026-10-29 (unofficial)
