# Multiple Flat Shaded Opaque Isosurfaces


## Overview
This method renders multiple flat-shaded opaque isosurfaces from an unstructured tetrahedral mesh without requiring explicit visibility sorting of the cells [S1]. It uses a texture map to identify isosurface fragments and combines the OpenGL alpha test with the z-test to guarantee correct occlusion without sorting [S1]. Unlike [Upson-Keller Polygon Method](2041-upson-keller-polygon-method.md), which relies on polygonal approximations, this approach operates directly on the tetrahedral faces using hardware-accelerated fragment processing [S1].

## How it works
**Inputs:**
*   Tetrahedral mesh with scalar values $s$ at vertices [S1].
*   A set of isovalue thresholds $\{s_{\text{iso},1}, s_{\text{iso},2}, \dots\}$ [S1].
*   Material colors (ambient) for each isosurface [S1].
*   Light data: direction in object coordinates and diffuse color for each directional light [S1].

**Outputs:**
*   Rasterized image with correct occlusion and flat shading for all specified isosurfaces [S1].

**Data Structures:**
*   **Texture Map:** A 2D texture used to look up fragment properties based on scalar values [S1].
    *   The texture is "thickened" slightly around the isovalue boundaries to prevent gaps between isosurface patches in adjacent tetrahedra [S1].
    *   **Color Channel:** Stores the ambient material color of the specific isosurface if the fragment lies on it [S1].
    *   **Alpha Channel:** Set to 0 if no isosurface is present at the fragment's scalar value; set to a non-zero value if an isosurface is present [S1].

**Numbered Steps:**
1.  **Vertex Processing:** Pass vertex positions, scalar values at the front and back faces relative to the view, and light attributes to the fragment program [S1].
2.  **Fragment Generation:** Rasterize the tetrahedron faces [S1].
3.  **Isosurface Detection:** Check if the viewing ray crosses an isosurface within the tetrahedron. A hit occurs if the inequalities $s_f < s_{\text{iso}}$ and $s_b > s_{\text{iso}}$ (or vice versa) hold, where $s_f$ and $s_b$ are the scalar values at the front and back faces of the tetrahedron relative to the view direction [S1].
4.  **Texture Lookup:** Use the interpolated scalar value at the fragment's position to look up the texture map [S1]. If the fragment is on an isosurface, the texture returns the assigned ambient material color [S1]. If not, the texture returns an alpha value of 0 [S1].
5.  **Alpha Testing:** Discard fragments where the alpha channel from the texture lookup is 0, ensuring only isosurface fragments are rendered [S1].
6.  **Z-Testing:** Use the standard OpenGL z-test to resolve depth occlusion between overlapping isosurface fragments from different tetrahedra, guaranteeing correct visibility without sorting cells [S1].
7.  **Lighting Calculation:** Compute complete lighting in the vertex program, as the approach does not provide interpolated gradients [S1]. For each directional light, perform three vertex program operations [S1]. Light data (direction in object coordinates and diffuse light color) is passed via two entries in the vertex program's attribute vector [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed 1D texture map: list of (color, alpha) tuples indexed by scalar value bins
iso_texture = [...] 
TEXTURE_SIZE = 256  # Example bin count

def vertex_program(vertex_position, scalar_front, scalar_back, face_normal, light_data):
    lit_color = (0.0, 0.0, 0.0)
    for light in light_data:
        direction = light.direction
        diffuse = light.diffuse_color
        # [G] Standard Lambertian shading: 3 operations per light [S1]
        lit_color += diffuse * max(0.0, dot(face_normal, direction))
    return vertex_position, scalar_front, scalar_back, lit_color

def fragment_program(interpolated_s, lit_color):
    # [G] Standard 1D texture lookup using interpolated scalar value [S1]
    tex_index = int(interpolated_s * TEXTURE_SIZE)
    material_color, alpha = iso_texture[tex_index]
    
    # Alpha test: discard fragments where alpha is 0 [S1]
    if alpha == 0.0:
        return None  # Discard fragment
    
    # Z-test handles depth occlusion automatically [S1]
    return lit_color * material_color
```

**Parameters:**
*   **Light Data:** Per light, requires light direction in object coordinates and diffuse light color (two entries in vertex program's attribute vector) [S1].
*   **Texture Map Thickness:** Slightly modified to "thicken" isosurfaces to avoid gaps between patches in adjacent tetrahedra [S1].

**Edge Cases and Pitfalls:**
*   **No Interpolated Gradients:** The method does not provide interpolated gradients, limiting rendering to flat-shaded isosurfaces [S1].
*   **Gaps Between Patches:** Without thickening the texture map, gaps may appear between isosurface patches in adjacent tetrahedra [S1].
*   **Visibility Ordering:** Correct occlusion relies on the combination of alpha test and z-test [S1]. The visibility ordering is implicit: for $s_f < s_b$, smaller isovalues occlude greater ones; for $s_f > s_b$, greater isovalues occlude smaller ones [S1].

## Subtopics

### [Fast Point-Based Isosurface Rendering](15629-fast-point-based-isosurface-rendering.md)
Fast point-based isosurface rendering is a hardware-accelerated direct volume rendering method that displays isosurface cells as opaque, flat-shaded polygons parallel to the viewing plane. It solves the performance bottleneck of traditional polygonal surface construction (e.g., Marching Cubes) by bypassing triangulation and visibility ordering, instead rendering extracted cells directly as points. Unlike [Multiple Flat Shaded Opaque Isosurfaces](1498-multiple-flat-shaded-opaque-isosurfaces.md), which focuses on the general category of flat-shaded opaque isosurfaces, this specific method integrates tightly with incremental isosurface extraction data structures (like the THITree) to enable interactive, time-dependent visualization without intermediate data retrieval or interpolation.

#### Joint Rendering for Transparency
Joint rendering for transparency is a technique for rendering multiple contour surfaces together to ensure that transparency is handled correctly, especially for the rgl engine [S2]. Joint rendering is essential for the standard and grid engines since these draw the triangles making up a scene in back to front order [S2].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of tetrahedra and the number of directional lights [S1]. Each light requires three vertex program operations [S1].
*   **Memory Complexity:** Requires storage for the texture map, which is "thickened" to avoid gaps [S1].
*   **Strengths:** No visibility sorting required; handles multiple isosurfaces with different colors; supports arbitrary number of directional lights; hardware-accelerated [S1].
*   **Limitations:** Limited to flat shading; no interpolated gradients; gaps may occur without texture map thickening [S1].
*   **When to Use:** When rendering multiple opaque isosurfaces from unstructured tetrahedral meshes with a need for performance and no requirement for smooth shading [S1].
*   **When Not to Use:** When smooth shading or interpolated gradients are required, as the approach does not provide them [S1].

## Background
This method was demonstrated in the context of hardware-based view-independent cell projection [S1]. It builds on earlier work by Stein et al. and Röttger et al. based on texture maps [S1]. The approach allows for the simulation of the original PT algorithm or integration of published improvements [S1].

## Sources
[S1] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S2] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
