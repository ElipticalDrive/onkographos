# Texture-Encoded Isosurfacing

Also called: Modified HAVS for isosurfaces, Texture-Encoded Isosurface, Texture-Encoded Isosurface Extraction

## Overview
Texture-Encoded Isosurfacing is a GPU-accelerated technique for extracting isosurfaces from scalar data defined on tetrahedral meshes [S1, unofficial]. It builds on [Projected Tetrahedra](877-projected-tetrahedra.md) by applying the algorithm's decomposition step to generate smaller tetrahedra instead of triangles [S1, unofficial]. This decomposition causes the projected front and back faces of each smaller tetrahedron to coincide, enabling intersection computation via 2D texturing hardware [S1, unofficial]. It differs from [Flat-Shaded Isosurfaces via 2D Texture Mapping](24203-flat-shaded-isosurfaces-via-2d-texture-mapping.md) by rendering fewer faces per tetrahedron through decomposition into smaller tetrahedra, whereas the sibling method renders a single triangle per projected tetrahedron [S1, unofficial].

## How it works
**Inputs:**
*   A tetrahedral mesh with scalar values at vertices [S1, unofficial].
*   A 2D checkerboard texture containing intersection logic [S1, unofficial].

**Outputs:**
*   A rendered isosurface geometry [S1, unofficial].

**Data Structures:**
*   **Checkerboard 2D Texture:** A 2D texture map where the domain is partitioned to encode the relationship between front-face and back-face scalar values [S1, unofficial]. For flat-shaded isosurfaces, it encodes the intersection logic directly [S3, unofficial]. For smooth-shaded or multiple isosurfaces, it stores shading values and requires further partitioning of the texture domain [S1, unofficial]. The texture coordinates correspond to the normalized scalar values at the front and back faces of the smaller tetrahedra [S1, unofficial].

**Steps:**
1.  **Decomposition:** Apply the decomposition step of the Projected Tetrahedra (PT) algorithm to the input tetrahedra to create smaller tetrahedra [S1, unofficial].
2.  **Projection:** Project the front and back faces of each smaller tetrahedron onto the screen [S1, unofficial].
3.  **Case Handling:** The projection results in one of two simple cases: a degenerate triangle (if the front and back faces project to the same line or point) or the same triangle (if they project to the identical non-degenerate triangle) [S1, unofficial].
4.  **Texture Sampling:** Use the coincidence of this projection to compute the intersection [S2, unofficial]. Sample the 2D checkerboard texture using texture coordinates derived from the scalar values at the front and back faces of the smaller tetrahedron [S1, unofficial].
5.  **Isosurface Extraction:** The result of the texture sampling determines the presence and properties of the isosurface intersection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_encoded_isosurfacing(tetrahedra, scalar_range_min, scalar_range_max, texture_width, texture_height):
    """
    Extract isosurface from tetrahedra using texture encoding.
    """
    # Step 1: Decompose each input tetrahedron into smaller tetrahedra using the PT decomposition rule
    # The exact geometric decomposition is not detailed in the sources [G]
    smaller_tetrahedra = []
    for tet in tetrahedra:
        smaller_tetrahedra.append(tet)

    # Step 2 & 3: Project front and back faces of each smaller tetrahedron
    # The projection results in either a degenerate triangle or the same triangle
    # Degeneracy and identity checks are handled by the GPU rasterizer during projection [G]
    for tet in smaller_tetrahedra:
        front_face = tet.faces[0]
        back_face = tet.faces[1]

        # Step 4: Sample texture with scalar values from front and back faces
        front_scalar = front_face.scalar
        back_scalar = back_face.scalar

        # Normalize scalar values to texture coordinates [0, 1]
        # Scalar range for normalization is not specified in sources [G]
        u = (front_scalar - scalar_range_min) / (scalar_range_max - scalar_range_min)
        v = (back_scalar - scalar_range_min) / (scalar_range_max - scalar_range_min)

        # Clamp to valid texture coordinates
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))

        # Map to texture pixel coordinates
        tex_x = int(u * (texture_width - 1))
        tex_y = int(v * (texture_height - 1))

        # Sample the checkerboard texture
        # The texture lookup returns the intersection result based on the checkerboard pattern
        intersection_result = checkerboard_texture_sample(tex_x, tex_y)

        # Step 5: Extract isosurface based on sampling result
        if intersection_result:
            # Generate geometry for the intersection
            # The exact vertex generation is not detailed in the sources [G]
            pass

def checkerboard_texture_sample(x, y):
    """
    Simulates sampling the checkerboard 2D texture.
    Returns True if the texture indicates an isosurface intersection at (x, y).
    """
    # The exact checkerboard pattern logic is not detailed in the sources [G]
    return True
```

**Parameters:**
*   **Checkerboard Texture:** The specific 2D texture used [S1, unofficial]. For flat-shaded isosurfaces, it is a simple checkerboard pattern [S3, unofficial]. For smooth-shaded or multiple isosurfaces, it stores shading values and requires further partitioning [S1, unofficial].
*   **Isovalue:** The scalar value used for extraction [S3, unofficial]. Changing the isovalue incurs a recomputation of the entire isosurface [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Projections:** If the front or back face projects to a degenerate triangle, the projection coincidence still allows the intersection computation to proceed via texture sampling [S1, unofficial].
*   **Isovalue Changes:** Changing the isovalue incurs a recomputation of the entire isosurface [S3, unofficial].
*   **Smooth/Multiple Isosurfaces:** Handling smooth shading or multiple isosurfaces requires storing additional shading values in the texture and further partitioning the texture domain [S1, unofficial].

## Subtopics

### [Flat-Shaded Isosurfaces via 2D Texture Mapping](24203-flat-shaded-isosurfaces-via-2d-texture-mapping.md)
This method reduces the projected tetrahedra (PT) marching cells algorithm to a single-pass rendering operation by leveraging 2D texture mapping. It solves the problem of efficiently extracting isosurfaces from scalar data defined on a tetrahedral mesh by projecting decomposed tetrahedra onto triangles where two faces are degenerate and the other two project onto the same non-degenerate triangle. Unlike [Texture-Encoded Isosurfacing](7682-texture-encoded-isosurfacing.md), which renders fewer faces per tetrahedron by using decomposition to create smaller tetrahedra, this method renders a single triangle per projected tetrahedron using a checkerboard-like texture map to determine opacity based on scalar values at the front and back faces.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The original HAVS algorithm runs in two passes and on average renders 5 to 7 triangles per tetrahedron [S2, unofficial]. The revised Texture-Encoded Isosurfacing method renders fewer faces per tetrahedron [S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Renders fewer faces per tetrahedron compared to the original HAVS algorithm [S2, unofficial]. Leverages 2D texturing hardware for efficient intersection computation [S1, unofficial].
*   **Limitations:** Requires decomposition of tetrahedra [S1, unofficial]. Changing the isovalue incurs recomputation [S3, unofficial]. Handling smooth shading or multiple isosurfaces requires additional texture partitioning [S1, unofficial].
*   **When to use:** When efficient GPU-based isosurface extraction from tetrahedral meshes is required, and the overhead of decomposition is acceptable for the reduction in rendered faces [S2, unofficial].
*   **When not:** When smooth shading or multiple isosurfaces are needed, but further texture partitioning is undesirable due to increased complexity [S1, unofficial].

## Background
Texture-Encoded Isosurfacing is a revised version of the Hardware-Assisted Visibility Sorting (HAVS) algorithm, proposed in [58] (cited in [S1, unofficial]). It was developed to address the problem of efficiently extracting isosurfaces from unstructured grids on the GPU [S1, unofficial]. The method builds on the Projected Tetrahedra (PT) algorithm, which is a version of Marching Cubes for tetrahedral meshes [S3, unofficial]. The framework shares underlying principles with other GPU-based volume rendering techniques, such as those proposed by Wylie et al. [72] and revised by Pascucci [52] [S1, unofficial].

## Sources
[S1] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
