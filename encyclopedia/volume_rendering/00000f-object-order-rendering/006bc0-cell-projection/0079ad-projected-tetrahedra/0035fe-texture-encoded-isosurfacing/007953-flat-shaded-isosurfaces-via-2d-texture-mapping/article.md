# Flat-Shaded Isosurfaces via 2D Texture Mapping

Also called: Single-pass flat isosurface

## Overview
This method reduces the projected tetrahedra marching cells algorithm to a single-pass rendering operation by leveraging 2D texture mapping [S1]. It extracts isosurfaces from scalar data on a tetrahedral mesh by projecting decomposed tetrahedra onto triangles where two faces are degenerate and the other two project onto the same non-degenerate triangle [S1]. Unlike [Texture-Encoded Isosurfacing](7682-texture-encoded-isosurfacing.md), which renders fewer faces per tetrahedron by using decomposition to create smaller tetrahedra, this method renders a single triangle per projected tetrahedron using a checkerboard-like texture map to determine opacity based on scalar values at the front and back faces [S1].

## How it works
**Inputs:**
- Scalar values at the four vertices of a tetrahedron [S1].
- An isovalue $I$ [S1].
- A 2D texture map (see Layout) [S1].
- Camera projection matrix (implicit in PT projection) [G].

**Outputs:**
- A rendered image containing the flat-shaded isosurface [S1].

**Data Structures:**
- **Texture Map:** A 2D map where the alpha component $\alpha$ is $1$ if $(\text{tex\_coord}_1 < I \text{ OR } \text{tex\_coord}_2 < I)$, else $0$ [S1]. $\text{tex\_coord}_1$ corresponds to the front face scalar, $\text{tex\_coord}_2$ to the back face scalar [S1].
- **Texture Coordinates:** For each vertex of the projected triangle, two texture coordinates are assigned: $u$ corresponds to the scalar value on the front face, and $v$ corresponds to the scalar value on the back face [S1].

**Steps:**
1. **Preprocessing:** Scale scalar data linearly if not in the texture coordinate range (typically $[0, 1]$) [S1].
2. **Decomposition and Projection:** Decompose the tetrahedron into smaller tetrahedra as per the PT algorithm and project them onto the screen [S1]. The projection results in a single non-degenerate triangle where the front and back faces overlap [S1].
3. **Texture Coordinate Assignment:** For each vertex of the projected triangle, set $u$ to the scalar value of the front face vertex and $v$ to the scalar value of the back face vertex [S1].
4. **Interpolation Setup:** Disable perspective correction for texture coordinates to ensure linear interpolation across the triangle [S1].
5. **Rendering:** Render the triangle using the texture map [S1]. The alpha component is calculated per fragment as:
   $$ \alpha = \begin{cases} 1 & \text{if } u < I \text{ or } v < I \\ 0 & \text{otherwise} \end{cases} $$
6. **Shading:** Use flat shading, meaning the RGB components of the triangle color are constant across the triangle [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_flat_isosurface(front_scalars, back_scalars, isovalue):
    """
    Renders a single projected tetrahedron as a flat-shaded isosurface.
    
    Args:
        front_scalars: List of 3 scalar values for the front face vertices.
        back_scalars: List of 3 scalar values for the back face vertices.
        isovalue: The threshold scalar value for the isosurface.
        
    Returns:
        List of tuples (x, y, alpha) for the rendered pixels.
    """
    # Pair front and back scalars to form triangle vertices (u, v)
    vertices = list(zip(front_scalars, back_scalars))
    
    # Standard triangle rasterization [G]
    rendered_pixels = []
    min_x, max_x = min(v[0] for v in vertices), max(v[0] for v in vertices)
    min_y, max_y = min(v[1] for v in vertices), max(v[1] for v in vertices)
    
    for x in range(int(min_x), int(max_x) + 1):
        for y in range(int(min_y), int(max_y) + 1):
            # Barycentric weights for point (x, y) [G]
            v0, v1, v2 = vertices
            denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
            w0 = ((v1[1] - v2[1]) * (x - v2[0]) + (v2[0] - v1[0]) * (y - v2[1])) / denom
            w1 = ((v2[1] - v0[1]) * (x - v2[0]) + (v0[0] - v2[0]) * (y - v2[1])) / denom
            w2 = 1.0 - w0 - w1
            
            if w0 >= 0 and w1 >= 0 and w2 >= 0:
                # Linear interpolation of u and v [G]
                u_interp = w0 * vertices[0][0] + w1 * vertices[1][0] + w2 * vertices[2][0]
                v_interp = w0 * vertices[0][1] + w1 * vertices[1][1] + w2 * vertices[2][1]
                # Alpha test: 1 if either coordinate is less than isovalue
                alpha = 1.0 if (u_interp < isovalue or v_interp < isovalue) else 0.0
                rendered_pixels.append((x, y, alpha))
                
    return rendered_pixels
```

**Edge Cases and Pitfalls:**
- **Rendering Artifacts:** Edges of isosurface patches within triangles may cause artifacts due to misalignment with projected tetrahedron edges [S1].
- **Solution:** "Thicken" the isosurface by slightly modifying the texture map to eliminate gaps for opaque isosurfaces [S1]. This visually enhances tetrahedral mesh edges for partially transparent isosurfaces by rendering pixels twice [S1]. Removing these artifacts for partially transparent isosurfaces remains an open problem [S1].
- **Perspective Correction:** Must be disabled for texture coordinates to ensure linear interpolation [S1].

## Operating characteristics
- **Time Complexity:** Single-pass rendering [S1].
- **Memory Complexity:** Requires a 2D texture map [S1].
- **Strengths:** Simple implementation leveraging hardware texture mapping, efficient for opaque isosurfaces [S1].
- **Limitations:** Flat shading only (does not allow smooth shading), artifacts for partially transparent isosurfaces, requires preprocessing for scalar value scaling [S1].
- **When to Use:** Real-time visualization of isosurfaces from tetrahedral meshes, opaque isosurfaces [S1].
- **When Not to Use:** When smooth shading is required, or when partially transparent isosurfaces are needed without artifacts [S1].

## Background
This method is derived from the projected tetrahedra (PT) algorithm for volume rendering and isosurface extraction [S1]. It was introduced to reduce the complexity of the PT algorithm by leveraging 2D texture mapping for single-pass rendering [S1].

## Sources
[S1] Hardware-Accelerated Volume And Isosurface Rendering Based On Cell ..., https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
