# Flat-Shaded Isosurfaces via 2D Texture Mapping

Also called: Single-pass flat isosurface

## Overview
This method reduces the projected tetrahedra (PT) marching cells algorithm to a single-pass rendering operation by leveraging 2D texture mapping [S1]. It solves the problem of efficiently extracting isosurfaces from scalar data defined on a tetrahedral mesh by projecting decomposed tetrahedra onto triangles where two faces are degenerate and the other two project onto the same non-degenerate triangle [S1]. Unlike [Texture-Encoded Isosurfacing](7682-texture-encoded-isosurfacing.md), which renders fewer faces per tetrahedron by using decomposition to create smaller tetrahedra, this method renders a single triangle per projected tetrahedron using a checkerboard-like texture map to determine opacity based on scalar values at the front and back faces [S1].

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
3. **Texture Coordinate Assignment:** For each vertex of the projected triangle, set $u$ to the scalar value of the front face vertex and $v$ to the scalar value of the back face vertex [S1]. Disable perspective correction for texture coordinates to ensure linear interpolation [S1].
4. **Rendering:** Render the triangle using the texture map [S1]. The alpha component is calculated as:
   $$ \alpha = \begin{cases} 1 & \text{if } u < I \text{ or } v < I \\ 0 & \text{otherwise} \end{cases} $$
   Use flat shading, meaning the RGB components of the triangle color are constant [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_flat_isosurface(front_scalars, back_scalars, isovalue):
    """
    Renders a single projected tetrahedron as a flat-shaded isosurface.
    
    Args:
        front_scalars: List of 3 scalar values for the front face vertices of the projected triangle.
        back_scalars: List of 3 scalar values for the back face vertices of the projected triangle.
        isovalue: The threshold scalar value for the isosurface.
        
    Returns:
        List of tuples (u, v, alpha) for the three vertices of the rendered triangle.
    """
    # Step 1: Preprocessing
    # Scalar values must be scaled to the texture coordinate range [0, 1] beforehand [S1].
    
    # Step 2: Decomposition and Projection
    # The tetrahedron is decomposed and projected into a single non-degenerate triangle [S1].
    
    # Step 3: Texture Coordinate Assignment
    # Perspective correction is disabled for texture coordinates [S1].
    vertices = []
    for u, v in zip(front_scalars, back_scalars):
        # Step 4: Rendering
        # Alpha is 1 if either texture coordinate is less than the isovalue, else 0 [S1].
        alpha = 1.0 if (u < isovalue or v < isovalue) else 0.0
        vertices.append((u, v, alpha))
        
    return vertices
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
