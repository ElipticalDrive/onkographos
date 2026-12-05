# Flow Vector Visualization

Also called: Flow direction arrows, Vector Glyph Visualization, Velocity vector plot

## Overview
Flow Vector Visualization renders velocity vectors on a grid where the length and direction indicate flow speed and direction, while color encodes a scalar quantity [S1]. It solves the problem of visualizing vector fields by copying a generic object (glyph), positioning it at sample points, and scaling or coloring it based on vector data [S2]. It is distinguished from its sibling [Arrow Glyphs for Vector Field Visualization](2663-arrow-glyphs-for-vector-field-visualization.md) by its explicit focus on velocity/flow fields and its interactive parameter controls for density and scale [S1]. Unlike continuous tracing methods, it produces a discrete "porcupine" plot that can become visually cluttered at high densities [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A vector field containing a `positions` component to identify sample points and a `data` component containing vector quantities [S2]. A `connections` component may optionally exist for connection-dependent data [S2]. A scalar field must also be available to drive the color mapping [S1].
*   **Output:** A set of rendered glyphs (arrows or rockets) representing the vector field [S2].

**Data Structures:**
*   **Field:** Must include `positions` (sample point coordinates) and `data` (vector values) [S2].
*   **Glyph:** A generic object with a base, a tip, a color attribute, and a directional dot marker at the tip [S1].

**Parameters:**
*   `vector_density_skip`: Integer step for sampling grid cells. Default is 1 (all vectors). Setting to 2 skips every other vector to reduce density on fine meshes [S1].
*   `vector_scale`: Float multiplier for vector length. Adjusted interactively via keyboard command [S1].

**Steps:**
1.  **Position the Base:** For position-dependent data, fix the base of the vector glyph at the vertex position (sample point) [S2]. For connection-dependent data, fix the base at the center of the connection element [S2].
2.  **Scale the Length:** Scale the length of each vector glyph based on the vector magnitude relative to all other vectors in the field [S2].
3.  **Orient the Glyph:** Point the glyph in the direction of the vector given by the datum at that point [S2].
4.  **Color the Glyph:** Color the vector based on the value of the currently displayed scalar quantity [S1].
5.  **Draw the Tip:** Draw a small dot at the end of the line to indicate flow direction [S1].
6.  **Reduce Density (Optional):** Use a `Reduce` module to downsample the data field or a `Sample` module to extract a subset of points (e.g., from an isosurface) to feed to the Glyph module, thereby decreasing visual clutter [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def magnitude(v):
    """Compute Euclidean magnitude of a 3D vector."""
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def create_arrow_glyph(base, tip, color=None):
    """Construct a glyph object with base, tip, color, and tip dot."""
    return {"base": base, "tip": tip, "color": color, "has_tip_dot": True}

def render_flow_vectors(field, vector_scale, vector_density_skip):
    """
    Renders flow vectors for a given field.
    
    Args:
        field: Object with 'positions', 'data', and 'scalar_data' components.
        vector_scale: Float multiplier for vector length.
        vector_density_skip: Integer step for sampling grid cells.
    """
    positions = field.positions
    vectors = field.data
    scalars = field.scalar_data  # [G] Required for color mapping per S1
    
    # Precompute magnitudes for relative scaling
    magnitudes = [magnitude(v) for v in vectors]
    max_magnitude = max(magnitudes) if magnitudes else 1.0
    
    rendered_glyphs = []
    
    # Step through positions using the density skip parameter
    for i in range(0, len(positions), vector_density_skip):
        pos = positions[i]
        vector = vectors[i]
        scalar_val = scalars[i]
        mag = magnitudes[i]
        
        # Scale length relative to max magnitude in field
        scaled_length = (mag / max_magnitude) * vector_scale
        
        # Determine base position based on data dependency type
        if field.has_connections:
            # [G] Standard geometric center calculation for connection vertices
            conn_indices = field.connection_indices[i]
            conn_verts = [field.vertices[idx] for idx in conn_indices]
            base_pos = [sum(v[j] for v in conn_verts) / len(conn_verts) for j in range(3)]
        else:
            base_pos = pos
            
        # Determine tip position
        if mag > 0:
            dir_vec = [vector[j] / mag for j in range(3)]
            tip_pos = [base_pos[j] + dir_vec[j] * scaled_length for j in range(3)]
        else:
            tip_pos = base_pos
            
        # Create glyph and attach directional dot at tip
        glyph = create_arrow_glyph(base_pos, tip_pos, scalar_val)
        rendered_glyphs.append(glyph)
        
    return rendered_glyphs
```

**Edge Cases and Pitfalls:**
*   **Intersection and Occlusion:** High density of vectors or large value disparities can cause vectors to intersect or occlude each other, making interpretation difficult [S2].
*   **Visual Clutter:** Fine meshes can result in very dense vector plots that obscure underlying flow structures [S1].
*   **Zero Magnitude:** Vectors with zero magnitude should render as points or degenerate lines to avoid division-by-zero or undefined directions [G].

## Operating characteristics
*   **Time Complexity:** Linear $O(N)$ with respect to the number of sampled points, where $N$ is determined by the grid resolution and `vector_density_skip` [S2].
*   **Memory Complexity:** Linear $O(N)$ to store glyph geometry and color attributes [S2].
*   **Strengths:** Provides immediate visual feedback on flow direction and relative magnitude at specific points without requiring integration or tracing [S2].
*   **Limitations:** Can become hard to interpret if there are many vector data points or if vectors intersect/occlude each other [S2].
*   **When to use:** When discrete vector information at specific points is needed, and the field is not excessively dense [S2].
*   **When not to use:** When the field is very dense or when continuous flow paths are more important than discrete vectors (consider streamlines instead) [S2].

## Background
Flow Vector Visualization is a technique used in scientific visualization, particularly in tools like Data Explorer and Smokeview [S2, S1]. It is part of the broader category of glyph-based vector field visualization [S2]. The method was formalized in early visualization frameworks that introduced `Glyph` and `AutoGlyph` modules for automatic vector field rendering [S2]. Smokeview later adapted it for fire dynamics simulation data, adding interactive keyboard controls for density skipping and scale adjustment [S1].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S2] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
