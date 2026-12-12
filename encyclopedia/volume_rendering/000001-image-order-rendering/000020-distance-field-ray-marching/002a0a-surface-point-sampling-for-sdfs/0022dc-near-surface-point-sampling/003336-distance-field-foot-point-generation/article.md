# Distance Field Foot Point Generation

Also called: Foot point extraction, Point Engine for Distance Fields (hgridf), Point generation from DFV, hgridf point generation

## Overview
Distance Field Foot Point Generation is a method for extracting surface points (foot points) from a signed distance field volume (DFV) by projecting grid voxels onto the isosurface along the gradient direction [S1, unofficial]. It solves the problem of efficiently generating point clouds for isosurface rendering by visiting non-empty grid cells and computing foot points using gradients [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical grid of distance field volumes (hgridf) containing signed distance values, where each cell contains a set of voxels [S1, unofficial].
*   **Output:** A set of 3D points (foot points) and their corresponding gradient vectors, stored in a vertex array for rendering [S1, unofficial].

**Data Structures:**
*   **hgridf Cell:** Contains a flag indicating if it is "dirty" (needs regeneration) or "clean" (cached), and a reference to a display list or vertex array [S1, unofficial].
*   **Voxel:** Contains a position $p$ and a scalar distance value $d$ [S1, unofficial].
*   **Vertex Array:** Stores pairs of $(p_f, \mathbf{g})$, where $p_f$ is the foot point position and $\mathbf{g}$ is the normalized gradient [S1, unofficial].

**Parameters:**
*   **Interval Threshold:** $\sqrt{3}$. Voxels with distance $d \in [0, \sqrt{3})$ are processed [S1, unofficial]. This interval ensures all voxels on the positive side of the isosurface are used if they belong to cells intersected by the isosurface [S1, unofficial].

**Steps:**
1.  Iterate through each cell in the hgridf [S1, unofficial].
2.  If the cell is empty, skip it [S1, unofficial].
3.  If the cell is dirty:
    a.  Traverse all voxels within the cell [S1, unofficial].
    b.  For each voxel, check if its distance value $d$ satisfies $0 \le d < \sqrt{3}$ [S1, unofficial].
    c.  For qualifying voxels, compute the gradient $\mathbf{g}_{\text{raw}}$ using central differences [S1, unofficial].
    d.  Normalize the gradient: $\mathbf{g} = \frac{\mathbf{g}_{\text{raw}}}{\|\mathbf{g}_{\text{raw}}\|}$ [S1, unofficial].
    e.  Calculate the foot point position $p_f$ using the formula:
        $$ p_f = p - d \mathbf{g} $$
        where $p$ is the voxel position, $d$ is the distance field voxel value, and $\mathbf{g}$ is the normalized gradient [S1, unofficial].
    f.  Store the pair $(p_f, \mathbf{g})$ in a temporary vertex array [S1, unofficial].
    g.  Generate a display list from the vertex array [S1, unofficial].
    h.  Mark the cell as clean [S1, unofficial].
4.  If the cell is clean, render the associated display list [S1, unofficial].
5.  Move to the next cell [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_foot_points(hgridf):
    """
    Generates foot points for a hierarchical grid of distance field volumes.
    hgridf: object with .cells iterator; each cell has .is_empty, .is_dirty,
            .voxels (list of objects with .pos, .dist, .grid_coords),
            .display_list, and .is_dirty setter.
    """
    for cell in hgridf.cells:
        if cell.is_empty:
            continue
        
        if cell.is_dirty:
            vertex_array = []
            
            for voxel in cell.voxels:
                d = voxel.dist
                p = voxel.pos
                
                # Check if voxel is in the target interval [0, sqrt(3))
                if d < 0.0 or d >= 1.73205080757:
                    continue
                
                # Compute gradient using central differences
                g_raw = compute_central_gradient(voxel, cell)
                
                # Normalize gradient
                norm = length(g_raw)
                if norm == 0.0:
                    continue # Skip degenerate cases, e.g., medial axis
                
                g = (g_raw[0] / norm, g_raw[1] / norm, g_raw[2] / norm)
                
                # Calculate foot point
                pf = (p[0] - d * g[0], p[1] - d * g[1], p[2] - d * g[2])
                
                # Store point and gradient
                vertex_array.append((pf, g))
            
            # Generate display list from vertex array
            cell.display_list = create_display_list(vertex_array)
            cell.is_dirty = False
        
        # Render the cell
        render_display_list(cell.display_list)

def compute_central_gradient(voxel, cell):
    """
    Computes the gradient at a voxel using central differences.
    Assumes voxels are regularly spaced within the cell.
    Boundary handling omitted for brevity [G].
    """
    x, y, z = voxel.grid_coords
    # Access neighbors within the same cell or grid; clamp to cell bounds if necessary [G]
    dx = (voxel_at(cell, x + 1, y, z).dist - voxel_at(cell, x - 1, y, z).dist) / 2.0
    dy = (voxel_at(cell, x, y + 1, z).dist - voxel_at(cell, x, y - 1, z).dist) / 2.0
    dz = (voxel_at(cell, x, y, z + 1).dist - voxel_at(cell, x, y, z - 1).dist) / 2.0
    return (dx, dy, dz)

def voxel_at(cell, x, y, z):
    """Helper to retrieve a voxel by grid coordinates within a cell [G]."""
    for v in cell.voxels:
        if v.grid_coords == (x, y, z):
            return v
    # Fallback for boundary/missing voxels [G]
    return type('Voxel', (), {'dist': 0.0, 'grid_coords': (x, y, z)})()

def length(v):
    """Computes the Euclidean norm of a 3D vector."""
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def create_display_list(points):
    """Stores points for rendering."""
    return list(points)

def render_display_list(display_list):
    """Renders the stored points."""
    pass # Rendering step
```

**Edge Cases and Pitfalls:**
*   **Medial Surface:** The gradient $\mathbf{g}$ is undefined at points belonging to the medial surface (where there is an equal shortest distance to two or more surface points) [S1, unofficial]. The method assumes $\mathbf{g}$ is well-defined [S1, unofficial].
*   **Holes:** Using intervals smaller than $[0, \sqrt{3})$ could cause holes to appear in the rendered surface [S1, unofficial].

## Subtopics

### [Medial Axis Detection via Foot Point Method](10987-medial-axis-detection-via-foot-point-method.md)
Detects the medial axis by analyzing changes in foot points along characteristic lines. It differs by generating continuous skeletons rather than just surface points, but is sensitive to boundary perturbations.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Extremely simple and fast for distance fields, suitable for interactive applications where latency is critical [S1, unofficial].
*   **Strengths:** Simplicity, speed, and direct use of distance field properties [S1, unofficial].
*   **Limitations:** Only applicable to distance fields (or requires iterative refinement for general scalar fields, which is expensive) [S1, unofficial]. Fails at medial axes [S1, unofficial].

## Background
The method originates from the work on hardware-accelerated point rendering of isosurfaces, specifically within the context of the hgridf renderer [S1, unofficial]. It leverages the mathematical property that the gradient of a distance field points directly to the closest surface point [S1, unofficial].

## Sources
[S1] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
