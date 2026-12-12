# Mesh Rendering (Solid vs Wireframe)
Also called: Face rendering, Triangle mesh draw

## Overview
Renders a triangular mesh as either solid filled faces or as wireframe edges [S1, unofficial]. It visualizes surface geometry by choosing between occlusion-heavy solid representation and structure-revealing line representation [G].

## How it works
**Inputs:**
- `vertices`: Array of 3D points $(x, y, z)$.
- `faces`: Array of triplets of vertex indices $(i, j, k)$.
- `tMatrix`: 4x4 transformation matrix.
- `isWireframe`: Boolean flag.
- `maxScale`: Maximum scale factor from transformation, used for potential culling or LOD [S1, unofficial].

**Outputs:**
- Rasterized image or list of drawn primitives [G].

**Data Structures:**
- `CuboidGeometry` (from [S1, unofficial]):
  - `v1`: Vector3 (min corner).
  - `v2`: Vector3 (max corner).
  - `isWireframe`: Boolean.

**Steps:**
1. **Transform Vertices:** For each vertex $v$, apply the transformation $v' = (v - \text{meshCenter}) \times \text{scaleFactor} + \text{boundsCenter}$ [S1, unofficial]. In matrix notation, this is $v' = T \cdot v$ [G].
2. **Render Based on Mode:** If `isWireframe` is true, iterate over all unique vertex pairs $(i, j)$ for each face, where $i \in \{0, 1\}$ and $j \in \{i, 2\}$ [S1, unofficial]. Draw a capsule between the transformed vertices $v'_i$ and $v'_j$ [S1, unofficial]. If `isWireframe` is false, draw a filled triangle using the three transformed vertices $v'_0, v'_1, v'_2$ [S1, unofficial].

**Parameters:**
- `maxScale`: Maximum scale factor from transformation. Used for potential culling or LOD [S1, unofficial]. Not given in the sources for specific typical values.

**Edge Cases and Pitfalls:**
- **Precision:** Transformation matrices must be applied correctly to homogeneous coordinates if translations are involved [G].
- **Boundaries:** In [S1, unofficial], the code snippet shows a specific bounding box logic (`boundsCenter`, `scaleFactor`) for `CuboidGeometry` objects, which may differ from general triangle mesh rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_mesh(vertices, faces, t_matrix, is_wireframe, max_scale, mesh_center, scale_factor, bounds_center):
    """
    Render a triangular mesh as solid or wireframe.
    vertices: List of [x, y, z] coordinates.
    faces: List of [i, j, k] index triplets.
    t_matrix: 4x4 transformation matrix.
    is_wireframe: Boolean.
    max_scale: Maximum scale factor (unused in basic logic, reserved for culling).
    mesh_center, scale_factor, bounds_center: Transformation parameters from [S1, unofficial].
    """
    transformed_vertices = []
    
    # Step 1: Transform vertices
    for v in vertices:
        # Apply scaling and translation as shown in [S1, unofficial]
        v_t = [(v[0] - mesh_center[0]) * scale_factor + bounds_center[0],
               (v[1] - mesh_center[1]) * scale_factor + bounds_center[1],
               (v[2] - mesh_center[2]) * scale_factor + bounds_center[2]]
        transformed_vertices.append(v_t)

    # Step 2: Draw primitives
    for face in faces:
        v0 = transformed_vertices[face[0]]
        v1 = transformed_vertices[face[1]]
        v2 = transformed_vertices[face[2]]

        if is_wireframe:
            # Draw edges as capsules
            rasterizer.draw_capsule(v0, v1) # Calls standard graphics API line/line-loop routine [G]
            rasterizer.draw_capsule(v1, v2)
            rasterizer.draw_capsule(v2, v0)
        else:
            # Draw solid triangle
            rasterizer.draw_triangle(v0, v1, v2) # Calls standard graphics API triangle fill routine [G]
```

## Subtopics

### [Wireframe Representation](22784-wireframe-representation.md)
Wireframe representation renders a dataset by extracting its surface mesh and displaying only the cell boundaries as lines, omitting solid face fill. It is distinguished from [Surface With Edges](12916-surface-with-edges.md) by rendering cell boundaries only, without the solid surface geometry.

#### Wireframe Cube Rendering
Creates a mesh cube with a wireframe modifier and a solid color material [S2, unofficial]. Steps include adding a primitive cube, setting scale and rotation, applying transforms, adding a wireframe modifier with a specified thickness, creating a solid color material, and assigning it to the mesh [S2, unofficial].

#### Wireframe Contour Display
A visualization mode that displays only a subset of lines in a triangular mesh, specifically those representing the intersection of the XY, YZ, and XZ grid planes with the contour surface [S3].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(F)$ where $F$ is the number of faces [G].
- Memory: $O(V + F)$ to store vertices and faces [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- `maxScale` may be used for Level of Detail (LOD) or culling to reduce $F$ for distant objects [S1, unofficial].

**Strengths and Limitations:**
- Not given in the sources.

**When to use it and when not:**
- Not given in the sources.

## Background
**Origin:**
- Not given in the sources.

**History:**
- The method is a fundamental technique in computer graphics for rendering triangular meshes [G].

**Usage:**
- Used in scientific visualization (ChimeraX [S3]), 3D modeling (Blender [S2, unofficial]), and custom volumetric display applications [S1, unofficial].

## Sources
[S1] quertzuiop/Volumetric-display, https://github.com/quertzuiop/Volumetric-display, fetched 2026-10-26 (unofficial)
[S2] risteon/blender_kitti, https://github.com/risteon/blender_kitti, fetched 2026-10-27 (unofficial)
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
