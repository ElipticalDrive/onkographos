# Cube Strip Geometry Generation


## Overview
Generates a triangle strip representing a 3D box (cube) defined by minimum and maximum coordinates in the x, y, and z dimensions [S1, unofficial]. It builds on [Voxel Mesh Generation (Cube Construction)](11001-voxel-mesh-generation-cube-construction.md) [G].

## How it works
**Inputs:**
- `xmin`, `xmax`: Minimum and maximum x coordinates [S1, unofficial].
- `ymin`, `ymax`: Minimum and maximum y coordinates [S1, unofficial].
- `zmin`, `zmax`: Minimum and maximum z coordinates [S1, unofficial].

**Outputs:**
- An array of 14 vertices (42 floats) forming a single triangle strip [S1, unofficial].

**Data Structure:**
The output is a flat array of floats, where each vertex consists of 3 consecutive floats representing $(x, y, z)$ [S1, unofficial]. The total size is $14 \times 3 = 42$ floats [S1, unofficial].

**Steps:**
1. Define the eight corners of the bounding box using the input min/max values [G].
2. Generate the 14 vertices in the specific order required to form a continuous triangle strip that covers all 6 faces of the cube [S1, unofficial].

**Vertex Order:**
The vertices are generated in the following sequence [S1, unofficial]:
1. $(x_{max}, y_{max}, z_{min})$
2. $(x_{min}, y_{max}, z_{min})$
3. $(x_{max}, y_{max}, z_{max})$
4. $(x_{min}, y_{max}, z_{max})$
5. $(x_{min}, y_{min}, z_{max})$
6. $(x_{min}, y_{max}, z_{min})$
7. $(x_{min}, y_{min}, z_{min})$
8. $(x_{max}, y_{max}, z_{min})$
9. $(x_{max}, y_{min}, z_{min})$
10. $(x_{max}, y_{max}, z_{max})$
11. $(x_{max}, y_{min}, z_{max})$
12. $(x_{min}, y_{min}, z_{max})$
13. $(x_{max}, y_{min}, z_{min})$
14. $(x_{min}, y_{min}, z_{min})$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_cube_strip(xmin, xmax, ymin, ymax, zmin, zmax):
    """
    Generates a triangle strip for a cube defined by min/max coordinates.
    Returns a list of 14 tuples, each containing (x, y, z).
    """
    vertices = [
        (xmax, ymax, zmin),
        (xmin, ymax, zmin),
        (xmax, ymax, zmax),
        (xmin, ymax, zmax),
        (xmin, ymin, zmax),
        (xmin, ymax, zmin),
        (xmin, ymin, zmin),
        (xmax, ymax, zmin),
        (xmax, ymin, zmin),
        (xmax, ymax, zmax),
        (xmax, ymin, zmax),
        (xmin, ymin, zmax),
        (xmax, ymin, zmin),
        (xmin, ymin, zmin)
    ]
    return vertices
```

**Edge Cases and Pitfalls:**
- **Degenerate Triangles:** The strip contains implicit degenerate triangles (zero-area) between non-adjacent faces to maintain continuity [G]. These are generally ignored by modern graphics pipelines but must be accounted for in culling or collision logic if not handled by the hardware [G].
- **Winding Order:** The winding order is consistent for front-face culling, but the specific order of vertices is critical [G]. Deviating from the specified sequence will result in incorrect face normals or gaps [G].
- **Precision:** Floating-point precision issues may arise if `xmin` equals `xmax` or similar, resulting in zero-volume cubes [G]. Such cases should be handled by the caller or by clamping coordinates [G].

## Subtopics

### Basin Core Geometry Construction
A variant that constructs a specific "core" geometry for voxel demolition simulations, consisting of bedrock slabs and basin retaining walls [S2, unofficial].
- Calculate the center Y coordinate of the core bedrock cuboid: `coreCy = bedrock - halfT`, ensuring its top face lands exactly on the bedrock level [S2, unofficial].
- If no excavation rect is specified, create a single flat map-sized core cuboid slab centered at $(0,0)$ with half-widths `halfX`, `halfZ`, center Y `coreCy`, and half-height `halfT` [S2, unofficial].
- If a rect is specified, create a 'picture frame' core using four slabs: West strip spanning full Z depth; East strip spanning full Z depth; North strip filling only the rect's X span; South strip filling only the rect's X span [S2, unofficial].
- Create the excavated basin floor: a cuboid centered at the rect's center $(cx, cz)$ with half-widths $hx$, $hz$, center Y $floorY - ft / 2$, and half-height $ft / 2$ [S2, unofficial].
- Create four retaining walls for the basin: North, South, West, and East. Each wall is a cuboid with half-height `wallHy`, center Y `wallCy`, and thickness `wt` (half-width `wh`) [S2, unofficial]. North/South walls span the rect's X span plus wall thickness; West/East walls span the rect's Z span plus wall thickness [S2, unofficial].
- Friction: 0.9. Restitution: 0.0. These are set on all core colliders [S2, unofficial].

## Operating characteristics
Time, memory, and performance characteristics are not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S2] JerzySukiennik/voxel-demolition, https://github.com/JerzySukiennik/voxel-demolition, fetched 2026-10-28 (unofficial)
