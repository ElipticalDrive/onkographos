# Signed Cuboid Distance Function

Also called: Cuboid SDF Primitive, Cuboid Struct, SDF Cuboid Primitive

## Overview
The Signed Cuboid Distance Function evaluates the signed distance from a query point to an axis-aligned cuboid after transformation, handling both outside and inside distances [S1, unofficial]. It extends the [Unsigned Box Distance Function](3750-unsigned-box-distance-function.md) by returning negative values for interior points [S1, unofficial].

## How it works
**Inputs:**
- `point`: The query point in world space [S1, unofficial].
- `transform`: A $4 \times 4$ matrix mapping coordinates to the cuboid's local space [S1, unofficial].
- `dimensions`: The width, height, and depth of the cuboid in its local space [S1, unofficial].

**Outputs:**
- `distance`: A scalar signed distance value [S1, unofficial].

**Data Structures:**
The cuboid is stored as a struct with the following layout [S1, unofficial]:
- `transform`: A $4 \times 4$ matrix (64 bytes) [S1, unofficial].
- `dimensions`: A 3D vector (12 bytes) [S1, unofficial].
- `_padding`: 4 bytes of padding to maintain alignment [S1, unofficial].
Total size is 80 bytes, with a struct alignment of 16 bytes [S1, unofficial].

**Algorithm:**
1. Transform the point using the cuboid's $4 \times 4$ matrix: `transformed_point = transform * vec4(point, 1.0)` [S1, unofficial].
2. Calculate the distance to the cuboid faces: `q = abs(transformed_point.xyz) - dimensions` [S1, unofficial].
3. Calculate the outside distance: `d_out = length(max(q, vec3(0.0)))` [S1, unofficial].
4. Calculate the inside distance component: `d_in = min(max(q.x, max(q.y, q.z)), 0.0)` [S1, unofficial].
5. Return the sum of the outside distance and the inside distance component [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def signed_cuboid_distance(point, transform, dimensions):
    # Step 1: Transform point using the cuboid's 4x4 matrix
    x, y, z = point
    tx = transform[0][0]*x + transform[0][1]*y + transform[0][2]*z + transform[0][3]
    ty = transform[1][0]*x + transform[1][1]*y + transform[1][2]*z + transform[1][3]
    tz = transform[2][0]*x + transform[2][1]*y + transform[2][2]*z + transform[2][3]
    
    # Step 2: Calculate distance to the cuboid faces
    q_x = abs(tx) - dimensions[0]
    q_y = abs(ty) - dimensions[1]
    q_z = abs(tz) - dimensions[2]
    
    # Step 3: Calculate the outside distance
    out_x = max(q_x, 0.0)
    out_y = max(q_y, 0.0)
    out_z = max(q_z, 0.0)
    dist_out = (out_x**2 + out_y**2 + out_z**2)**0.5
    
    # Step 4: Calculate the inside distance component
    inside_component = min(max(q_x, max(q_y, q_z)), 0.0)
    
    # Step 5: Return the sum
    return dist_out + inside_component
```

**Edge Cases and Pitfalls:**
- Precision and boundary handling are not given in the sources [S1, unofficial].
- Degenerate cuboids (zero dimensions) are not given in the sources [S1, unofficial].

## Subtopics

### [Cuboid SDF via Plane Tests](25198-cuboid-sdf-via-plane-tests.md)
A rendering technique for convex polyhedra (specifically cuboids/quad-hexahedrons) using signed distance field logic implemented via plane tests. It determines if a fragment lies inside a shape by testing against the six defining planes of the cuboid. Choose this variant when plane-based clipping is preferred over analytical distance evaluation for convex hulls.

## Operating characteristics
- Time and memory complexity are not given in the sources [S1, unofficial].
- Measured performance, scaling, strengths, limitations, and usage recommendations are not given in the sources [S1, unofficial].

## Background
- Origin, history, development, and usage contexts are not given in the sources [S1, unofficial].

## Sources
[S1] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
