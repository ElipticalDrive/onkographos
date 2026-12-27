# Occupancy Ground Truth Computation
Also called: Computing ground truth occupancy
## Overview
This method computes the binary occupancy value (inside or outside) for arbitrary 3D coordinates by ray casting against a watertight mesh [S1]. It serves as the ground truth generator for training neural implicit representations, specifically for 3D neural field generation [S1].

## How it works
**Inputs:**
- A watertight mesh representing the 3D shape [S1].
- A set of 3D query points $\mathbf{p} = (x, y, z)$ [S1].

**Outputs:**
- Binary occupancy values $o \in \{0, 1\}$ for each query point [S1].

**Data Structures:**
- The watertight mesh is represented as a collection of triangles (faces) and vertices, extracted via the marching cubes algorithm [S1].

**Steps:**
1. **Mesh Extraction:** Generate a watertight mesh from the target shape using the marching cubes algorithm [S1].
2. **Query Point Sampling:** Generate the set of query points $\mathbf{P}$ using two strategies: draw 50% of the points uniformly at random from the bounding volume of the mesh [S1]. Draw the remaining 50% of the points via importance sampling near the surface of the watertight mesh [S1].
3. **Ray Casting:** For each query point $\mathbf{p}_i$: cast a ray starting at $\mathbf{p}_i$ along the z-axis direction $\mathbf{d} = (0, 0, 1)$ [S1]. Compute the intersection count $N$ between this ray and the triangles of the watertight mesh [S1].
4. **Occupancy Determination:** If $N$ is odd, the point is inside the shape; set occupancy $o_i = 1$ [S1]. If $N$ is even, the point is outside the shape; set occupancy $o_i = 0$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_occupancy(mesh, query_points):
    """
    Compute occupancy for query points by ray casting along the z-axis.
    
    Args:
        mesh: A watertight mesh object containing triangles as vertex triplets.
        query_points: A list of 3D coordinates (x, y, z).
        
    Returns:
        A list of binary occupancy values (0 or 1).
    """
    occupancies = []
    triangles = mesh.get_triangles()  # List of (v0, v1, v2) tuples
    
    for point in query_points:
        # Cast ray along positive z-axis
        ray_origin = point
        ray_direction = (0.0, 0.0, 1.0)
        
        # Count intersections with mesh triangles
        intersection_count = 0
        for v0, v1, v2 in triangles:
            if ray_triangle_intersect(ray_origin, ray_direction, v0, v1, v2):
                intersection_count += 1
        
        # Determine occupancy based on parity of intersections
        if intersection_count % 2 == 1:
            occupancies.append(1)  # Inside
        else:
            occupancies.append(0)  # Outside
            
    return occupancies

def ray_triangle_intersect(origin, direction, v0, v1, v2):
    """
    Standard ray-triangle intersection test using the Möller–Trumbore algorithm [G].
    Returns True if the ray intersects the triangle, False otherwise.
    """
    epsilon = 1e-8
    edge1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
    edge2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
    h = (direction[1] * edge2[2] - direction[2] * edge2[1],
         direction[2] * edge2[0] - direction[0] * edge2[2],
         direction[0] * edge2[1] - direction[1] * edge2[0])
    a = edge1[0] * h[0] + edge1[1] * h[1] + edge1[2] * h[2]
    if -epsilon < a < epsilon:
        return False
    f = 1.0 / a
    s = (v0[0] - origin[0], v0[1] - origin[1], v0[2] - origin[2])
    u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2])
    if u < 0.0 or u > 1.0:
        return False
    q = (s[1] * edge1[2] - s[2] * edge1[1],
         s[2] * edge1[0] - s[0] * edge1[2],
         s[0] * edge1[1] - s[1] * edge1[0])
    v = f * (direction[0] * q[0] + direction[1] * q[1] + direction[2] * q[2])
    if v < 0.0 or u + v > 1.0:
        return False
    t = f * (edge2[0] * q[0] + edge2[1] * q[1] + edge2[2] * q[2])
    return t > epsilon
```

**Parameters:**
- Ray direction: Fixed to the z-axis $(0, 0, 1)$ [S1].
- Sampling ratio: 50% uniform, 50% importance sampled near surface [S1].

**Edge Cases and Pitfalls:**
- The mesh must be watertight; non-watertight meshes may yield incorrect parity counts [S1].
- Precision issues in ray-triangle intersection tests near vertices or edges may affect the intersection count [G].
- The method assumes the mesh is correctly oriented for consistent inside/outside determination [G].

## Subtopics

### [Composite Reference Volume Generation](20942-composite-reference-volume-generation.md)
Creates two binary composite volumes (ALL and ANY) from a set of reference expert volumes to define the maximal and minimal boundaries of expert performance. Unlike this method, which computes occupancy for arbitrary coordinates via ray casting, it aggregates a fixed set of discrete reference volumes using set-theoretic operations to establish mandatory and allowed removal zones.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** Not given in the sources [S1].
- **Strengths:** Provides exact geometric ground truth for arbitrary coordinates [S1].
- **Limitations:** Not given in the sources [S1].
- **When to use:** When generating training data for neural implicit representations where exact geometric occupancy is required [S1].
- **When not to use:** Not given in the sources [S1].

## Background
This method was implemented in the context of "3D Neural Field Generation Using Triplane Diffusion" [S1]. It follows the implementation details described in Mescheder et al. [S1]. The watertight mesh is extracted using the marching cubes algorithm [S1]. The approach is used to generate ground truth occupancy labels for training triplane-based neural fields [S1].

## Sources
[S1] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
