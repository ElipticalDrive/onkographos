# Dual Contouring Feature Point Iterative Projection

Also called: Feature Point Iterative Projection, Iterative Feature Point Projection

## Overview
An iterative method to find a feature point (vertex) in dual contouring by projecting a point onto planes defined by edge midpoints and normals, minimizing the distance to these planes [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A voxel cell containing intersecting edges. For each intersecting edge, the input includes the edge midpoint ($m_i$) and the surface normal ($n_i$) at that midpoint [S1, S2, unofficial].
- **Output:** A single 3D point ($c$) representing the vertex position inside the cell [S1, S2, unofficial].

**Data Structures:**
- **Plane:** Defined by a normal vector $n$ and a scalar distance $d$ from the origin, or equivalently by an origin point $p_0$ and normal $n$. The plane equation is $n \cdot x + d = 0$, where $d = -n \cdot p_0$ [S1, S2, unofficial].
- **Point:** A 3D vector $c$.

**Parameters:**
- **Iterations:** The number of projection steps. A typical value is 5 [S1, S2, unofficial].
- **Step Size Factor:** A multiplier for the averaged distance vector. A typical value is 0.7, though convergence can occur without it (factor 1.0) if stable [S2, unofficial].

**Steps:**
1. Initialize the current point $c$ to the center of the voxel cell [S1, S2, unofficial].
2. For each intersecting edge $i$, create a plane $P_i$ using the edge midpoint $m_i$ as the origin and the edge normal $n_i$ as the normal [S1, S2, unofficial].
3. Iterate $k$ from 0 to $N-1$ (where $N$ is the number of iterations):
   a. For each plane $P_i$, calculate the signed distance from $c$ to the plane: $dist_i = n_i \cdot (c - m_i)$ [S1, S2, unofficial].
   b. Calculate the displacement vector for each plane: $v_i = dist_i \cdot n_i$ [S1, S2, unofficial].
   c. Average the displacement vectors: $avg = \frac{1}{M} \sum_{i=1}^{M} v_i$, where $M$ is the number of intersecting edges [S1, S2, unofficial].
   d. Update the point: $c = c - avg \cdot \alpha$, where $\alpha$ is the step size factor (e.g., 0.7) [S1, S2, unofficial].
4. Return $c$ [S1, S2, unofficial].

**Alternative Formulation:**
The update can be viewed as projecting the point onto each plane individually and then averaging the projected points [S1, S2, unofficial]:
1. For each plane $P_i$, calculate the projected point: $p'_i = c - dist_i \cdot n_i$ [S1, S2, unofficial].
2. Update $c = \frac{1}{M} \sum_{i=1}^{M} p'_i$ [S1, S2, unofficial].
This is mathematically equivalent to the displacement averaging method [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

def iterative_feature_projection(intersecting_edges, cell_center, iterations=5, step_factor=0.7):
    c = cell_center
    num_edges = len(intersecting_edges)
    for _ in range(iterations):
        avg_displacement = Vec3(0, 0, 0)
        for edge in intersecting_edges:
            distance = edge.normal.dot(c - edge.mid)
            displacement = edge.normal * distance
            avg_displacement = avg_displacement + displacement
        avg_displacement = avg_displacement * (1.0 / num_edges)
        c = c - (avg_displacement * step_factor)
    return c
```

**Edge Cases and Pitfalls:**
- **Non-intersecting Planes:** The algorithm may fail if the planes defined by the edge normals do not intersect at a common point [S1, S2, unofficial].
- **Direction of Update:** Subtracting the average vector moves the point towards the planes, converging to the minimum. Adding the vector moves the point away from the intersection, causing divergence [S1, S2, unofficial].
- **Convergence Stability:** Using a step factor less than 1.0 (e.g., 0.7) stabilizes convergence in the least amount of iterations, but is not strictly necessary if the geometry is well-behaved [S1, S2, unofficial].

## Operating characteristics
The sources do not provide measured performance, complexity analysis, or explicit usage guidelines beyond the iterative nature and fixed iteration count [S1, S2, unofficial]. Not given in the sources.

## Background
The method is discussed in the context of implementing dual contouring for voxel-based games, specifically referencing issues with normal calculation and vertex placement in online forums [S1, S2, unofficial].

## Sources
[S1] Dual Contouring - Finding the feature point, normals off, https://gamedev.stackexchange.com/questions/111387, fetched 2026-10-28 (unofficial)
[S2] Dual Contouring - Finding the feature point, normals off, https://gamedev.stackexchange.com/questions/111387/dual-contouring-finding-the-feature-point-normals-off?noredirect=1&lq=1, fetched 2026-10-29 (unofficial)
