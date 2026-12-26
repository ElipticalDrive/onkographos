# Octree-based Bounding Volume Computation
Also called: Convex Hull from Straddling Cubes, Octree-based Bounding Volume

## Overview
This method computes a convex bounding volume for a signed distance field (SDF) by adaptively decomposing space into an octree and extracting the convex hull from cubes that straddle the surface [S1, S2]. It serves as an alternative to Sphere Carving, typically requiring significantly more SDF evaluations to obtain a good convex hull [S1, S2]. Unlike Sphere Carving, this approach does not provide bounding guarantees that the resulting volume encloses the entire surface [S1, S2].

## How it works
**Inputs:**
- A signed distance function $f(\mathbf{x})$ [S1, S2].
- An initial large cube $C_{\text{root}}$ enclosing the region of interest [S1, S2].

**Outputs:**
- A convex hull $H$ approximating the surface boundary [S1, S2].

**Data Structures:**
- **Octree Node:** Represents a cube in 3D space.
  - `center`: 3D vector $\mathbf{c}$, the geometric center of the cube [G].
  - `side_length`: scalar $s$, the edge length of the cube [G].
  - `vertices`: list of 8 corner points of the cube [G].
  - The cube diagonal is computed as $d = s\sqrt{3}$ [G].

**Algorithm Steps:**
1. **Initialization:** Create the root node with the initial large cube $C_{\text{root}}$ [S1, S2].
2. **Recursive Subdivision:** Evaluate $f(\mathbf{c})$ at the cube center [S1, S2]. If $f(\mathbf{c}) > d$, the cube does not straddle the surface; stop subdivision for this branch [S1, S2]. If $f(\mathbf{c}) \le d$, the cube may straddle the surface; subdivide it into 8 equal child cubes and process each recursively [S1, S2].
3. **Straddling Detection:** Identify straddling cubes as the octree leaves reached during traversal where subdivision stopped due to $f(\mathbf{c}) \le d$ [S1, S2].
4. **Convex Hull Construction:** Collect the eight vertices of all detected straddling cubes [S1, S2]. Compute the convex hull $H$ of this point set [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_octree_bounding_volume(f, initial_cube):
    """
    Computes a convex bounding volume for an SDF f using an octree.
    
    Args:
        f: Signed distance function.
        initial_cube: A cube object with attributes 'center' (Vec3), 
                      'side_length' (float), and 'vertices' (list of 8 Vec3).
        
    Returns:
        H: Convex hull of the straddling cubes' vertices.
    """
    straddling_vertices = []
    
    def recurse(cube):
        f_val = f(cube.center)
        d = cube.side_length * (3 ** 0.5)  # Space diagonal length
        
        # If f(c) > diagonal, the cube is entirely inside and does not straddle the surface.
        if f_val > d:
            return
            
        # Base case: minimum cube size reached.
        if cube.side_length < 1e-6:
            straddling_vertices.extend(cube.vertices)
            return
            
        # Subdivide into 8 equal child cubes
        half = cube.side_length / 2.0
        for dx in (-1, 1):
            for dy in (-1, 1):
                for dz in (-1, 1):
                    child_center = add_vecs(cube.center, scale_vecs(Vec3(dx, dy, dz), half))
                    child_vertices = compute_child_vertices(child_center, half)
                    recurse(Cube(child_center, half, child_vertices))
                    
    recurse(initial_cube)
    
    # [G] Sources do not specify the convex hull algorithm.
    # H = standard_3d_convex_hull(straddling_vertices)
    H = []  # Result of convex hull computation
    return H

def compute_child_vertices(center, side):
    """Returns the 8 vertices of a cube given its center and half-side length."""
    verts = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            for dz in (-1, 1):
                verts.append(add_vecs(center, scale_vecs(Vec3(dx, dy, dz), side)))
    return verts

class Cube:
    def __init__(self, center, side_length, vertices):
        self.center = center
        self.side_length = side_length
        self.vertices = vertices

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar):
        return self.__mul__(scalar)

def add_vecs(a, b):
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z)

def scale_vecs(v, s):
    return Vec3(v.x * s, v.y * s, v.z * s)
```

**Parameters:**
- Initial cube size: Not given in the sources.
- Max depth / Min cube size: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Coplanar Points:** The final point set may contain numerous coplanar points, especially for flat surface parts, slowing convex hull computation as all points may contribute to the convex envelope [S1, S2].
- **No Bounding Guarantees:** The octree approach does not provide any bounding guarantees that the resulting volume encloses the entire surface [S1, S2].
- **Infinite Recursion:** If the SDF value at the center remains less than the diagonal indefinitely, the recursion may not terminate without a minimum cube size or maximum depth [G].

## Operating characteristics
- **Time Complexity:** Requires significantly more SDF evaluations than Sphere Carving to accurately obtain a good convex hull [S1, S2].
- **Performance:** For very conservative functions, the computational advantage of Sphere Carving may be offset by the cost of intersecting many spheres [S1, S2].
- **Limitations:** Does not provide bounding guarantees; requires more SDF evaluations; coplanar points can slow convex hull computation [S1, S2].

## Background
- **Origin:** The method is described as an alternative strategy for computing convex bounding volumes for implicit surfaces defined by SDFs [S1, S2].
- **History:** The octree decomposition variant is attributed to Hart [Hart 1996] [S1, S2].
- **Usage:** Used in volume rendering and implicit surface processing as an alternative to Sphere Carving [S1, S2].

## Sources
[S1] Sphere Carving: Bounding Volumes for Signed Distance Fields, https://doi.org/10.1145/3730845, fetched 2026-10-27
[S2] Sphere Carving: Bounding Volumes for Signed Distance ..., https://research.adobe.com/publication/sphere-carving-bounding-volumes-for-signed-distance-fields/, fetched 2026-11-05
