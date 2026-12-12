# Real-time particle isosurface extraction

Also called: Block subdivision particle isosurface, Particle isosurface extraction

## Overview
Real-time particle isosurface extraction is a technique for the fast, high-quality polygonization of isosurfaces over thousands of particles in an unbounded spatial domain using small working memory [S1]. It solves the bottleneck of high computational cost and large memory requirements associated with common surface extraction algorithms for particle-based simulations [S1]. The method is distinguished from its siblings by combining three specific components: a block subdivision algorithm that divides the volume into seamless blocks to limit memory and enable parallelization, a "Marching Slices" approach that processes the volume slice-by-slice to avoid excessive cache growth, and a 2D insert/1D lookup particle cache for exact and fast field evaluation [S1]. Unlike [Fiber Surface Extraction](14192-fiber-surface-extraction.md), which uses range-space projection for vector fields, this method computes scalar field values on-the-fly by summing radial basis functions from nearby particles [G].

## How it works
The algorithm takes as input a list of particles, where each particle has $(x, y, z)$ coordinates, and outputs a list of triangles represented by a vertex and index buffer [S1]. It requires that the implicit field produced by each particle is radially monotonic, continuous, and has a limited radius of influence [S1].

### Data Structures
*   **Particle List**: An array of structures containing 3D position coordinates $(x, y, z)$ [S1].
*   **Block List**: A list of spatial blocks defining the decomposition of the render volume [S1].
*   **Particle Cache**: A 2D data structure used for fast lookup of particles contributing to a sample point [S1]. The specific internal layout is not detailed in the sources, but it operates on 2D data structures amenable to graphics hardware [S1].
*   **Triangle Buffer**: A vertex buffer and index buffer storing the output mesh [S1].

### Parameters
*   $R_c$: The cutoff radius, defining the limited radius of influence for each particle's implicit field [S1].
*   $S$: The size of a cube used in the marching cubes grid [S1].
*   $T$: The threshold value where surfaces are generated [S1]. A threshold of 0.2 corresponds to an isosurface of radius 1 for a single particle [S1].

### Implicit Field Function
The implicit field function $f(r)$ for a particle at distance $r$ is defined as [S1]:

$$
f(r) = \begin{cases} 
(r/(\sqrt{2}R_c))^4 - (r/(\sqrt{2}R_c))^2 + 0.25 & \text{if } r < R_c \\
0 & \text{otherwise}
\end{cases}
$$

This function is radially monotonic, continuous, and has a limited radius of influence [S1].

### Algorithm Steps
1.  **Block Subdivision**: Divide the render volume into a list of seamless blocks. This avoids seams or inconsistencies in the surface between adjacent blocks, limits the upper bound of memory usage, and enables multi-threaded rendering [S1].
2.  **Iterate Blocks**: Process the volume one block at a time [S1].
3.  **Build Particle Cache**: For the current block, build a particle lookup cache to accelerate field value calculations. This cache enables fast and accurate lookups for field-contributing particles by finding all particles within a fixed influence radius $R_c$ that contribute to a sample point, without finding particles outside that radius [S1].
4.  **Marching Slices**: Extract the isosurface within the block using the "Marching Slices" approach. This polygonizes the isosurface in a slice-by-slice fashion [S1].
    *   This approach avoids excessive growth of cached data by discarding slices of cached data that will not be reused in the future [S1].
    *   It guarantees a single visit to each cube intersecting the isosurface without keeping global information on all visited cubes [S1].
    *   Rendering in slices improves the locality of memory accesses [S1].
5.  **Field Evaluation**: For each sample point (cube vertex) in the current slice, calculate the field value by summing the contributions of nearby particles found in the cache [S1].
    *   The field calculation routine calculates field values and normals [S1].
6.  **Vertex Calculation**: Interpolate vertex positions and normals based on the field values and the standard Marching Cubes logic (using `edgeTable` and `triangleTable` as per [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md)) [G].
    *   User-defined data (e.g., colors, texture coordinates) can be generated using custom field and vertex calculation routines [S1].
7.  **Output**: Append the generated triangles to the vertex and index buffer [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def normalized(self): 
        l = self.length()
        return self * (1.0/l) if l > 1e-9 else Vec3(0,0,0)

def particle_field(pos, particles, Rc):
    val = 0.0
    for p in particles:
        r = (pos - p.pos).length()
        if r < Rc:
            u = r / (2**0.5 * Rc)
            val += u**4 - u**2 + 0.25
    return val

def real_time_particle_isosurface_extraction(particles, Rc, S, T):
    vertices = []
    indices = []
    # Determine bounding box to define grid extent [G]
    min_x = min(p.pos.x for p in particles)
    max_x = max(p.pos.x for p in particles)
    min_y = min(p.pos.y for p in particles)
    max_y = max(p.pos.y for p in particles)
    min_z = min(p.pos.z for p in particles)
    max_z = max(p.pos.z for p in particles)

    # Block subdivision: iterate over blocks (exact block dimensions not given in sources) [G]
    block_size = S * 4
    bx_start = int(min_x / block_size) * block_size
    bx_end = int(max_x / block_size + 1) * block_size
    by_start = int(min_y / block_size) * block_size
    by_end = int(max_y / block_size + 1) * block_size
    bz_start = int(min_z / block_size) * block_size
    bz_end = int(max_z / block_size + 1) * block_size

    for bx in range(bx_start, bx_end, block_size):
        for by in range(by_start, by_end, block_size):
            for bz in range(bz_start, bz_end, block_size):
                # Marching Slices: process one slice at a time along Z [S1]
                z_start = bz
                z_end = min(bz + block_size, max_z)
                for z in range(z_start, z_end, S):
                    # 2D Insert 1D Lookup Cache: build cache for this slice [S1]
                    cache = [p for p in particles if abs(p.pos.z - z) < Rc]

                    x_start = bx
                    x_end = min(bx + block_size, max_x)
                    for x in range(x_start, x_end, S):
                        y_start = by
                        y_end = min(by + block_size, max_y)
                        for y in range(y_start, y_end, S):
                            # Cube corners
                            corners = [
                                Vec3(x, y, z), Vec3(x+S, y, z), Vec3(x+S, y+S, z), Vec3(x, y+S, z),
                                Vec3(x, y, z+S), Vec3(x+S, y, z+S), Vec3(x+S, y+S, z+S), Vec3(x, y+S, z+S)
                            ]
                            # Field evaluation using cache
                            vals = [particle_field(c, cache, Rc) for c in corners]

                            # Marching Cubes state determination [G]
                            state = 0
                            for i, v in enumerate(vals):
                                if v >= T: state |= (1 << i)
                            if state == 0: continue

                            # Triangle generation (standard MC lookup [G])
                            tris = generate_mc_triangles(corners, vals, state)
                            for tri in tris:
                                for v in tri:
                                    vertices.append(v)
                                indices.append(len(vertices)-3)
                                indices.append(len(vertices)-2)
                                indices.append(len(vertices)-1)
    return vertices, indices

def generate_mc_triangles(corners, vals, state):
    edges = [
        (0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]
    edge_points = []
    for e in edges:
        v0, v1 = corners[e[0]], corners[e[1]]
        val0, val1 = vals[e[0]], vals[e[1]]
        if (val0 < T) != (val1 < T):
            t = (T - val0) / (val1 - val0)
            pt = v0 + (v1 - v0) * t
            edge_points.append(pt)
    # Standard Marching Cubes triangle table [G]
    table = {
        1: [(0,7,3)], 2: [(0,1,5)], 3: [(0,1,7),(7,1,5)], 4: [(1,2,6)],
        5: [(0,7,3),(0,1,5),(5,1,7)], 6: [(0,1,7),(7,1,5),(5,1,2),(2,1,6)],
        7: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        8: [(1,2,6),(1,6,5)], 9: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        10: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        11: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        12: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        13: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        14: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)],
        15: [(0,7,3),(0,1,5),(5,1,7),(5,1,2),(2,1,6),(2,1,3)]
    }
    # Map edge indices to actual points
    triangles = []
    for tri in table.get(state, []):
        triangles.append((edge_points[tri[0]], edge_points[tri[1]], edge_points[tri[2]]))
    return triangles
```

### Edge Cases and Pitfalls
*   **Seams**: The block subdivision algorithm must ensure seamless blocks to avoid surface inconsistencies between adjacent blocks [S1].
*   **Cache Growth**: The Marching Slices approach is designed to avoid excessive growth of cached data by discarding slices that will not be reused [S1].
*   **Parallelization**: The algorithm was presented in a single thread, but parallelization at the block-level offers potential for nearly linear speedup for particle distributions spanning more than one block [S1].
*   **Hardware**: The algorithm operates with 2D data structures, making it amenable to implementation on programmable graphics hardware optimized for 2D texture lookups [S1].

## Operating characteristics
*   **Time Complexity**: The algorithm achieves high performance by avoiding global hashing and using a cache that only includes particles within the influence radius [S1].
*   **Memory Complexity**: It uses small working memory by processing blocks and slices sequentially, discarding unused data [S1].
*   **Measured Performance**:
    *   In the Fountain scene with 3000 particles, $R_c=3.0$, $T=0.2$, $S=0.5$:
        *   Approach 1: 1,859,083 Cubes/Sec, 3,657,317 Tris/Sec, 0.741 MB Render Mem, 1.548 MB Cache Mem, 29.1 FPS [S1].
        *   Approach 2: 1,033,835 Cubes/Sec, 2,033,716 Tris/Sec, 10.513 MB Render Mem, 8.022 MB Cache Mem, 16.2 FPS [S1].
        *   Approach 3: 477,330 Cubes/Sec, 939,837 Tris/Sec, 8.611 MB Render Mem, 0.364 MB Cache Mem, 7.4 FPS [S1].
    *   Performance with $T=0.75$ was identical to $T=0.2$ in the reported metrics [S1].
*   **Strengths**: Significant memory reductions and speed improvements over existing approaches for unbounded particle isosurface extraction [S1]. Enables real-time rendering of dynamic particle-based entities [S1].
*   **Limitations**: The source notes that the algorithm was presented in a single thread; parallelization is a future direction [S1].
*   **When to use**: When rendering dynamic particle-based entities in real-time, such as in video games, where memory usage and speed are critical [S1].
*   **When not to use**: When high-quality transparent surface rendering with back-to-front order is required without modification (though the method can be extended for this) [S1].

## Background
The technique was introduced in [S1]. It was employed in a video game environment to render dynamic particle-based entities, such as a "blob monster" that can be blown to bits and reassemble, running interactively at 50-60fps [S1]. The method builds on the topological logic of [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## Sources
[S1] Real-time particle isosurface extraction, https://doi.org/10.1145/1342250.1342256, fetched 2026-11-04
