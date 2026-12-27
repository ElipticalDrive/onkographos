# Generalized Voxelization with Non-Cubic Elements

Also called: Palette-based voxelization, Voxelization using elements of different shapes

## Overview
This method approximates a 3D polygonal object $O$ using a discrete set of elements $P$ from a predefined palette, where each element is bounded by and contained within a single voxel $V$ of a regular grid [S1, unofficial]. Unlike standard voxelization which assigns binary values (empty/full) to cubic voxels, this approach minimizes approximation error by selecting the best-fitting non-cubic shape from the palette for partial intersections, without increasing memory occupation [S1, unofficial]. It differs from surface-reconstruction methods like Marching Cubes or extended cuberille models by focusing on volumetric approximation for artistic recreation rather than surface visualization [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
1. **Object $O$**: A 3D polygonal object, assumed to be a closed two-manifold surface [S1, unofficial].
2. **Grid**: A regular 3D grid of voxels $V$ with resolution $(N_x, N_y, N_z)$ and dimensions $(x_l, y_l, z_l)$ per voxel [S1, unofficial].
3. **Palette $P$**: A set of possible elements $P = \{E_0, \dots, E_n\}$ where $n \ge 1$. $E_0 = \emptyset$ (empty) and $E_1 = V$ (full cubic voxel). Other elements are polyhedrons with rectangular and diagonal faces, including transformations like mirroring and axis swapping [S1, unofficial].

**Outputs:**
* A voxel grid where each voxel $(i, j, k)$ is assigned an element index $e_{i,j,k} \in \{0, \dots, n\}$ corresponding to the best-matching element $E_{e_{i,j,k}} \in P$ [S1, unofficial].

### Data Structures
* **Voxel Grid**: A 3D array of integers of size $N_x \times N_y \times N_z$. Each cell stores the index of the selected element from the palette [S1, unofficial].
* **Palette $P$**: A list or lookup table of geometric primitives. Each primitive $E_v$ is defined by its geometry (vertices/faces) relative to the voxel local coordinate system $[0, x_l] \times [0, y_l] \times [0, z_l]$ [S1, unofficial].
* **Object Description Function $o(x, y, z)$**: A boolean or binary function returning 1 if point $(x,y,z)$ is inside object $O$, 0 otherwise [S1, unofficial].
* **Element Description Function $e_v(x, y, z)$**: A boolean or binary function returning 1 if point $(x,y,z)$ is inside element $E_v$, 0 otherwise [S1, unofficial].

### Numbered Steps

1. **Partition Space**: Divide the 3D space containing object $O$ into a regular grid of voxels $V$. Each voxel $V$ is a box of size $x_l \times y_l \times z_l$ with center $(x_c, y_c, z_c)$ and integer indices $(i, j, k)$. Points $(x, y, z)$ in voxel $(i, j, k)$ satisfy:
   $$ i \cdot x_l \le x < (i + 1) \cdot x_l, \quad j \cdot y_l \le y < (j + 1) \cdot y_l, \quad k \cdot z_l \le z < (k + 1) \cdot z_l $$
   [S1, unofficial]

2. **Trivial Assignment**: For each voxel $V$, determine the intersection with $O$.
   * If $V \subseteq O$ (fully contained), assign $E_1$ (full voxel).
   * If $V \cap O = \emptyset$ (fully empty), assign $E_0$ (empty).
   * If $\emptyset \subset V \cap O \subset V$ (partial intersection), proceed to Step 3.
   [S1, unofficial]

3. **Compute Similarity**: For partial intersections, compute the similarity measure $B_v$ for each element $E_v \in P$. The measure is the normalized integral of a metric $g$ over the voxel volume:
   $$ B_v = \frac{\int_0^{z_l} \int_0^{y_l} \int_0^{x_l} g(e_v(x, y, z), o(x, y, z), x, y, z) \, dx \, dy \, dz}{G} $$
   where $G$ is a normalization constant:
   $$ G = \int_0^{z_l} \int_0^{y_l} \int_0^{x_l} \max_{(H,Z)\in\{0,1\}^2} (g(H, Z, x, y, z)) \, dx \, dy \, dz $$
   [S1, unofficial]

4. **Select Element**: Select the element $E_{v^*}$ that maximizes $B_v$:
   $$ v^* = \arg \max_{v} B_v $$
   Assign $E_{v^*}$ to the voxel.
   [S1, unofficial]

5. **Monte Carlo Approximation**: Since analytical integration is complex, approximate $B_v$ using Monte Carlo sampling. Generate a finite set of random points $U$ uniformly distributed inside the voxel space $V$. The approximation $\hat{B}_v$ is:
   $$ \hat{B}_v = \frac{1}{|U|} \sum_{(x,y,z) \in U} g(e_v(x, y, z), o(x, y, z), x, y, z) \approx G \cdot B_v $$
   As $|U| \to \infty$, $\hat{B}_v \to G \cdot B_v$.
   [S1, unofficial]

6. **Optimization (Column Processing)**: To optimize memory access and computation, process voxels in columns. Fix indices $i$ and $j$, and vary only $k$ (the z-axis). For each column, cast a set $U_r$ of $t$ randomly positioned rays parallel to the z-axis. Each ray is identified by $(x, y) \in [0, x_l] \times [0, y_l]$. Compute intersections of these rays with $O$ to determine $o(x, y, z)$ efficiently for all $z$ in the column [S1, unofficial].

### Formulas and Metrics

The metric $g(e, o, x, y, z)$ measures the difference between the element value $e$ and object value $o$ at a point. Three specific metrics are defined:

1. **Nearest Approximation**: Minimizes mean squared difference.
   $$ g_N(e, o, x, y, z) = 1 - (e - o)^2 $$
   * $g_N = 1$ if $e = o$ (match).
   * $g_N = 0$ if $e \neq o$ (mismatch).
   [S1, unofficial]

2. **Best Outer Box**: Computes the smallest approximation containing the object. Penalizes cases where the object is full ($o=1$) but the element is empty ($e=0$).
   $$ g_O(e, o, x, y, z) = 2 - (e - o) - \frac{1}{2} \text{step}(e - o) $$
   where $\text{step}(x) = 0$ if $x < 0$, and $1$ otherwise.
   * Note: The text states this term tends to $-\infty$ when $o=1, e=0$, effectively excluding such elements. Table 1 in the source confirms $g_O = -\infty$ for $e=0, o=1$.
   [S1, unofficial]

3. **Best Inner Box**: Computes the largest approximation contained in the object. Penalizes cases where the element is full ($e=1$) but the object is empty ($o=0$).
   $$ g_I(e, o, x, y, z) = 2 - (e - o)^2 - \frac{1}{2} \text{step}(o - e) $$
   * Note: This ensures elements with $e=1, o=0$ are excluded (effectively $-\infty$ penalty).
   [S1, unofficial]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def generalized_voxelization(object_mesh, grid_resolution, voxel_size, palette, num_rays, samples_per_ray):
    """
    Performs generalized voxelization using non-cubic elements.
    """
    Nx, Ny, Nz = grid_resolution
    xl, yl, zl = voxel_size
    grid = [[[0 for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    # Define the metric function g (e.g., Nearest Approximation)
    def metric(e, o):
        return 1 - (e - o)**2

    # Process voxels in columns (fix i, j; vary k) for cache efficiency [S1, unofficial]
    for i in range(Nx):
        for j in range(Ny):
            # Generate random rays for this column [S1, unofficial]
            rays = []
            for _ in range(num_rays):
                rx = random.uniform(0, xl)
                ry = random.uniform(0, yl)
                rays.append((rx, ry))
            
            # Compute ray intersections with the object for each ray [G]
            ray_intersections = []
            for rx, ry in rays:
                gx = i * xl + rx
                gy = j * yl + ry
                ray_origin = (gx, gy, 0)
                ray_direction = (0, 0, 1)
                # Compute intersections of the ray with the object O, returning sorted z-coordinates [G]
                intersections = compute_ray_mesh_intersections(ray_origin, ray_direction, object_mesh)
                intersections.sort()
                ray_intersections.append(intersections)
            
            for k in range(Nz):
                z_min = k * zl
                z_max = (k + 1) * zl
                
                best_score = -float('inf')
                best_elem_idx = 0
                
                # Evaluate each element in the palette
                for elem_idx in range(len(palette)):
                    score = 0.0
                    num_samples = 0
                    
                    # Monte Carlo integration over the voxel volume using the rays [S1, unofficial]
                    for ray_idx, (rx, ry) in enumerate(rays):
                        intersections = ray_intersections[ray_idx]
                        
                        # Sample points along the ray segment inside the voxel
                        for _ in range(samples_per_ray):
                            rz = random.uniform(z_min, z_max)
                            
                            # Evaluate o(x,y,z) using the precomputed intersections [S1, unofficial]
                            o_val = sum(1 for z_int in intersections if z_int < rz) % 2
                            
                            # Evaluate e(x,y,z) using local coordinates
                            rz_local = rz - z_min
                            e_val = palette[elem_idx].contains_point(rx, ry, rz_local)
                            
                            score += metric(e_val, o_val)
                            num_samples += 1
                    
                    if num_samples > 0:
                        avg_score = score / num_samples
                        if avg_score > best_score:
                            best_score = avg_score
                            best_elem_idx = elem_idx
                
                grid[i][j][k] = best_elem_idx

    return grid

def compute_ray_mesh_intersections(origin, direction, mesh):
    """Standard ray-mesh intersection returning sorted z-coordinates of entry/exit points [G]."""
    # Implementation details omitted; returns list of z where ray enters/exits mesh
    return [] 
```

### Parameters and Typical Values
* **Palette Size ($n$)**: The source uses a palette composed of the main transformations of four original elements [S1, unofficial].
* **Number of Samples ($|U|$)**: Depends on desired accuracy. Higher samples reduce noise but increase computation. The source does not specify a fixed number, but notes that $|U| \to \infty$ yields exact results [S1, unofficial].
* **Voxel Size**: Determined by the desired resolution of the output model.

### Edge Cases and Pitfalls
* **Infinity Penalties**: The Best Outer Box and Best Inner Box metrics involve terms that tend to $-\infty$ for specific mismatches ($e=0, o=1$ for Outer; $e=1, o=0$ for Inner). Implementation must handle these values to prevent invalid element selection or numerical instability.
* **Element Constraint**: Elements must be completely contained within the voxel ($E_v \cap V = E_v$). Elements extending beyond voxel boundaries are excluded [S1, unofficial].
* **Object Topology**: The method assumes closed two-manifold surfaces, ensuring an even number of ray intersections [S1, unofficial].

## Operating characteristics

* **Time Complexity**: $O(N_x N_y N_z \cdot n \cdot |U|)$, where $n$ is the number of elements in the palette and $|U|$ is the number of Monte Carlo samples per voxel. Column processing optimizes memory access and computation order by processing voxels in columns and casting rays [S1, unofficial].
* **Memory Complexity**: $O(N_x N_y N_z)$ for the output grid. The palette size is negligible. This fulfills the goal of not increasing memory occupation compared to standard binary voxelization [S1, unofficial].
* **Strengths**:
  * Better approximation of curved or diagonal surfaces compared to binary voxels.
  * Low memory footprint.
  * Suitable for artistic recreation where the "look" of the voxelization matters more than strict volumetric accuracy [S1, unofficial].
* **Limitations**:
  * Approximation error is still present, especially for complex geometries with small features.
  * Computationally expensive due to Monte Carlo integration and ray-object intersections.
  * Limited to elements contained within a single voxel, restricting the types of shapes that can be represented [S1, unofficial].
* **When to Use**: Artistic and advertising purposes where the goal is to recreate models using small components that resemble palette elements, emphasizing artistic nature [S1, unofficial].
* **When Not to Use**: When strict volumetric accuracy is required, or when real-time performance is critical without hardware acceleration.

## Background

* **Origin**: The method was introduced by Davide Cavagnino and Marco Gribaudo from the University of Turin, Italy, in 2010 [S1, unofficial].
* **Paper**: "Discretization of 3D models using voxel elements of different shapes," published in the proceedings of the Computer Graphics International (CGI) 2010 conference, edited by O. Deussen and P. Jepp [S1, unofficial].
* **History**: The work extends traditional voxelization (which uses cubic voxels) by introducing a palette of non-cubic elements. It differentiates itself from surface reconstruction methods like Marching Cubes and extended cuberille models by focusing on volumetric approximation for artistic purposes rather than surface visualization [S1, unofficial].
* **Usage**: The technique has been used to create models with artistic and advertising purposes, guiding the recreation of original models using geometry instancing in tools like Blender [S1, unofficial].

## Sources

[S1] Discretization of 3D Models Using Voxel Elements of Different Shapes, https://doi.org/10.2312/compaesth/compaesth10/091-098, fetched 2026-10-28 (unofficial)
