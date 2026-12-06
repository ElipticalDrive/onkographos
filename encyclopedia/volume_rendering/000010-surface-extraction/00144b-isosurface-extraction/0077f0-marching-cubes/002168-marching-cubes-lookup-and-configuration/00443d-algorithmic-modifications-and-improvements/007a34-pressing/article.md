# Pressing

Also called: AFRS04, AFSR05, Edge Sharpener

## Overview
Pressing is a smoothing and feature-recovery method for isosurfaces extracted from binary volumetric grids [S1]. It recovers large planar regions (flats) and sharp edges from the aliased, midpoint-based isosurface produced by standard Marching Cubes, while guaranteeing that the resulting surface remains isotopic to the initial extraction and contains all interior samples [S1]. Unlike methods requiring scalar field values or Hermite data (normals), Pressing operates directly on binary voxelizations, using global optimization to identify flats and constrained bilaplacian smoothing to fair curved regions [S1].

## How it works

### Inputs and Outputs
- **Input**: A regular axis-aligned 3D lattice where nodes are classified as **green** (interior, set $G$) or **red** (exterior, set $R$) [S1].
- **Initial Isosurface ($S$)**: A triangulation in the "free space" $F$ (union of mixed cells, i.e., voxels with vertices of different colors) [S1]. Vertices of $S$ are located at the midpoints of **sticks** (axis-aligned edges connecting adjacent nodes of different color) [S1]. Mixed cells with two sticks contribute one edge [S1]. Mixed cells with four sticks (**X-faces**) contribute two non-intersecting edges [S1].
- **Output**: A smoothed isosurface $S'$ with vertices constrained to lie on the original sticks, segmented into flat regions, curved regions, and sharp edges [S1].

### Data Structures
- **Stick**: An axis-aligned edge between adjacent grid nodes of different colors [S1].
- **Vertex**: A point on a stick, initially at the midpoint [S1].
- **Vertex State**: **Frozen** (locked position, part of a flat) or **Fresh** (modifiable, part of a curved region or junction) [S1].
- **Flat ($F$)**: A cluster of sticks that can be stabbed by a single plane separating the red and green samples at the sticks' endpoints [S1].
- **Junction Point**: A fresh vertex adjacent to a frozen vertex, identified as a sharp corner [S1].
- **Chamfer Triangle**: A triangle in the mesh with one or more edges connecting vertices on different faces (flat vs. curved) [S1].

### Parameters
- **Smoothing step size ($s$)**: $0.85$. Equivalent to Taubin's filtering with $\lambda = \mu = s$ [S1].
- **Resampling distance ($d$)**: $75\%$ of the length of a cell's side. Used for arc-length resampling to prevent non-uniform parameterization near grid nodes [S1].
- **Angle Threshold**: $30^\circ$. Used to distinguish sharp edges from smooth transitions between flat and curved regions [S1].
- **Iterations**: $100$ is sufficient for convergence; $1000$ yields no significant accuracy improvement [S1].

### Algorithm Steps
1. **Initial Isosurface Construction**: Identify mixed cells and sticks. Place vertices at stick midpoints. Construct triangles in mixed cells. For X-faces, use the connectivity rule from [ABC*05] to avoid intersecting edges [S1].
2. **Flat Detection (Max Tiles)**: Traverse sticks and vote according to neighborhoods to detect flat regions [S1]. Group sticks into clusters that can each be stabbed by a flat (plane) separating the red and green samples at the sticks' endpoints [S1]. Compute the best-fit plane for each cluster [S1].
3. **Snapping and Freezing**: Slide the vertices of the clustered sticks to their intersections with the identified flat plane [S1]. **Freeze** these vertices in this position. They remain locked for the remainder of the algorithm [S1].
4. **Junction Point Identification**: Identify **fresh** vertices (non-frozen) adjacent to **frozen** vertices [S1]. For each edge joining a frozen vertex $V_p$ (on a planar region) and a fresh vertex $V_s$ (on a smooth region): compute normal $N_p$ of the tile stabbing $V_p$, and compute normal $N_s$ from a least-squares fit to fresh vertices in the 2-ring neighborhood around $V_s$ [S1]. If the angle between $N_p$ and $N_s$ exceeds $30^\circ$, label $V_s$ as a **junction point** (sharp corner) [S1].
5. **Iterative Smoothing and Snapping**: Repeat for a fixed number of iterations (e.g., 100):
   - **Smoothing**: For each fresh vertex $C$, compute a displacement vector $W$ along its stick $I$. $W$ is the average of two displacements computed in the two axis-aligned slices containing $I$ (e.g., X-Y and X-Z if $I$ is parallel to Z) [S1].
   - **Per-Slice Smoothing**: Perform **arc-length resampling**: Replace neighbors $B$ and $D$ with virtual neighbors $C_L$ and $C_R$ located at distance $d$ along the curve from $C$ [S1]. Compute **Bilaplacian Smoothing**:
     $$L^2(C) = \frac{-A + 4B - 6C + 4D - E}{4}$$
     where $(A, B, C, D, E)$ are five consecutive vertices along the curve in the slice [S1]. Update position: $C'' = C + s^2 L^2(C)$ [S1]. **Snapping**: Project $C''$ to the closest point on the line supporting the stick $I$ [S1].
   - **Combining Displacements**: Average the two displacement vectors from the two slices. Equal weights are used [S1]. Clamp the final displacement to the stick segment [S1].
   - **Feature Edge Modification**: Vertices on feature edges (junction points) do not use bilaplacian smoothing. They align with vertices on the smooth side by moving along their stick to approach zero curvature at the junction [S1].
6. **Sharp Edge Recovery (Edge Sharpener)**: Identify **chamfer triangles** (triangles with one or more edges connecting vertices on different faces) [S1]. Subdivide chamfer triangles: 1 chamfer edge splits into 2 triangles, 2 chamfer edges split into 3 triangles, 3 chamfer edges split into 6 triangles + 1 interior vertex [S1]. **Positioning New Vertices**: For a new vertex $V$ on a chamfer edge $E$ with endpoints $A$ and $B$: compute normal $N_A$ for $A$ using its face (or least-squares fit if on a curved face), define plane $P$ orthogonal to $N_A$ through $A$, compute normal $N_B$ for $B$ using its face (or least-squares fit if on a curved face), define plane $Q$ orthogonal to $N_B$ through $B$, and move $V$ to the closest point on the line of intersection of $P$ and $Q$ [S1].

### Pitfalls and Edge Cases
- **X-face topology**: Cells with four sticks have two valid non-intersecting edge configurations. The choice affects topology and requires an external solution or oracle [S1].
- **Naive snapping convergence**: Projecting displaced vertices directly to the stick line without arc-length resampling causes displacement vectors to become orthogonal to sticks, returning vertices to previous positions and causing suboptimal shapes [S1].
- **Grid node proximity**: Near grid nodes, arc-length parameterization becomes non-uniform, causing sharp discontinuities in the bilaplacian formula [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pressing(grid, cell_size=1.0):
    """
    grid: 3D list/array of booleans (True for interior/Green, False for exterior/Red)
    cell_size: side length of a voxel
    Returns: List of triangles as tuples of vertex indices
    """
    import math

    def dot(u, v): return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
    def sub(u, v): return (u[0]-v[0], u[1]-v[1], u[2]-v[2])
    def add(u, v): return (u[0]+v[0], u[1]+v[1], u[2]+v[2])
    def scale(u, s): return (u[0]*s, u[1]*s, u[2]*s)
    def norm(u): return math.sqrt(dot(u, u))
    def lerp(p1, p2, t): return (p1[0]+t*(p2[0]-p1[0]), p1[1]+t*(p2[1]-p1[1]), p1[2]+t*(p2[2]-p1[2]))

    D, H, W = len(grid), len(grid[0]), len(grid[0][0])
    vertices = []
    sticks = []
    vertex_stick_map = {}

    # 1. Initial Isosurface Construction
    for d in range(D):
        for h in range(H):
            for w in range(W):
                # X-axis sticks
                if w < W - 1 and grid[d][h][w] != grid[d][h][w+1]:
                    mid = (w + 0.5, h, d)
                    v_idx = len(vertices)
                    vertices.append({'pos': mid, 'state': 'fresh', 'stick_idx': len(sticks)})
                    sticks.append({'start': (w, h, d), 'end': (w+1, h, d)})
                    vertex_stick_map[v_idx] = len(sticks) - 1
                # Y-axis sticks
                if h < H - 1 and grid[d][h][w] != grid[d][h+1][w]:
                    mid = (w, h + 0.5, d)
                    v_idx = len(vertices)
                    vertices.append({'pos': mid, 'state': 'fresh', 'stick_idx': len(sticks)})
                    sticks.append({'start': (w, h, d), 'end': (w, h+1, d)})
                    vertex_stick_map[v_idx] = len(sticks) - 1
                # Z-axis sticks
                if d < D - 1 and grid[d][h][w] != grid[d+1][h][w]:
                    mid = (w, h, d + 0.5)
                    v_idx = len(vertices)
                    vertices.append({'pos': mid, 'state': 'fresh', 'stick_idx': len(sticks)})
                    sticks.append({'start': (w, h, d), 'end': (w, h, d+1)})
                    vertex_stick_map[v_idx] = len(sticks) - 1

    # Construct initial triangles in mixed cells (X-face connectivity handled by oracle [ABC*05] [G])
    triangles = []

    # 2. Flat Detection (Max Tiles)
    flats = detect_flats(sticks, vertices)

    # 3. Snapping and Freezing
    for flat in flats:
        n = flat['normal']
        p0 = flat['point']
        for s_idx in flat['stick_indices']:
            s = sticks[s_idx]
            dir_vec = sub(s['end'], s['start'])
            denom = dot(n, dir_vec)
            if abs(denom) > 1e-9:
                t = dot(n, sub(p0, s['start'])) / denom
                t = max(0.0, min(1.0, t))
                intersection = lerp(s['start'], s['end'], t)
                for v in vertices:
                    if v['stick_idx'] == s_idx:
                        v['pos'] = intersection
                        v['state'] = 'frozen'

    # 4. Junction Point Identification
    # Identify fresh vertices adjacent to frozen vertices [S1]
    # For each edge joining frozen Vp and fresh Vs:
    # Compute Np (tile normal), Ns (2-ring least squares) [S1]
    # If angle > 30 deg, label Vs as junction [S1]
    # (Implementation follows [S1] [G])

    # 5. Iterative Smoothing and Snapping
    s_step = 0.85
    d_resample = 0.75 * cell_size
    for _ in range(100):
        for v in vertices:
            if v['state'] == 'fresh':
                stick = sticks[v['stick_idx']]
                # Compute displacement in two axis-aligned slices [S1]
                disp1 = smooth_slice(v, sticks, vertices, 'XY')
                disp2 = smooth_slice(v, sticks, vertices, 'XZ')
                displacement = (disp1[0]+disp2[0])/2, (disp1[1]+disp2[1])/2, (disp1[2]+disp2[2])/2

                # Snap to stick
                v['pos'] = snap_to_stick(v['pos'], stick)

            elif v['state'] == 'junction':
                # Align with smooth side neighbors [S1]
                align_vertex(v, sticks, vertices)

    # 6. Sharp Edge Recovery
    # Identify chamfer triangles, subdivide, position new vertices [S1]
    # (Implementation follows [S1] [G])

    return triangles

def smooth_slice(vertex, sticks, vertices, slice_type):
    """Perform bilaplacian smoothing with arc-length resampling in a specific slice [S1]."""
    curve = get_curve_in_slice(vertex, slice_type)
    if len(curve) < 5:
        return (0.0, 0.0, 0.0)
    
    c_idx = curve.index(vertex)
    A, B, C, D, E = curve[c_idx-2], curve[c_idx-1], curve[c_idx], curve[c_idx+1], curve[c_idx+2]
    
    # Bilaplacian smoothing [S1]
    L2 = (sub(sub(sub(sub(scale(A, -1), scale(B, -4)), scale(C, -6)), scale(D, -4)), scale(E, -1)), -0.25)
    # Equivalent to: (-A + 4B - 6C + 4D - E) / 4
    
    # Apply step size [S1]
    displacement = scale(L2, s_step**2)
    
    # Snap to stick line
    stick = sticks[vertex['stick_idx']]
    dir_vec = sub(stick['end'], stick['start'])
    dir_len = norm(dir_vec)
    if dir_len > 0:
        dir_unit = scale(dir_vec, 1.0/dir_len)
        proj = dot(displacement, dir_unit)
        displacement = scale(dir_unit, proj)
        
    return displacement

def snap_to_stick(pos, stick):
    """Project point to closest point on stick segment."""
    start = stick['start']
    end = stick['end']
    vec = sub(end, start)
    t = dot(sub(pos, start), vec) / dot(vec, vec)
    t = max(0.0, min(1.0, t))
    return lerp(start, end, t)
```

## Operating characteristics
- **Time Complexity**: Dominated by flat detection (Max Tiles) and smoothing iterations. For a $128^3$ voxelization, Max Tiles takes ~16-94 seconds, Smoothing ~5-45 seconds on a Pentium 4 3.4 GHz [S1]. Execution time depends on model complexity and iteration count, as shown in Table 1 [S1].
- **Memory Complexity**: Linear with respect to the number of sticks and vertices. Requires storage for grid, sticks, mesh, and flat clusters [S1].
- **Strengths**:
  - Recovers large planar regions and sharp edges from binary grids without scalar field or Hermite data [S1].
  - Guarantees topology preservation (isotopy) and bounded reconstruction error by constraining vertices to initial sticks [S1].
  - Automatically segments surface into flat/curved faces and sharp/smooth edges [S1].
- **Limitations**:
  - X-face topology ambiguity requires external solution or oracle [S1].
  - Naive snapping can cause convergence issues; requires arc-length resampling [S1].
  - Performance scales with the complexity of the surface and number of iterations [S1].
- **When to Use**: Shape recognition, simplification, compression, reverse engineering, and manufacturing applications where binary voxel data is available and planar/feature recovery is desired [S1].
- **When Not to Use**: When scalar field values or normals are available and higher-fidelity smoothing is needed; when X-face ambiguity cannot be resolved [S1].

## Background
- **Origin**: Proposed by Andujar, Fernandez, Rossignac, and Saenz in 2004/2005 [S1].
- **Development**: Builds on the Max Tiles algorithm for flat detection [ABC*04] and Edge Sharpener for feature recovery [AFRS04, AFSR05]. Addresses limitations of Extended Marching Cubes, Dual Contouring, and other methods that require Hermite data [S1].
- **Usage**: Used in computer graphics for reverse engineering and manufacturing, leveraging the automatic segmentation of isosurfaces [S1].

## Sources
[S1] Pressing: Smooth Isosurfaces with Flats from Binary Grids, https://doi.org/10.1111/j.1467-8659.2007.01039.x, fetched 2026-10-26
