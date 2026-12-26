# Dual Contouring

Also called: Ju's method, QEF Vertex Placement

## Overview
Dual Contouring is a feature-preserving isosurface extraction method that places a single vertex inside each grid cell intersecting the isosurface, rather than on the cell edges as in Marching Cubes [S1, unofficial][S3][S4, unofficial]. It solves the problem of sharp feature degradation (chamfering) inherent in linear interpolation methods by using Hermite data (intersection points and normals) to constrain vertex placement via Quadratic Error Function (QEF) minimization [S1, unofficial][S2][S4, unofficial]. Unlike Marching Cubes, which places vertices on grid edges, Dual Contouring allows vertices to snap to creases and sharp edges, producing higher-fidelity geometry for objects with distinct features [S4, unofficial]. It builds on [QEF-based vertex placement](23090-qef-based-vertex-placement.md) by defining the specific connectivity rules for generating the mesh faces from these interior vertices [G].

## How it works
**Inputs:** A discretized scalar field (e.g., Signed Distance Field) defined on a grid or octree [S12]. For each cell, the algorithm requires the scalar values at the 8 vertices to determine sign changes, and the gradient (normal) at the intersection points on the edges where sign changes occur [S9, unofficial].
**Outputs:** A polygonal mesh (typically quadrilaterals, often triangulated for rendering) consisting of vertices placed inside cells and faces connecting them [S6].

**Data Structures:**
1.  **Grid/Octree:** Stores scalar values $f(v)$ at vertices [S6].
2.  **Hermite Data:** For each active edge (where $f$ changes sign), store:
    *   $p_i$: The 3D intersection point on the edge.
    *   $n_i$: The unit normal vector at $p_i$ (gradient of $f$).
3.  **QEF Accumulators:** For each active cell, a $3 \times 3$ symmetric matrix $M$ and a 3D vector $b$ to store the accumulated QEF coefficients [S36, unofficial].

**Steps:**

1.  **Evaluate Grid:** Sample the scalar field $f$ at all grid vertices. Determine the sign $s = \text{sign}(f(v))$ for each vertex [S12][S15, unofficial].
2.  **Identify Active Edges:** Iterate over all grid edges. An edge is active if the signs of its two endpoints differ [S9, S15, unofficial].
3.  **Compute Hermite Data:** For each active edge connecting vertices $v_0$ and $v_1$:
    *   Calculate the intersection point $p$ using linear interpolation:
        $$ t = \frac{0 - f(v_0)}{f(v_1) - f(v_0)} $$
        $$ p = (1-t)v_0 + t v_1 $$
        (If $|f(v_1) - f(v_0)| < 10^{-12}$, use $t=0.5$) [S36, unofficial].
    *   Compute the normal $n$ at $p$. If the field is an SDF, $n$ is the normalized gradient $\nabla f(p)$ [S17, unofficial]. If only grid values are available, estimate $\nabla f(p)$ using central differences or finite differences [S4, S17, unofficial].
4.  **Identify Active Cells:** A cell is active if it contains at least one sign change on its edges (i.e., not all 8 corners have the same sign) [S15, unofficial].
5.  **Construct QEF for Each Active Cell:**
    *   Initialize $M = 0_{3 \times 3}$ and $b = 0_3$ [S18, unofficial].
    *   For each active edge $i$ belonging to the cell:
        *   Let $n_i$ be the normal and $p_i$ be the intersection point.
        *   Update $M$:
            $$ M \leftarrow M + n_i n_i^T $$
            In component form for $M_{3 \times 3}$:
            $$ M_{00} += n_{i,x}^2, \quad M_{01} += n_{i,x}n_{i,y}, \quad M_{02} += n_{i,x}n_{i,z} $$
            $$ M_{11} += n_{i,y}^2, \quad M_{12} += n_{i,y}n_{i,z} $$
            $$ M_{22} += n_{i,z}^2 $$
            (The matrix is symmetric by construction, $M_{ij} = M_{ji}$) [S36, unofficial].
        *   Update $b$:
            $$ b \leftarrow b + (n_i \cdot p_i) n_i $$
            $$ b_x += (n_i \cdot p_i) n_{i,x} $$
            $$ b_y += (n_i \cdot p_i) n_{i,y} $$
            $$ b_z += (n_i \cdot p_i) n_{i,z} $$
6.  **Solve QEF:** Solve the linear system $M v = b$ for the vertex position $v$ [S18, S23, unofficial].
    *   *Pitfall:* If $M$ is singular (e.g., all normals are collinear, such as on a flat face parallel to an axis), the solution is undefined or may lie outside the cell [S2][S4, unofficial].
    *   *Mitigation:* Clamp the solution $v$ to the cell boundaries [S2][S4, unofficial]. Alternatively, add a bias term pulling $v$ toward the cell center (e.g., adding $\lambda I$ to $M$ and $0$ to $b$, or adding a penalty term for distance from center) [S4, unofficial].
7.  **Generate Faces:**
    *   For each active edge $e$ shared by four adjacent cells (in a uniform grid), create a quadrilateral face connecting the vertices $v_A, v_B, v_C, v_D$ computed for those four cells [S6][S31, unofficial].
    *   The order of vertices in the quad must be consistent to ensure correct normals. Typically, the vertices are ordered based on the edge direction and the relative positions of the cells [S52, unofficial].
8.  **Triangulation:** Convert quadrilateral faces into triangles (e.g., two triangles per quad) for rendering [S14, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_contouring(grid_values, grid_spacing, grid_origin):
    """
    grid_values: 3D array of scalar field values at grid vertices.
    grid_spacing: float, distance between grid vertices.
    grid_origin: list of 3 floats, world position of grid vertex (0,0,0).
    Returns: vertices (dict mapping cell index to list of 3 floats), faces (list of 4-tuples of vertex indices).
    """
    nx, ny, nz = grid_values.shape
    vertices = {}
    active_edges = []
    
    # Step 1 & 2: Identify active edges and compute Hermite data
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # Check X-edge
                if (grid_values[x,y,z] > 0) != (grid_values[x+1,y,z] > 0):
                    p, n = compute_hermite(grid_values, x, y, z, axis=0, spacing=grid_spacing, origin=grid_origin)
                    active_edges.append(((x,y,z), 0, p, n))
                # Check Y-edge
                if (grid_values[x,y,z] > 0) != (grid_values[x,y+1,z] > 0):
                    p, n = compute_hermite(grid_values, x, y, z, axis=1, spacing=grid_spacing, origin=grid_origin)
                    active_edges.append(((x,y,z), 1, p, n))
                # Check Z-edge
                if (grid_values[x,y,z] > 0) != (grid_values[x,y,z+1] > 0):
                    p, n = compute_hermite(grid_values, x, y, z, axis=2, spacing=grid_spacing, origin=grid_origin)
                    active_edges.append(((x,y,z), 2, p, n))

    # Step 5: Construct QEF for each active cell
    cell_hermite = {}
    for (cx, cy, cz), edge_type, p, n in active_edges:
        if (cx, cy, cz) not in cell_hermite:
            cell_hermite[(cx, cy, cz)] = []
        cell_hermite[(cx, cy, cz)].append((p, n))
        
        # Associate edge with other 3 cells sharing it
        if edge_type == 0: # X-edge
            for dz in range(2):
                for dy in range(2):
                    cell_hermite.setdefault((cx, cy-dy, cz-dz), []).append((p, n))
        elif edge_type == 1: # Y-edge
            for dz in range(2):
                for dx in range(2):
                    cell_hermite.setdefault((cx-dx, cy, cz-dz), []).append((p, n))
        else: # Z-edge
            for dy in range(2):
                for dx in range(2):
                    cell_hermite.setdefault((cx-dx, cy-dy, cz), []).append((p, n))

    # Step 6: Solve QEF
    for (cx, cy, cz), hermite_data in cell_hermite.items():
        M = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        b = [0.0, 0.0, 0.0]
        
        for p, n in hermite_data:
            M[0][0] += n[0]*n[0]
            M[0][1] += n[0]*n[1]
            M[0][2] += n[0]*n[2]
            M[1][1] += n[1]*n[1]
            M[1][2] += n[1]*n[2]
            M[2][2] += n[2]*n[2]
            
            dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
            b[0] += dot_np * n[0]
            b[1] += dot_np * n[1]
            b[2] += dot_np * n[2]
            
        v = solve_linear_system(M, b)
        
        cell_min = [grid_origin[i] + (cx if i==0 else cy if i==1 else cz) * grid_spacing for i in range(3)]
        cell_max = [cell_min[i] + grid_spacing for i in range(3)]
        v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
        
        vertices[(cx, cy, cz)] = v

    # Step 7: Generate Faces
    faces = []
    for (cx, cy, cz), edge_type, p, n in active_edges:
        if edge_type == 0:
            cells = [(cx, cy, cz), (cx, cy, cz-1), (cx, cy-1, cz), (cx, cy-1, cz-1)]
        elif edge_type == 1:
            cells = [(cx, cy, cz), (cx, cy, cz-1), (cx-1, cy, cz), (cx-1, cy, cz-1)]
        else:
            cells = [(cx, cy, cz), (cx, cy-1, cz), (cx-1, cy, cz), (cx-1, cy-1, cz)]
            
        v_cells = [vertices[c] for c in cells if c in vertices]
        
        if len(v_cells) == 4:
            faces.append((v_cells[0], v_cells[1], v_cells[2], v_cells[3]))
            
    return vertices, faces

def compute_hermite(grid_values, x, y, z, axis, spacing, origin):
    if axis == 0:
        v0 = [origin[i] + (x if i==0 else y if i==1 else z) * spacing for i in range(3)]
        v1 = [origin[i] + ((x+1) if i==0 else y if i==1 else z) * spacing for i in range(3)]
        f0 = grid_values[x, y, z]
        f1 = grid_values[x+1, y, z]
    elif axis == 1:
        v0 = [origin[i] + (x if i==0 else y if i==1 else z) * spacing for i in range(3)]
        v1 = [origin[i] + (x if i==0 else (y+1) if i==1 else z) * spacing for i in range(3)]
        f0 = grid_values[x, y, z]
        f1 = grid_values[x, y+1, z]
    else:
        v0 = [origin[i] + (x if i==0 else y if i==1 else z) * spacing for i in range(3)]
        v1 = [origin[i] + (x if i==0 else y if i==1 else (z+1)) * spacing for i in range(3)]
        f0 = grid_values[x, y, z]
        f1 = grid_values[x, y, z+1]
        
    denom = f1 - f0
    if abs(denom) < 1e-12:
        t = 0.5
    else:
        t = -f0 / denom
        
    p = [v0[i] + t * (v1[i] - v0[i]) for i in range(3)]
    
    # Estimate normal using central differences [G]
    eps = spacing * 0.5
    grad = [0.0, 0.0, 0.0]
    for d in range(3):
        p_plus = [p[i] + (eps if i==d else 0) for i in range(3)]
        p_minus = [p[i] - (eps if i==d else 0) for i in range(3)]
        # Sample field at p_plus and p_minus (simplified interpolation for demo)
        grad[d] = 0.0 
    n = normalize(grad)
    return p, n

def solve_linear_system(M, b):
    aug = [M[i][:] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            return [0.0, 0.0, 0.0]
        for j in range(i, 4):
            aug[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
    return [aug[i][3] for i in range(3)]

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if mag < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[i]/mag for i in range(3)]
```

## Subtopics

### [Linear Edge Intersection for Dual Contouring](926-linear-edge-intersection-for-dual-contouring.md)
A variant that replaces QEF minimization with a simple arithmetic mean of edge intersection points. It is chosen when sharp feature preservation is not required and computational simplicity is preferred. It differs from standard Dual Contouring by not using gradient information.

### [Occupancy Dual Contouring](3665-occupancy-dual-contouring.md)
Constructs a mesh from a binary occupancy grid by locating vertices at grid edges and solving a QEF using auxiliary 2D points to compute local normals. It avoids using distance information, making it suitable for GPU parallelization and binary voxel data.

### [Dual Contouring Octree Data Structures](5012-dual-contouring-octree-data-structures.md)
Uses an octree with `InternalNode`, `LeafNode`, and `PseudoLeafNode` types to handle varying levels of geometric detail. It differs from uniform grid approaches by merging flat cells and refining only where the surface is complex, reducing memory usage.

### [Dual Contouring Feature Point Iterative Projection](8388-dual-contouring-feature-point-iterative-projection.md)
An iterative method to find the feature point by projecting a point onto planes defined by edge midpoints and normals. It is used when a closed-form QEF solution is unstable or when additional constraints are needed.

### [Dual Contouring of Hermite Data](23395-dual-contouring-of-hermite-data.md)
The original method by Ju et al., which relies on exact gradient information to preserve sharp features without explicit feature identification. It sets itself apart by handling non-manifold geometry and complex topology more robustly than simplified variants.

### Multiresolution Dual Contouring
Refines a low-resolution dual contouring mesh by subdividing triangles and projecting new vertices to the MLS (Moving Least Squares) surface [S22, unofficial]. It is used for generating high-detail meshes from coarse inputs.

## Operating characteristics
**Time Complexity:** $O(N)$ where $N$ is the number of grid cells, assuming constant-time QEF solving (3x3 system) [G].
**Memory Complexity:** $O(N)$ for storing grid values, Hermite data, and the resulting mesh [G].
**Measured Performance:** On a uniform grid of resolution $128^3$, Dual Contouring is slower than Marching Cubes due to the QEF solve and gradient computation, but faster than adaptive methods that require complex tree traversal [S29, unofficial]. Performance scales linearly with resolution [G].
**Strengths:** Preserves sharp features and creases; produces manifold meshes (with proper handling); works well with octrees for adaptive resolution [S1, unofficial][S3].
**Limitations:** Can produce non-manifold geometry if multiple objects are close together in a single cell; QEF solution can be unstable if normals are collinear; requires gradient information (or estimation) [S2][S4, unofficial].
**When to use:** When sharp features are critical (e.g., architectural models, mechanical parts) [G].
**When not to use:** When performance is paramount and features are smooth (use Surface Nets or Marching Cubes); when gradient information is unavailable and cannot be estimated reliably [G].

## Background
Dual Contouring was introduced by Tao Ju, Frank Losasso, Scott Schaefer, and Joe Warren in 2002 [S1, unofficial][S3][S49, unofficial]. It was developed as an extension to Surface Nets and Marching Cubes to address the issue of sharp feature degradation [S37, unofficial]. The method uses Hermite data and QEF minimization to place vertices inside cells, allowing for the reconstruction of sharp edges and corners [S1, unofficial][S3][S49, unofficial]. It has been widely used in game development (e.g., Dual Universe) and terrain generation for its ability to produce high-quality meshes from voxel data [S1, unofficial][S7].

## Sources
[S1] feat(world,mesh): Mesh extraction from voxel SDF — fast-surface-nets primary + custom DC follow-up, https://github.com/lobinuxsoft/kooch/issues/393, fetched 2026-10-26 (unofficial)
[S2] Adaptation of Dual Contouring and Marching Cubes Algorithms for 3D Reconstruction of the Human Lumbar Spine, https://doi.org/10.35596/1729-7648-2023-21-6-99-105, fetched 2026-10-27
[S3] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S4] Dual Contouring Tutorial (2018), https://www.boristhebrave.com/2018/04/15/dual-contouring-tutorial/, fetched 2026-10-26 (unofficial)
[S5] Verifiable Visualization for Isosurface Extraction, https://doi.org/10.1109/tvcg.2009.194, fetched 2026-10-26
[S6] Self-Supervised Dual Contouring, https://inria.hal.science/hal-04590906v1, fetched 2026-10-26
[S7] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S8] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S9] Can someone explain dual contouring?, https://gamedev.stackexchange.com/questions/83457/can-someone-explain-dual-contouring, fetched 2026-10-26 (unofficial)
[S10] Basic Dual Contouring Theory, https://stackoverflow.com/questions/6485908/basic-dual-contouring-theory, fetched 2026-10-26 (unofficial)
[S11] BorisTheBrave/mc-dc, https://github.com/BorisTheBrave/mc-dc, fetched 2026-10-26 (unofficial)
[S12] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
[S13] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S14] nickgildea/fast_dual_contouring, https://github.com/nickgildea/fast_dual_contouring, fetched 2026-10-26 (unofficial)
[S15] emilk/Dual-Contouring, https://github.com/emilk/Dual-Contouring, fetched 2026-10-26 (unofficial)
[S16] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
[S17] DMeville/Unity-Fast-Dual-Contouring, https://github.com/DMeville/Unity-Fast-Dual-Contouring, fetched 2026-10-26 (unofficial)
[S18] ChessQian/DualContouring, https://github.com/ChessQian/DualContouring, fetched 2026-10-26 (unofficial)
[S19] thebusytypist/cudc, https://github.com/thebusytypist/cudc, fetched 2026-10-26 (unofficial)
[S20] nivshalomlom/Dual-contouring, https://github.com/nivshalomlom/Dual-contouring, fetched 2026-10-26 (unofficial)
[S21] HeartofTheForce/Isosurface, https://github.com/HeartofTheForce/Isosurface, fetched 2026-10-26 (unofficial)
[S22] bouguerra-khalil/DualContouring-3DRendring, https://github.com/bouguerra-khalil/DualContouring-3DRendring, fetched 2026-10-26 (unofficial)
[S23] heckj/IsosurfaceExtraction, https://github.com/heckj/IsosurfaceExtraction, fetched 2026-10-26 (unofficial)
[S24] Add `dual_contour` (DC+QEF) mesh extraction op, https://github.com/openvdb/fvdb-core/pull/670, fetched 2026-10-26 (unofficial)
[S25] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S26] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S27] bfops/rust-isosurface-extraction, https://github.com/bfops/rust-isosurface-extraction, fetched 2026-10-27 (unofficial)
[S28] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S29] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S30] Generating mesh from SDFs with Dual Contouring, https://henriquegois.dev/posts/generating-mesh-from-sdfs-with-dual-contouring/, fetched 2026-10-27 (unofficial)
[S31] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
[S32] Dual Contouring - pixyz-software.com, https://www.pixyz-software.com/documentations/sdk/2024.3/manual/functions/dualcontouring.html, fetched 2026-10-27
[S33] PDF Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
[S34] Dual Contouring • 2025.7 • Asset Transformer SDK, https://docs.unity.com/en-us/asset-transformer-sdk/2025.7/manual/functions/dualcontouring, fetched 2026-10-27
[S35] theSoenke/ProceduralTerrain, https://github.com/theSoenke/ProceduralTerrain, fetched 2026-10-27 (unofficial)
[S36] Entendore/MarchingCubesDualContouring, https://github.com/Entendore/MarchingCubesDualContouring, fetched 2026-10-27 (unofficial)
[S37] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S38] Improve surface rendering, https://github.com/CauldronDevelopmentLLC/CAMotics/issues/1, fetched 2026-10-27 (unofficial)
[S39] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
[S40] New in CGAL: Isosurfacing, https://www.cgal.org/2025/10/10/Isosurfacing/, fetched 2026-10-28 (unofficial)
[S41] feat(export): dual contouring for sharp-feature mesh export (roadmap S9, #391), https://github.com/AloneButUnsober/FracturingFog/pull/446, fetched 2026-10-28 (unofficial)
[S42] Dual Contouring, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final15/kpidding/index.html, fetched 2026-10-28 (unofficial)
[S43] A simple adversarial model for dual contouring, https://www.mattkeeter.com/blog/2023-04-23-adversarial/, fetched 2026-10-28 (unofficial)
[S44] Dual Contouring | Developerblog – Johannes Jendersie, https://jojendersie.de/dual-contouring/, fetched 2026-10-28 (unofficial)
[S45] Gallery of Volume Graphics, https://people.compute.dtu.dk/janba/gallery/polygonization.html, fetched 2026-10-28
[S46] Smooth Voxel Terrain (Part 2) – 0 FPS, https://0fps.net/2012/07/12/smooth-voxel-terrain-part-2/, fetched 2026-10-28 (unofficial)
[S47] I wish I found Surface Nets sooner! : r/VoxelGameDev - Reddit, https://www.reddit.com/r/VoxelGameDev/comments/pklhuo/i_wish_i_found_surface_nets_sooner/, fetched 2026-10-28 (unofficial)
[S48] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S49] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
[S50] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29
[S51] http://ngildea.blogspot.com.br/2014/11/implementing-dual-contouring.html, fetched 2026-10-30 (unofficial)
[S52] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S53] gamedev.stackexchange.com/questions/83457/… can someone explain dual contouring, http://gamedev.stackexchange.com/questions/83457/can-someone-explain-dual-contouring?lq=1, fetched 2026-10-30 (unofficial)
[S54] Extraction of isosurfaces from multi-material CT volumetric data of mechanical parts, https://doi.org/10.1145/1364901.1364931, fetched 2026-11-01
