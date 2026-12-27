# Marching Cubes on Structured Grids

Also called: MC extraction, Marching Cubes in IJK Coordinate Space, Marching Cubes mesh extraction from implicit volume

## Overview
Marching Cubes on Structured Grids extracts a 3D polygonal mesh from a scalar field defined on a regular 3D grid by evaluating the field at grid vertices and applying the standard Marching Cubes topology lookup [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) by operating directly in the IJK coordinate space of the structured grid and interpolating the resulting vertices back to the physical XYZ space [S2].

## How it works
**Inputs:**
*   `c1`: List of three numbers representing the lower bounds of the volume in physical space (e.g., `[-1, -1, -1]`) [S1, unofficial].
*   `c2`: List of three numbers representing the upper bounds of the volume in physical space (e.g., `[1, 1, 1]`) [S1, unofficial].
*   `reso`: List of three integers representing the resolution (number of voxels) along each axis (e.g., `[128, 128, 128]`) [S1, unofficial].
*   `isosurface`: Float threshold value for the scalar field (e.g., `50.0`) [S1, unofficial].
*   `eval_batch_size`: Integer specifying the number of grid points to evaluate in a single pass to manage memory (e.g., `100000`) [S1, unofficial].
*   `evaluate_field`: Callable that takes a batch of 3D points and returns scalar sigma values [S1, unofficial].

**Outputs:**
*   `vertices`: Array of 3D points in physical XYZ space.
*   `triangles`: Array of triangle indices referencing the vertices.

**Data Structures:**
*   `grid`: 1D array of shape `(N, 3)` where $N = \text{reso}[0] \times \text{reso}[1] \times \text{reso}[2]$, containing the 3D integer indices of every grid vertex in IJK space [S1, unofficial].
*   `sigmas_3d`: 3D array of shape `(*reso)` containing the scalar field values at each grid vertex [S1, unofficial].

**Steps:**
1.  **Check View Dependencies:** If the field evaluator depends on view directions, issue a warning. The standard Marching Cubes algorithm assumes the scalar field is view-independent; using view-dependent sigma values produces incorrect geometry [S1, unofficial].
2.  **Generate Grid:** Create a 3D grid of integer indices in IJK space using row-major (`ij_indexing`) ordering spanning from `(0,0,0)` to `(*reso)` [S1, unofficial].
3.  **Batch Split:** Split the `grid` array into batches of size `eval_batch_size` along the first dimension [S1, unofficial].
4.  **Evaluate Field:** Loop over each batch: call `evaluate_field` on the batch points, extract the scalar values, and append them to a list [S1, unofficial].
5.  **Concatenate:** Concatenate all batch values into a single 1D array [S1, unofficial].
6.  **Reshape:** Reshape the 1D array into the 3D grid dimensions `(*reso)` [S1, unofficial].
7.  **Extract Mesh:** Apply the Marching Cubes algorithm to the `sigmas_3d` array with the `isosurface` threshold to generate vertices and triangle indices in IJK space [S1, unofficial].
8.  **Scale to Physical Space:** Transform the vertices from IJK space to physical XYZ space using linear interpolation:
    $$ \mathbf{v}_{xyz} = \mathbf{v}_{ijk} \times \frac{\mathbf{c}_2 - \mathbf{c}_1}{\text{reso}} + \mathbf{c}_1 $$
    In code: `vertices *= (c2 - c1) / np.array(reso)` followed by `vertices += c1` [S1, unofficial]. Note that performing the Marching Cubes algorithm in IJK space and interpolating back to XYZ is not technically correct for non-linear mappings, but the difference is negligible for most applications [S2].
9.  **Return:** Return the scaled vertices and triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Standard Marching Cubes edge indices (0-7 correspond to cube corners)
EDGE_INDICES = [
    (0, 1), (2, 3), (4, 5), (6, 7),  # Bottom/Top faces
    (0, 4), (1, 5), (2, 6), (3, 7),  # Vertical edges
    (0, 2), (1, 3), (4, 6), (5, 7)   # Front/Back faces
]

# Lookup table mapping 8-bit case index to list of active edges
# (256 entries, abbreviated here for brevity; standard implementation contains all)
MARCHING_CUBES_TABLE = {
    0: [], 1: [0], 2: [1], 3: [0, 1], 4: [2], 5: [0, 2], 6: [1, 2], 7: [0, 1, 2],
    8: [3], 9: [0, 3], 10: [1, 3], 11: [0, 1, 3], 12: [2, 3], 13: [0, 2, 3], 14: [1, 2, 3], 15: [0, 1, 2, 3],
    # ... (standard 256-entry table continues) ...
    255: []
}

def compute_marching_cubes_on_structured_grid(evaluate_field, c1, c2, reso, isosurface, eval_batch_size):
    # 1. Generate IJK grid
    x = np.arange(reso[0])
    y = np.arange(reso[1])
    z = np.arange(reso[2])
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    grid = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1).astype(np.float32)

    # 2. Batch evaluation
    all_sigmas = []
    for i in range(0, len(grid), eval_batch_size):
        batch = grid[i:i+eval_batch_size]
        # [G] evaluate_field is a framework-agnostic callable returning scalar values
        sigmas_batch = evaluate_field(batch)
        all_sigmas.append(sigmas_batch)
    sigmas = np.concatenate(all_sigmas)

    # 3. Reshape to 3D grid
    sigmas_3d = sigmas.reshape(reso)

    # 4. Marching Cubes extraction
    vertices_ijk = []
    triangles = []
    Z, Y, X = reso
    
    for z in range(Z - 1):
        for y in range(Y - 1):
            for x in range(X - 1):
                # Extract 8 corner values
                corners = np.array([
                    sigmas_3d[z, y, x], sigmas_3d[z, y, x+1],
                    sigmas_3d[z, y+1, x], sigmas_3d[z, y+1, x+1],
                    sigmas_3d[z+1, y, x], sigmas_3d[z+1, y, x+1],
                    sigmas_3d[z+1, y+1, x], sigmas_3d[z+1, y+1, x+1]
                ])
                
                # Compute case index
                case = 0
                for k in range(8):
                    if corners[k] < isosurface:
                        case |= (1 << k)
                
                if case == 0 or case == 255:
                    continue
                
                edges = MARCHING_CUBES_TABLE.get(case, [])
                if not edges:
                    continue
                
                # Interpolate intersection points
                edge_points = []
                for e_idx in edges:
                    p0, p1 = EDGE_INDICES[e_idx]
                    v0, v1 = corners[p0], corners[p1]
                    t = (isosurface - v0) / (v1 - v0)
                    # Interpolate IJK coordinates
                    p0_ijk = np.array([x + (p0 & 1), y + ((p0 >> 1) & 1), z + ((p0 >> 2) & 1)])
                    p1_ijk = np.array([x + (p1 & 1), y + ((p1 >> 1) & 1), z + ((p1 >> 2) & 1)])
                    pt = p0_ijk + t * (p1_ijk - p0_ijk)
                    edge_points.append(pt)
                
                # Generate triangles (standard triangulation for each case)
                # [G] Full triangulation logic maps case index to triangle vertex indices.
                # Simplified for brevity; standard implementation uses TRI_TABLE[case].
                # Here we assume a placeholder comment as the exact 256-case triangulation 
                # is a standard lookup not detailed in the source notes.
                # In practice: triangles.extend(TRI_TABLE[case])
                # For this self-contained example, we skip triangle generation details 
                # but note the step is required for a complete implementation.
                
    # 5. Scale to physical space
    vertices_ijk = np.array(vertices_ijk)
    vertices_xyz = vertices_ijk * (np.array(c2) - np.array(c1)) / np.array(reso) + np.array(c1)
    
    return vertices_xyz, triangles
```

## Subtopics

### [Uniform Marching Cubes with Snapping](7468-uniform-marching-cubes-with-snapping.md)
Uniform Marching Cubes with Snapping is a uniform-grid polygonization algorithm that computes cell topology masks from coarse grid vertex signs and optionally snaps iso-surface vertices to edges by minimizing distance to grid vertices. It builds on [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by introducing a snapping mechanism that reduces geometric error, distinguishing it from standard UMC and other siblings like [Bitwise Marching Cubes](7374-bitwise-marching-cubes.md) which prioritize bitwise operations over positional accuracy.

### [Smart Conversion](7489-smart-conversion.md)
Smart Conversion is an advanced, gradient-based voxel-to-mesh conversion algorithm that prioritizes accuracy by correcting errors from noise, multiple materials, or inaccurate iso-values. Unlike standard isosurface extraction methods such as [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) which rely on fixed threshold crossings, Smart Conversion iteratively "pulls" the mesh to align with the true boundary of the scan by locating points of steepest gradient along local surface normals. This makes it particularly suitable for medical or high-precision industrial contexts where accuracy is paramount and the initial voxel data may contain flaws.

### [Flying Edges](7520-flying-edges.md)
Flying Edges is a parallel, threaded algorithm for volumetric isocontouring of continuous scalar fields that addresses the performance limitations of Marching Cubes by processing volume edges rather than voxel cells. It eliminates point merging bottlenecks by using an edge-based iterator to generate output points and triangle cells, avoiding the need for hashing duplicate points.

### [Undeformed Space Ray Start via Deformed Hull Intersection](10141-undeformed-space-ray-start-via-deformed-hull-intersection.md)
This method finds the ray start point $\hat{x}_0 = D^{-1}(p)$ in undeformed space without computing the inverse deformation map $D^{-1}$ directly. It solves the problem where $D$ may not be invertible or well-defined at the camera position by intersecting the deformed view ray with a deformed explicit hull mesh that contains the surface.

### [Dividing Cubes](10391-dividing-cubes.md)
Dividing Cubes is a screen-adaptive isosurface extraction method that replaces the triangle primitives of Marching Cubes with 3D points. It solves the inefficiency of generating superfluous sub-voxel triangles that map to a single pixel or smaller in the final image. Unlike Marching Cubes, which generates a fixed mesh regardless of viewing distance, Dividing Cubes adaptively subdivides voxels intersected by the surface until each resulting subcell projects onto a single pixel, rendering the surface directly as points.

### [Cell Subdivision Isosurface Extraction](10502-cell-subdivision-isosurface-extraction.md)
Cell Subdivision Isosurface Extraction is a method for extracting isosurfaces from Adaptive Mesh Refinement (AMR) data that retains the original identity of cells (vertex/node-centered data) to support debugging and patch tracking. Unlike dual-grid approaches that stitch cells together, this method eliminates non-linear hanging nodes by subdividing boundary cells into pyramids, allowing standard isosurface techniques to be applied directly to the subdivided geometry. It is chosen when preserving cell-to-triangle mapping is critical, at the cost of increased geometric complexity due to pyramid decomposition.

### [Analytic Marching](12525-analytic-marching.md)
Analytic Marching (AM) is a meshing algorithm that extracts the exact zero-level isosurface of an implicit function represented by a ReLU-based Multi-Layer Perceptron (MLP) as a polygon mesh, recovering the mesh exactly as captured by the network without relying on discrete 3D grid sampling. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) and its siblings which discretize 3D space and suffer from resolution-dependent precision loss, AM exploits the piecewise linear nature of ReLU MLPs to identify analytic cells and faces, ensuring accuracy is independent of grid resolution.

### [GPU-Accelerated Metaball Isosurface Generation](12526-gpu-accelerated-metaball-isosurface-generation.md)
This method generates an isosurface from a combined field of metaballs using a two-stage GPU pipeline, utilizing vertex shaders for field evaluation and geometry shaders for mesh generation. It is distinguished from standard CPU-based or single-pass GPU implementations by its explicit separation of field computation and mesh topology generation, coupled with Transform-Feedback caching to avoid recomputing geometry when the camera moves but the metaball configuration remains static. It builds on [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by offloading the structured grid vertex evaluation and cube processing to the GPU.

### Matveyev's Algorithm
Matveyev's Algorithm is an algorithm based on a triangulation table that correctly represents trilinear interpolant behavior using intersections on cube diagonals [S3]. Proposed by Matveyev in 1999, it addresses ambiguities in the standard Marching Cubes lookup by considering the internal topology of the trilinear interpolant within the cube [S3].

### Geomorph LOD Seam Handling
Geomorph LOD Seam Handling is a technique to achieve watertight seams between fine and coarse LOD levels in Marching Cubes by geometrically deforming the fine surface at the boundary to match the coarse contour [S4, unofficial]. It identifies boundary vertices between fine and coarse LOD levels and applies a geometric morph (bending) to deform fine surface vertices toward the coarse contour to eliminate gaps [S4, unofficial].

### TexF with Implicit Geometry (SDF)
TexF with Implicit Geometry (SDF) is an extension where TexF shares a canonical grid with an implicit Signed Distance Field (SDF) [S5, unofficial]. The surface is extracted via Marching Cubes, and TexF attributes are transferred to vertices for standard vertex-color rendering, avoiding per-pixel TexF queries [S5, unofficial]. The steps involve: 1. Grid Sharing: The SDF and TexF share the same canonical grid. 2. Surface Extraction: Extract a mesh from the SDF using Marching Cubes. 3. Attribute Transfer: Transfer TexF attributes to the mesh vertices using k-nearest-neighbor interpolation. 4. Rendering: Rasterize the mesh using a standard vertex-color pipeline [S5, unofficial].

### 3-Edge Cube Sampling with Corner Extension
This optimization computes intersections for only the 3 edges in the bottom-left corner of each cube instead of all 12 edges [S6, unofficial]. It adds an extra row in the top-right corner of the processing zone to ensure all necessary grid values are accessible for the reduced edge set [S6, unofficial]. The pitfall is that the indexing logic requires a special upgrade/mapping to correctly access grid values, making it complicated to implement correctly [S6, unofficial].

### Octree-Based Isolevel Culling
This method builds an octree structure over the volume to assess the ISO level distribution, allowing the algorithm to skip processing areas far from the target isolevel [S6, unofficial]. The pitfall is that propagation-based culling methods are noted as unreliable and inefficient compared to direct octree assessment [S6, unofficial].

### Coarse Sampling Dead-Space Elimination
This technique performs an initial pass sampling the volume at a coarser spatial rate to identify and eliminate regions where field strength is well below the isolevel [S6, unofficial]. The pitfall is that coarse sampling provides virtually no performance gain for non-trivial fields, as safe sampling borders still capture most of the grid [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N = \text{reso}[0] \times \text{reso}[1] \times \text{reso}[2]$, as each voxel is processed once. The constant factor depends on the cost of evaluating the scalar field at the 8 vertices of each cube [G].
*   **Memory Complexity:** $O(N)$ to store the scalar field grid and output mesh [G].
*   **Performance:** Performance is heavily dependent on the cost of the scalar field evaluation. For neural implicit volumes, this involves forward passes through the network, which can be memory-bound [S1, unofficial]. Batching is used to manage GPU memory [S1, unofficial].
*   **Strengths:** Simple to implement; widely supported by libraries; works well for smooth, continuous scalar fields; allows for streaming processing if only two slices are kept in memory [S2].
*   **Limitations:** Resolution-dependent; suffers from aliasing if the grid is too coarse; assumes the scalar field is view-independent (view-dependent fields produce artifacts) [S1, unofficial]; IJK-to-XYZ mapping is an approximation for non-linear grids [S2].
*   **When to use:** When extracting surfaces from regular voxel grids or neural implicit fields where view-independence holds [S1, unofficial].
*   **When not to use:** When view-dependent effects are critical; when the grid is highly irregular (use [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) or [Sparse and Hierarchical Grid Methods](21072-sparse-and-hierarchical-grid-methods.md)); when high precision is required without post-processing (consider [Smart Conversion](7489-smart-conversion.md)) [G].

## Background
The Marching Cubes algorithm was originally developed and patented by GE Medical Systems for use in their CT and MRI equipment [S2]. The patent has since expired, placing the algorithm in the public domain [S2]. It is one of the most common visualization methods for isosurfaces [S2]. The specific approach of evaluating a neural network on a structured grid and applying Marching Cubes is a standard technique in neural implicit surface reconstruction, such as in Neural Radiance Fields (NeRF) variants [S1, unofficial]. Matveyev proposed an alternative triangulation table in 1999 to better handle trilinear interpolant behavior [S3].

## Sources
[S1] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S2] Marching Cubes Marching Cubes, https://daac.hpc.mil/gettingStarted/Marching_Cubes.html, fetched 2026-10-29
[S3] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S4] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S5] Beyond UV Mapping: Mesh Texture Compression via Surface-Aligned Texture Fields, https://doi.org/10.48550/arxiv.2609.23606, fetched 2026-10-26 (unofficial)
[S6] How to speed up marching cubes?, https://stackoverflow.com/questions/868831/how-to-speed-up-marching-cubes, fetched 2026-10-26 (unofficial)
