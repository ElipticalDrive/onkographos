# Voxel Grid to Triangle Mesh Conversion

Also called: Exact Voxel-to-Mesh Triangulation, MeshLib Voxel-to-Mesh Conversion, Open3D Voxel Grid to Triangle Mesh Conversion, Quick Surface Mesh Filter, Surface Voxel Face Extraction, Voxel Grid to Watertight Mesh Conversion, gridToMesh

## Overview
Voxel Grid to Triangle Mesh Conversion extracts a triangular mesh that represents the exact volume of a discrete voxel grid by generating triangles only for the exposed faces of surface voxels [S2, unofficial]. It solves the problem of creating a watertight mesh from voxel data without the interpolation artifacts of methods like Marching Cubes, ensuring that every edge in the resulting mesh connects exactly two faces [S2, unofficial]. Unlike [Surface Nets Mesh Generation](11602-surface-nets-mesh-generation.md) which approximates surfaces through cell centers, this method preserves the blocky, axis-aligned geometry of the original grid [S4].

## How it works
**Inputs:**
1. A voxel grid representing occupancy or feature data, provided as a dense boolean array or sparse indices [S2, unofficial][S4].
2. Voxel dimensions (pitch/size) in 3D space, which may be uniform or anisotropic [S1, unofficial][S2, unofficial].
3. (Optional) An isosurface value if the input is a scalar volume rather than binary occupancy [S1, unofficial].

**Outputs:**
A triangle mesh (Triangle Geometry) containing vertices and indices defining the surface of the voxel set [S2, unofficial][S4].

**Data Structures:**
* **Voxel Grid:** Defined by a dense boolean encoding (shape $N_x \times N_y \times N_z$) or sparse indices, along with a spatial transform and pitch (spacing between voxel centers) [S2, unofficial].
* **Face Mask:** A 6-element boolean array per surface voxel, ordered as `[Right, Left, Front, Back, Top, Bottom]` [S2, unofficial].
* **Triangle Buffer:** A list of triangles, where each triangle is defined by 3 vertices [S2, unofficial]. In GPU implementations, this may be a structured buffer with an 8-byte header storing vertex/triangle counts, followed by 12-byte triangle entries (3 uint indices) [S6, unofficial].

**Parameters:**
* Voxel size/pitch (e.g., `Vector3f(1, 1, 5)` for anisotropic grids) [S1, unofficial].
* Half-pitch `hpitch = pitch / 2` used to calculate vertex offsets from the voxel center to form cube faces [S2, unofficial].

**Steps:**
1. **Load and Prepare Voxel Data:** If starting from image slices (e.g., TIFF), load them into a voxel object using a library like MeshLib, specifying the voxel size [S1, unofficial]. If starting from a binary grid, identify the "surface" voxels using a morphology operation or by iterating the grid [S2, unofficial].
2. **Compute Spatial Coordinates:** Calculate the 3D center coordinate for each surface voxel. For grid index $(i, j, k)$ and pitch $P=(p_x, p_y, p_z)$, the center is $C = (i \cdot p_x, j \cdot p_y, k \cdot p_z)$ [S2, unofficial]. Compute the half-pitch $hp = P/2$ [S2, unofficial].
3. **Detect Exposed Faces:** For each surface voxel center $C$ and its grid index $I$, initialize a 6-element boolean mask $M = [0, 0, 0, 0, 0, 0]$ [S2, unofficial]. Check each of the 6 neighbors $N_{dir}$ (Right: $I+(1,0,0)$, Left: $I+(-1,0,0)$, etc.) [S2, unofficial]. A face is exposed (set $M_{dir} = \text{True}$) if the neighbor index is out of bounds OR the neighbor voxel is not occupied in the original grid [S2, unofficial].
4. **Generate Triangles:** For each surface voxel with center $C$ and mask $M$, iterate through directions $d$ where $M_d$ is True [S2, unofficial]. Determine the four corners of the exposed face by offsetting $C$ by $\pm hp$ along the axes perpendicular to the face normal [S2, unofficial]. Triangulate the quad into two triangles with consistent outward-facing winding (counter-clockwise when viewed from outside) [S2, unofficial]. Add these triangles to the output mesh [S2, unofficial].
5. **Finalize Mesh:** Assemble the collected triangles into a mesh structure [S2, unofficial]. **Critical Pitfall:** To maintain strict watertightness (where every edge belongs to exactly two faces), disable vertex merging/processing during mesh creation. If vertices are merged automatically, floating-point precision issues or duplicate vertices at shared corners can cause edges to connect to 4 faces, breaking watertightness definitions [S2, unofficial]. Use `process=False` or equivalent constructor flags [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_grid_to_mesh(voxel_grid, pitch):
    """
    Converts a boolean voxel grid to a watertight triangle mesh.
    
    Args:
        voxel_grid: A 3D boolean array (True for occupied, False for empty).
        pitch: A tuple (px, py, pz) representing the spacing between voxel centers.
        
    Returns:
        vertices: List of 3D coordinates.
        triangles: List of triplets of vertex indices.
    """
    px, py, pz = pitch
    hp = (px / 2.0, py / 2.0, pz / 2.0)
    shape = voxel_grid.shape
    vertices = []
    triangles = []

    # Predefined corner offsets for each face direction with outward CCW winding.
    # Directions: 0:Right(+X), 1:Left(-X), 2:Front(+Y), 3:Back(-Y), 4:Top(+Z), 5:Bottom(-Z)
    # Each entry contains 4 (dx, dy, dz) sign tuples defining the quad vertices.
    face_corners = [
        [( 1, -1,  1), ( 1, -1, -1), ( 1,  1, -1), ( 1,  1,  1)], # Right
        [(-1, -1, -1), (-1, -1,  1), (-1,  1,  1), (-1,  1, -1)], # Left
        [(-1,  1,  1), ( 1,  1,  1), ( 1,  1, -1), (-1,  1, -1)], # Front
        [(-1, -1, -1), (-1, -1,  1), ( 1, -1,  1), ( 1, -1, -1)], # Back
        [(-1,  1,  1), (-1, -1,  1), ( 1, -1,  1), ( 1,  1,  1)], # Top
        [(-1, -1, -1), (-1,  1, -1), ( 1,  1, -1), ( 1, -1, -1)]  # Bottom
    ]

    # Identify surface voxels
    surface_indices = []
    for z in range(shape[2]):
        for y in range(shape[1]):
            for x in range(shape[0]):
                if not voxel_grid[x, y, z]:
                    continue
                is_surface = False
                # Check 6 neighbors
                for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if not (0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]):
                        is_surface = True
                        break
                    if not voxel_grid[nx, ny, nz]:
                        is_surface = True
                        break
                if is_surface:
                    surface_indices.append((x, y, z))

    # Generate triangles
    for x, y, z in surface_indices:
        cx, cy, cz = x * px, y * py, z * pz
        
        # Check which faces are exposed
        # Right (+X)
        if not (x + 1 < shape[0] and voxel_grid[x + 1, y, z]):
            _add_face(cx, cy, cz, hp, 0, vertices, triangles)
        # Left (-X)
        if not (x - 1 >= 0 and voxel_grid[x - 1, y, z]):
            _add_face(cx, cy, cz, hp, 1, vertices, triangles)
        # Front (+Y)
        if not (y + 1 < shape[1] and voxel_grid[x, y + 1, z]):
            _add_face(cx, cy, cz, hp, 2, vertices, triangles)
        # Back (-Y)
        if not (y - 1 >= 0 and voxel_grid[x, y - 1, z]):
            _add_face(cx, cy, cz, hp, 3, vertices, triangles)
        # Top (+Z)
        if not (z + 1 < shape[2] and voxel_grid[x, y, z + 1]):
            _add_face(cx, cy, cz, hp, 4, vertices, triangles)
        # Bottom (-Z)
        if not (z - 1 >= 0 and voxel_grid[x, y, z - 1]):
            _add_face(cx, cy, cz, hp, 5, vertices, triangles)

    return vertices, triangles

def _add_face(cx, cy, cz, hp, face_dir, vertices, triangles):
    """
    Adds two triangles for a specific face of a voxel.
    face_dir: 0-5 corresponding to face_corners in main function
    """
    corners = face_corners[face_dir]
    v_indices = []
    
    for dx, dy, dz in corners:
        vx = cx + dx * hp[0]
        vy = cy + dy * hp[1]
        vz = cz + dz * hp[2]
        v_indices.append(len(vertices))
        vertices.append((vx, vy, vz))
        
    # Add triangles (0,1,2) and (0,2,3)
    triangles.append((v_indices[0], v_indices[1], v_indices[2]))
    triangles.append((v_indices[0], v_indices[2], v_indices[3]))
```

## Subtopics

### [Range Grid Triangulation](7146-range-grid-triangulation.md)
Range Grid Triangulation converts a 2D range grid, where each cell points to a 3D vertex or is marked invalid, into a triangular mesh. It solves the problem of generating a surface from sparse or incomplete voxel data while minimizing sliver triangles by intelligently selecting diagonal split directions. It sets itself apart from [Naive Voxel Triangulation](14035-naive-voxel-triangulation.md) by explicitly handling invalid vertices and optimizing diagonal choice to reduce geometric artifacts.

### [Naive Voxel Triangulation](14035-naive-voxel-triangulation.md)
Naive Voxel Triangulation renders every voxel in a grid as a complete, closed cube by generating triangles for all six of its faces, regardless of visibility. It provides a straightforward baseline for converting discrete voxel grids into triangle meshes before applying occlusion culling optimizations [G].

## Operating characteristics
**Time Complexity:** Not given in the sources. The method processes only surface voxels, skipping interior ones [S2, unofficial], resulting in linear time complexity $O(V_s)$ relative to the number of surface voxels [G].
**Memory Complexity:** Not given in the sources. Storage scales with the number of generated triangles and vertices, requiring $O(V_s)$ space for the output mesh [S2, unofficial][G].
**Performance:** This method differs from standard marching cubes or surface extraction by explicitly generating cube faces per surface voxel rather than interpolating surfaces, preserving exact voxel volume at the cost of higher triangle count [S2, unofficial]. The resulting surface mesh is usually not satisfactory visually, since it remains "blocky" from the original Image Geometry [S4].
**Strengths:** Produces a watertight mesh with exact volume preservation [S2, unofficial]. No interpolation artifacts; preserves the blocky nature of the source data [S4].
**Limitations:** Requires careful handling of vertex merging to maintain watertightness [S2, unofficial]. Not suitable for smooth surface approximation [S4].
**When to use:** When exact volume representation is required, or when the source data is inherently blocky (e.g., voxel-based game assets, CT scans with high anisotropy where smoothing is undesirable) [S2, unofficial][S4].
**When not to use:** When a smooth, low-poly mesh is needed for rendering or animation without subsequent smoothing steps [S4].

## Background
The method originates from the need to convert discrete voxel data (often from medical imaging or 3D scanning) into triangle meshes for visualization and simulation [S1, unofficial][S2, unofficial][S4]. Libraries like MeshLib [S1, unofficial], Trimesh [S2, unofficial], and DREAM.3D [S4] have implemented variations of this approach. The specific issue of watertightness in voxel-to-mesh conversion was highlighted in community discussions regarding the Trimesh library, emphasizing the importance of disabling vertex merging to avoid topological errors [S2, unofficial]. GPU-based implementations using compute shaders have also been developed for real-time applications [S6, unofficial].

## Sources
[S1] How to create a 3D image with series of 2D Image, https://stackoverflow.com/questions/66699525/how-to-create-a-3d-image-with-series-of-2d-image, fetched 2026-10-26 (unofficial)
[S2] Voxel to Mesh Watertightness Question, https://github.com/mikedh/trimesh/issues/2165, fetched 2026-10-28 (unofficial)
[S3] How to Voxelize Meshes and Point Clouds in Python - Medium, https://medium.com/data-science/how-to-voxelize-meshes-and-point-clouds-in-python-ca94d403f81d, fetched 2026-10-28 (unofficial)
[S4] SurfaceMeshing - DREAM.3D, https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/, fetched 2026-10-30
[S5] How to convert voxel to mesh with MeshInspector, https://meshinspector.com/knowledge-base/voxel-ct/how-to-convert-voxel-to-mesh-with-meshinspector/, fetched 2026-10-30
[S6] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
