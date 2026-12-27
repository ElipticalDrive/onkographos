# Transvoxel Algorithm


## Overview
The Transvoxel Algorithm is a method for seamlessly stitching together neighboring triangle meshes generated from voxel data at differing resolutions so that level of detail (LOD) can be used with large voxel-based datasets such as volumetric terrain [S1, unofficial]. It distinguishes itself from standard LOD techniques by introducing transvoxels—specialized transition cells that bridge the geometric gap between adjacent resolution levels, preventing holes and surface discontinuities that typically occur when marching cubes is applied to voxels of varying sizes [S1, unofficial].

## How it works
The algorithm operates on voxel data organized into blocks, where each block maintains a consistent logical size but adapts its physical resolution based on its LOD level [S1, unofficial]. The core challenge is that adjacent blocks at different LODs have different voxel counts along shared boundaries, leading to mismatched vertex positions and gaps [S1, unofficial]. The method resolves this through three main components: Modified Marching Cubes, Surface Shifting, and Transvoxel generation [S1, unofficial].

### Inputs and Outputs
*   **Input:** A volumetric dataset defined by scalar field values (isovalues) at voxel corners [S1, unofficial]. The data is structured into blocks of $16 \times 16 \times 16$ logical voxels [S1, unofficial]. Each block has an associated LOD level $L$, where each LOD reduces the resolution of the volume by a factor of 2 in each dimension [S1, unofficial]. When changing LOD, the block resizes to contain $16 \times 16 \times 16$ voxels at the new resolution [S1, unofficial].
*   **Output:** A manifold triangle mesh representing the isosurface, with seamless transitions between blocks of different LODs [S1, unofficial].

### Data Structures
1.  **Voxel Block:** A 3D array of scalar values representing the volume data [S1, unofficial].
2.  **Transvoxel Cell:** A special cell used at LOD boundaries containing 13 points instead of the normal 8 [S1, unofficial]. It has 9 points on the face adjacent to the higher-resolution LOD and 4 points on the face adjacent to the lower-resolution LOD [S1, unofficial]. The 4 points on the lower-resolution face share the same isovalues as the 4 corners of the higher-resolution face [S1, unofficial].
3.  **Lookup Tables:** Precomputed tables for Modified Marching Cubes and Transvoxel configurations [S1, unofficial]. There are 512 possible configurations for a transvoxel [S1, unofficial].

### Parameters
*   **LOD Factor:** Each LOD level reduces the resolution of the volume by a factor of 2 in each dimension [S1, unofficial].
*   **Block Size:** $16 \times 16 \times 16$ logical voxels per block [S1, unofficial].
*   **Transvoxel Space Allocation:** The parameter defining how much of the original voxel space the transvoxel occupies [S1, unofficial]. Eric Lengyel recommends a value of $0.5$ to ensure normal shading and prevent harsh elevation changes [S1, unofficial].

### Numbered Steps

1.  **Block Organization:** Divide the voxel volume into $16 \times 16 \times 16$ blocks [S1, unofficial]. Assign an LOD level to each block based on distance from the viewer or other criteria [S1, unofficial].
2.  **Surface Shifting:** When generating vertices for a block at a lower resolution, the vertex positions along edges shared with a higher-resolution neighbor must be consistent [S1, unofficial]. For any vertex on the boundary of a lower-LOD block, do not use the interpolated position from the lower-resolution data alone [S1, unofficial]. Recursively sample the isovalues along that edge at the higher resolution to determine the precise vertex location [S1, unofficial]. This prevents the terrain from shifting vertically when LOD changes, which would otherwise cause objects resting on the terrain to appear to jump [S1, unofficial].
3.  **Transvoxel Identification:** Identify voxels that lie on the boundary between a higher-resolution block and a lower-resolution block [S1, unofficial]. Replace any voxel along the lower-resolution boundary with transvoxels [S1, unofficial]. The number of transvoxels required is $1 + N$, where $N$ is the number of sides of the voxel surrounded by higher-resolution LOD [S1, unofficial]. The original voxel space is split: the original voxel retains half its space in the dimension of the boundary, and the remaining half is filled by the transvoxel(s) [S1, unofficial].
4.  **Mesh Generation:** For standard voxels, use Modified Marching Cubes with Eric Lengyel’s specific lookup tables to fix topological inconsistencies and prevent holes [S1, unofficial]. For transvoxels, use the Transvoxel lookup tables [S1, unofficial]. The process is identical to Modified Marching Cubes: determine the configuration based on the 13 point isovalues, and retrieve the precomputed triangle vertices and connectivity [S1, unofficial].
5.  **Concavity Fixing:** After mesh generation, check for concavities at the transition boundaries [S1, unofficial]. Apply a linear transformation to the vertices at the transition boundary to smooth out concavities [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_transvoxel_mesh(blocks):
    """
    blocks: List of Block objects. Each block has:
        - lod_level: int
        - cells: 3D array of scalar values (size = 16^lod_level)
        - origin: 3D vector (world space origin)
        - size: 3D vector (physical dimensions)
    """
    mesh_triangles = []
    for block in blocks:
        neighbors = get_adjacent_blocks(block, blocks)
        res = len(block.cells)
        for x in range(res):
            for y in range(res):
                for z in range(res):
                    cell = block.cells[x, y, z]
                    if is_on_lod_boundary(x, y, z, block, neighbors):
                        transvoxel = create_transvoxel(cell, block, neighbors)
                        triangles = lookup_transvoxel_triangles(transvoxel.isovalues)
                        mesh_triangles.extend(triangles)
                    else:
                        vertices = compute_marching_cubes_vertices(cell, block)
                        apply_surface_shifting(vertices, block, neighbors)
                        triangles = lookup_marching_cubes_triangles(cell.isovalues)
                        mesh_triangles.extend(triangles)
    return mesh_triangles

def get_adjacent_blocks(block, blocks):
    """Returns a dict mapping direction vectors to neighbor blocks or None."""
    neighbors = {}
    for dx, dy, dz in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
        nx, ny, nz = block.origin[0] + dx * block.size[0], block.origin[1] + dy * block.size[1], block.origin[2] + dz * block.size[2]
        found = False
        for b in blocks:
            if b.origin[0] == nx and b.origin[1] == ny and b.origin[2] == nz:
                neighbors[(dx, dy, dz)] = b
                found = True
                break
        if not found:
            neighbors[(dx, dy, dz)] = None
    return neighbors

def is_on_lod_boundary(x, y, z, block, neighbors):
    """Returns True if the cell touches a neighbor with a different LOD level."""
    res = len(block.cells)
    if x == 0 and neighbors[(-1,0,0)] and neighbors[(-1,0,0)].lod_level != block.lod_level: return True
    if x == res-1 and neighbors[(1,0,0)] and neighbors[(1,0,0)].lod_level != block.lod_level: return True
    if y == 0 and neighbors[(0,-1,0)] and neighbors[(0,-1,0)].lod_level != block.lod_level: return True
    if y == res-1 and neighbors[(0,1,0)] and neighbors[(0,1,0)].lod_level != block.lod_level: return True
    if z == 0 and neighbors[(0,0,-1)] and neighbors[(0,0,-1)].lod_level != block.lod_level: return True
    if z == res-1 and neighbors[(0,0,1)] and neighbors[(0,0,1)].lod_level != block.lod_level: return True
    return False

def create_transvoxel(cell, block, neighbors):
    """Creates a 13-point transvoxel structure."""
    high_res_sides = 0
    for dir, nb in neighbors.items():
        if nb and nb.lod_level > block.lod_level:
            high_res_sides += 1
    isovalues = [0.0] * 13
    isovalues[0:9] = sample_face_isovalues(cell, block, neighbors)
    isovalues[9:13] = isovalues[0:4]
    return {
        'isovalues': isovalues,
        'num_high_res_sides': high_res_sides,
        'geometry': compute_transvoxel_geometry(block, high_res_sides)
    }

def sample_face_isovalues(cell, block, neighbors):
    """Samples 9 points on the higher-resolution face using standard linear interpolation [G]."""
    # Returns list of 9 scalar values interpolated from the higher-resolution neighbor
    return [0.0] * 9

def compute_transvoxel_geometry(block, num_high_res_sides):
    """Computes vertex positions for the 13-point transvoxel [G]."""
    # Allocates space: original voxel keeps half, transvoxel takes half based on 0.5 parameter
    return [(0.0, 0.0, 0.0)] * 13

def apply_surface_shifting(vertices, block, neighbors):
    """Adjusts boundary vertices by sampling higher-resolution edges [G]."""
    for i, v in enumerate(vertices):
        if v.is_on_boundary:
            precise_val = sample_high_res_edge(v.edge, block, neighbors)
            v.position = interpolate_edge_position(v.edge, precise_val)

def sample_high_res_edge(edge, block, neighbors):
    """Samples isovalues along the edge in the higher-resolution neighbor [G]."""
    return 0.0

def interpolate_edge_position(edge, isovalue):
    """Standard linear interpolation along an edge given an isovalue [G]."""
    return (0.0, 0.0, 0.0)

def lookup_transvoxel_triangles(isovalues):
    """Returns triangles from transvoxel lookup table based on 13-point configuration [G]."""
    return []

def lookup_marching_cubes_triangles(isovalues):
    """Returns triangles from Modified Marching Cubes lookup table [G]."""
    return []

def compute_marching_cubes_vertices(cell, block):
    """Computes initial vertex positions for a standard voxel cell [G]."""
    return []
```

### Edge Cases and Pitfalls
*   **Concavities:** Concavities can appear at the transition boundary where transvoxels are created [S1, unofficial]. A linear transformation is recommended to fix this, but it may be difficult to implement correctly [S1, unofficial].
*   **Precision:** Surface shifting is critical to prevent terrain shift artifacts [S1, unofficial]. Without it, objects on the terrain may appear to jump when the viewer moves across LOD boundaries [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Real-time rendering of large voxel-based terrain with multiple LOD levels and thousands of trees has been demonstrated [S1, unofficial].
*   **Strengths:** Seamless LOD transitions without holes; supports destructible terrain; real-time performance [S1, unofficial].
*   **Limitations:** Concavity artifacts may require additional post-processing; requires precomputed lookup tables [S1, unofficial].
*   **When to use:** Volumetric terrain rendering where LOD is essential for performance and seamless transitions are required [S1, unofficial].
*   **When not to use:** Non-voxel data; cases where LOD jumps are large; when concavity artifacts cannot be tolerated and post-processing is not feasible [S1, unofficial].

## Background
The Transvoxel Algorithm was invented by Eric Lengyel in 2009 and published in 2010 [S1, unofficial]. It was developed to enable Level of Detail rendering for large voxel-based datasets, such as volumetric terrain in video games [S1, unofficial]. The algorithm is implemented in Lengyel's C4 Engine, which demonstrates real-time rendering of large voxel terrains with multiple LOD levels [S1, unofficial].

## Sources
[S1] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)
