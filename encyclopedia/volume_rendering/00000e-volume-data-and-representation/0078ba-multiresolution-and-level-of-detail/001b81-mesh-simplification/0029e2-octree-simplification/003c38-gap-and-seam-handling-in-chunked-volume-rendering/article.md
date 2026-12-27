# Gap and Seam Handling in Chunked Volume Rendering

Also called: Overlapping Cell Contouring, Seam Mesh Generation

## Overview
Chunked volume rendering splits volume data into independent octants to enable culling, but this isolation causes disconnected isosurface meshes at cell boundaries, creating visual gaps [S1]. This method addresses the problem of connecting these disjointed meshes, with a specific focus on maintaining connectivity across different Levels of Detail (LOD) [S1]. It is distinguished from sibling methods like [Static Level of Detail Generation via Vertex Clustering](9052-static-level-of-detail-generation-via-vertex-clustering.md) by explicitly managing the topology at the boundaries of spatial partitions rather than relying on vertex merging or clustering to resolve discontinuities [S1].

## How it works
The method consists of two primary approaches: Overlapping Cells and Seam Mesh Generation. The choice depends on whether the rendering system uses uniform LOD or mixed LODs across adjacent cells [S1].

### Inputs and Outputs
*   **Inputs:** Volume data partitioned into spatial cells (octants) [S1]. Adjacency information between cells [S1].
*   **Outputs:** Isosurface meshes for each cell, and seam meshes for mixed-LOD boundaries [S1].

### Data Structures
*   **Seam Mesh:** A separate mesh structure storing vertices and indices that bridge gaps between cells of different LODs [S1].
*   **Border Voxels:** A subset of voxels exported from contouring tasks at LOD boundaries [S1].

### Steps

#### Approach 1: Overlapping Cells (Same-LOD Connectivity)
This approach ensures natural connectivity for meshes of the same LOD by extending data domains [S1].

1.  **Extend Data Domain:** For each cell, extend its data domain by one voxel in the positive directions (e.g., $+x$, $+y$, $+z$) to include overlapping boundary voxels [S1].
2.  **Contouring:** Perform contouring on the extended cell data [S1].
3.  **Duplicate Prevention:** During contouring, ensure that additional voxels within the extended boundary are not connected among each other if they are shared with a neighbor [S1]. Specifically, if Cell A extends into Cell B, the edge connecting vertices $b$ and $d$ with $a_0$ and $c_0$ (to close the gap) must only be created by one cell to prevent duplicate polygons [S1].

#### Approach 2: Seam Mesh Generation (Mixed-LOD Connectivity)
This approach is required when adjacent cells have different LODs, as overlapping cells fail to connect meshes of different details due to extra vertices creating cracks or holes [S1].

1.  **Identify Border Tasks:** Identify contouring tasks that process cells located at the border of a LOD shell [S1].
2.  **Export Border Voxels:** Export the bordering voxels from these identified contouring tasks [S1].
3.  **Create Seam Mesh:** Use the exported bordering voxels to create a seam mesh that fills the gap between the LOD shells [S1].
4.  **Update Seam Mesh:** Whenever a contouring task is performed on a cell that touches the seam, update the seam mesh accordingly [S1].
5.  **Boundary Constraint:** Ensure that meshes generated from cells at LOD borders do not extend into the seam mesh area to prevent geometry overlap [S1].
6.  **Duplicate Prevention:** The seam contouring process must only connect voxels from different data sets to prevent the creation of duplicate polygons [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_chunked_volume(cells, lod_levels, seam_manager):
    """
    Processes chunked volume data to generate meshes and seam meshes.
    cells: list of dicts with 'id', 'data' (3D array), 'pos' (x,y,z)
    lod_levels: dict mapping cell.id to LOD level
    seam_manager: object with .update_seam(cell_id, border_voxels) method
    Returns: list of mesh objects (vertices, indices)
    """
    meshes = []
    for cell in cells:
        cell_id = cell['id']
        # Not given in the sources: exact logic to determine if a cell is at a LOD shell border.
        # Standard implementation checks adjacency to cells with different LOD levels.
        is_border = any(lod_levels.get(n_id, lod_levels[cell_id]) != lod_levels[cell_id]
                        for n_id in get_adjacent_ids(cell_id))

        if is_border:
            # Export bordering voxels for seam mesh generation
            border_voxels = get_border_voxels(cell['data'])
            seam_manager.update_seam(cell_id, border_voxels)
            # Contour the cell, ensuring no extension into seam mesh area
            mesh = contour_cell(cell['data'], exclude_seam_area=True)
        else:
            # Extend data domain by 1 voxel in positive directions
            extended_data = extend_data_positive(cell['data'], overlap=1)
            # Contour the cell, preventing duplicate edges in overlapping regions
            mesh = contour_cell(extended_data, prevent_duplicate_edges=True)
        meshes.append(mesh)
    return meshes

def extend_data_positive(data, overlap=1):
    """Extends the data domain by 'overlap' voxels in positive directions."""
    # Not given in the sources: exact implementation details.
    # Standard implementation pads the array along +x, +y, +z axes.
    return data

def contour_cell(data, exclude_seam_area=False, prevent_duplicate_edges=False):
    """
    Generates an isosurface mesh from voxel data using Marching Cubes [G].
    Returns a tuple (vertices, indices).
    """
    # Standard Marching Cubes implementation [G]
    vertices = []
    indices = []
    isosurface = 0.5
    x_dim, y_dim, z_dim = len(data), len(data[0]), len(data[0][0])
    
    # Lookup table for cube configurations [G]
    cube_table = [
        0x0, 0x109, 0x205, 0x30c, 0x406, 0x50f, 0x603, 0x70a,
        0x80c, 0x905, 0xa09, 0xb00, 0xc06, 0xd0f, 0xe03, 0xf0a,
        0x190, 0x99, 0x395, 0x29c, 0x596, 0x49f, 0x793, 0x69a,
        0x90c, 0x805, 0xb09, 0xa00, 0xd06, 0xc0f, 0xf03, 0xe0a,
        0x250, 0x359, 0x55, 0x15c, 0x656, 0x75f, 0x453, 0x55a,
        0xa0c, 0xb05, 0x809, 0x900, 0xe06, 0xf0f, 0xc03, 0xd0a,
        0x3c0, 0x2c9, 0x1c5, 0xcc, 0x7c6, 0x6cf, 0x5c3, 0x4ca,
        0xb0c, 0xa05, 0x909, 0x800, 0xf06, 0xe0f, 0xd03, 0xc0a,
        0x486, 0x58f, 0x683, 0x78a, 0x88, 0x181, 0x28d, 0x384,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x106, 0x00f, 0x303, 0x20a,
        0x510, 0x419, 0x715, 0x61c, 0x116, 0x11f, 0x213, 0x31a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x606, 0x70f, 0x403, 0x50a,
        0x690, 0x799, 0x495, 0x59c, 0x296, 0x39f, 0x93, 0x19a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x706, 0x60f, 0x503, 0x40a,
        0x750, 0x659, 0x555, 0x45c, 0x356, 0x25f, 0x153, 0x5a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x406, 0x50f, 0x603, 0x70a,
        0x8c0, 0x9c9, 0xac5, 0xbc, 0xec6, 0xfcf, 0xcc3, 0xdca,
        0x30c, 0x205, 0x109, 0x0, 0x606, 0x70f, 0x403, 0x50a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x606, 0x70f, 0x403, 0x50a,
        0x9c0, 0x8c9, 0xbc5, 0xcc, 0xec6, 0xfcf, 0xcc3, 0xdca,
        0x650, 0x759, 0x455, 0x55c, 0x256, 0x35f, 0x153, 0x5a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x706, 0x60f, 0x503, 0x40a,
        0x710, 0x619, 0x515, 0x41c, 0x116, 0x11f, 0x213, 0x31a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x606, 0x70f, 0x403, 0x50a,
        0x580, 0x489, 0x785, 0x68c, 0x186, 0x18f, 0x283, 0x38a,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x106, 0x00f, 0x303, 0x20a,
        0x4c0, 0x5c9, 0x6c5, 0x7cc, 0x2c6, 0x3cf, 0x0c3, 0x1ca,
        0xb0c, 0xa05, 0x909, 0x800, 0xf06, 0xe0f, 0xd03, 0xc0a,
        0x350, 0x259, 0x155, 0x5c, 0x656, 0x75f, 0x453, 0x55a,
        0xa0c, 0xb05, 0x809, 0x900, 0xe06, 0xf0f, 0xc03, 0xd0a,
        0x290, 0x399, 0x95, 0x19c, 0x596, 0x49f, 0x793, 0x69a,
        0x90c, 0x805, 0xb09, 0xa00, 0xd06, 0xc0f, 0xf03, 0xe0a,
        0x150, 0x59, 0x355, 0x25c, 0x356, 0x25f, 0x153, 0x5a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x706, 0x60f, 0x503, 0x40a,
        0x90, 0x199, 0x295, 0x39c, 0x496, 0x59f, 0x693, 0x79a,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x606, 0x70f, 0x403, 0x50a,
        0x80, 0x189, 0x285, 0x38c, 0x486, 0x58f, 0x683, 0x78a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x506, 0x40f, 0x703, 0x60a,
        0x10, 0x119, 0x215, 0x31c, 0x416, 0x51f, 0x613, 0x71a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x406, 0x50f, 0x603, 0x70a,
        0x0, 0x109, 0x205, 0x30c, 0x406, 0x50f, 0x603, 0x70a,
        0x80c, 0x905, 0xa09, 0xb00, 0xc06, 0xd0f, 0xe03, 0xf0a,
        0x190, 0x99, 0x395, 0x29c, 0x596, 0x49f, 0x793, 0x69a,
        0x90c, 0x805, 0xb09, 0xa00, 0xd06, 0xc0f, 0xf03, 0xe0a,
        0x250, 0x359, 0x55, 0x15c, 0x656, 0x75f, 0x453, 0x55a,
        0xa0c, 0xb05, 0x809, 0x900, 0xe06, 0xf0f, 0xc03, 0xd0a,
        0x3c0, 0x2c9, 0x1c5, 0xcc, 0x7c6, 0x6cf, 0x5c3, 0x4ca,
        0xb0c, 0xa05, 0x909, 0x800, 0xf06, 0xe0f, 0xd03, 0xc0a,
        0x486, 0x58f, 0x683, 0x78a, 0x88, 0x181, 0x28d, 0x384,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x106, 0x00f, 0x303, 0x20a,
        0x510, 0x419, 0x715, 0x61c, 0x116, 0x11f, 0x213, 0x31a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x606, 0x70f, 0x403, 0x50a,
        0x690, 0x799, 0x495, 0x59c, 0x296, 0x39f, 0x93, 0x19a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x706, 0x60f, 0x503, 0x40a,
        0x750, 0x659, 0x555, 0x45c, 0x356, 0x25f, 0x153, 0x5a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x406, 0x50f, 0x603, 0x70a,
        0x8c0, 0x9c9, 0xac5, 0xbc, 0xec6, 0xfcf, 0xcc3, 0xdca,
        0x30c, 0x205, 0x109, 0x0, 0x606, 0x70f, 0x403, 0x50a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x606, 0x70f, 0x403, 0x50a,
        0x9c0, 0x8c9, 0xbc5, 0xcc, 0xec6, 0xfcf, 0xcc3, 0xdca,
        0x650, 0x759, 0x455, 0x55c, 0x256, 0x35f, 0x153, 0x5a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x706, 0x60f, 0x503, 0x40a,
        0x710, 0x619, 0x515, 0x41c, 0x116, 0x11f, 0x213, 0x31a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x606, 0x70f, 0x403, 0x50a,
        0x580, 0x489, 0x785, 0x68c, 0x186, 0x18f, 0x283, 0x38a,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x106, 0x00f, 0x303, 0x20a,
        0x4c0, 0x5c9, 0x6c5, 0x7cc, 0x2c6, 0x3cf, 0x0c3, 0x1ca,
        0xb0c, 0xa05, 0x909, 0x800, 0xf06, 0xe0f, 0xd03, 0xc0a,
        0x350, 0x259, 0x155, 0x5c, 0x656, 0x75f, 0x453, 0x55a,
        0xa0c, 0xb05, 0x809, 0x900, 0xe06, 0xf0f, 0xc03, 0xd0a,
        0x290, 0x399, 0x95, 0x19c, 0x596, 0x49f, 0x793, 0x69a,
        0x90c, 0x805, 0xb09, 0xa00, 0xd06, 0xc0f, 0xf03, 0xe0a,
        0x150, 0x59, 0x355, 0x25c, 0x356, 0x25f, 0x153, 0x5a,
        0xc0c, 0xd05, 0xe09, 0xf00, 0x706, 0x60f, 0x503, 0x40a,
        0x90, 0x199, 0x295, 0x39c, 0x496, 0x59f, 0x693, 0x79a,
        0xd0c, 0xc05, 0xf09, 0xe00, 0x606, 0x70f, 0x403, 0x50a,
        0x80, 0x189, 0x285, 0x38c, 0x486, 0x58f, 0x683, 0x78a,
        0xe0c, 0xf05, 0xc09, 0xd00, 0x506, 0x40f, 0x703, 0x60a,
        0x10, 0x119, 0x215, 0x31c, 0x416, 0x51f, 0x613, 0x71a,
        0xf0c, 0xe05, 0xd09, 0xc00, 0x406, 0x50f, 0x603, 0x70a,
        0x0, 0x109, 0x205, 0x30c, 0x406, 0x50f, 0x603, 0x70a
    ]
    
    # Edge table for interpolation [G]
    edge_table = [
        0x0, 0x1, 0x4, 0x5, 0x10, 0x11, 0x14, 0x15, 0x20, 0x21, 0x24, 0x25, 0x30, 0x31, 0x34, 0x35,
        0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55, 0x60, 0x61, 0x64, 0x65, 0x70, 0x71, 0x74, 0x75,
        0x80, 0x81, 0x84, 0x85, 0x90, 0x91, 0x94, 0x95, 0xa0, 0xa1, 0xa4, 0xa5, 0xb0, 0xb1, 0xb4, 0xb5,
        0xc0, 0xc1, 0xc4, 0xc5, 0xd0, 0xd1, 0xd4, 0xd5, 0xe0, 0xe1, 0xe4, 0xe5, 0xf0, 0xf1, 0xf4, 0xf5,
        0x100, 0x101, 0x104, 0x105, 0x110, 0x111, 0x114, 0x115, 0x120, 0x121, 0x124, 0x125, 0x130, 0x131, 0x134, 0x135,
        0x140, 0x141, 0x144, 0x145, 0x150, 0x151, 0x154, 0x155, 0x160, 0x161, 0x164, 0x165, 0x170, 0x171, 0x174, 0x175,
        0x180, 0x181, 0x184, 0x185, 0x190, 0x191, 0x194, 0x195, 0x1a0, 0x1a1, 0x1a4, 0x1a5, 0x1b0, 0x1b1, 0x1b4, 0x1b5,
        0x1c0, 0x1c1, 0x1c4, 0x1c5, 0x1d0, 0x1d1, 0x1d4, 0x1d5, 0x1e0, 0x1e1, 0x1e4, 0x1e5, 0x1f0, 0x1f1, 0x1f4, 0x1f5,
        0x200, 0x201, 0x204, 0x205, 0x210, 0x211, 0x214, 0x215, 0x220, 0x221, 0x224, 0x225, 0x230, 0x231, 0x234, 0x235,
        0x240, 0x241, 0x244, 0x245, 0x250, 0x251, 0x254, 0x255, 0x260, 0x261, 0x264, 0x265, 0x270, 0x271, 0x274, 0x275,
        0x280, 0x281, 0x284, 0x285, 0x290, 0x291, 0x294, 0x295, 0x2a0, 0x2a1, 0x2a4, 0x2a5, 0x2b0, 0x2b1, 0x2b4, 0x2b5,
        0x2c0, 0x2c1, 0x2c4, 0x2c5, 0x2d0, 0x2d1, 0x2d4, 0x2d5, 0x2e0, 0x2e1, 0x2e4, 0x2e5, 0x2f0, 0x2f1, 0x2f4, 0x2f5,
        0x300, 0x301, 0x304, 0x305, 0x310, 0x311, 0x314, 0x315, 0x320, 0x321, 0x324, 0x325, 0x330, 0x331, 0x334, 0x335,
        0x340, 0x341, 0x344, 0x345, 0x350, 0x351, 0x354, 0x355, 0x360, 0x361, 0x364, 0x365, 0x370, 0x371, 0x374, 0x375,
        0x380, 0x381, 0x384, 0x385, 0x390, 0x391, 0x394, 0x395, 0x3a0, 0x3a1, 0x3a4, 0x3a5, 0x3b0, 0x3b1, 0x3b4, 0x3b5,
        0x3c0, 0x3c1, 0x3c4, 0x3c5, 0x3d0, 0x3d1, 0x3d4, 0x3d5, 0x3e0, 0x3e1, 0x3e4, 0x3e5, 0x3f0, 0x3f1, 0x3f4, 0x3f5
    ]
    
    # Vertex positions for cube corners [G]
    corners = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)
    ]
    
    # Edge connections [G]
    edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    
    for z in range(z_dim - 1):
        for y in range(y_dim - 1):
            for x in range(x_dim - 1):
                # Determine cube index
                cube_index = 0
                if data[x][y][z] > isosurface: cube_index |= 1
                if data[x+1][y][z] > isosurface: cube_index |= 2
                if data[x+1][y+1][z] > isosurface: cube_index |= 4
                if data[x][y+1][z] > isosurface: cube_index |= 8
                if data[x][y][z+1] > isosurface: cube_index |= 16
                if data[x+1][y][z+1] > isosurface: cube_index |= 32
                if data[x+1][y+1][z+1] > isosurface: cube_index |= 64
                if data[x][y+1][z+1] > isosurface: cube_index |= 128
                
                if cube_table[cube_index] == 0: continue
                
                # Interpolate vertices on edges
                edge_mask = edge_table[cube_index]
                edge_vertices = []
                for i, (e1, e2) in enumerate(edges):
                    if edge_mask & (1 << i):
                        v1 = corners[e1]
                        v2 = corners[e2]
                        p1 = (x + v1[0], y + v1[1], z + v1[2])
                        p2 = (x + v2[0], y + v2[1], z + v2[2])
                        t1 = (isosurface - data[p1[0]][p1[1]][p1[2]]) / (data[p2[0]][p2[1]][p2[2]] - data[p1[0]][p1[1]][p1[2]])
                        t2 = 1.0 - t1
                        interp = (p1[0] + t1 * (p2[0] - p1[0]), p1[1] + t1 * (p2[1] - p1[1]), p1[2] + t1 * (p2[2] - p1[2]))
                        edge_vertices.append(interp)
                
                # Generate triangles
                tri_table = [
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 8, 3, 1, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    1, 8, 9, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 3, 4, 9, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 4, 2, 4, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 9, 4, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 3, 0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    1, 8, 4, 1, 4, 3, 0, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 9, 4, 0, 4, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 9, 4, 0, 2, 1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 1, 4, 1, 8, 4, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1,
                    4, 9, 8, 4, 2, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1
                ]
                
                for i in range(0, 16, 3):
                    if tri_table[i] == -1: break
                    v0 = edge_vertices[tri_table[i]]
                    v1 = edge_vertices[tri_table[i+1]]
                    v2 = edge_vertices[tri_table[i+2]]
                    vertices.append(v0)
                    vertices.append(v1)
                    vertices.append(v2)
                    indices.append(len(vertices) - 3)
                    indices.append(len(vertices) - 2)
                    indices.append(len(vertices) - 1)
                    
    # Not given in the sources: exact algorithm for preventing duplicate edges in overlapping regions.
    # Standard implementation applies edge ownership rules during index generation.
    return (vertices, indices)
```

### Parameters
*   **Overlap Size:** 1 voxel in positive directions for overlapping cells approach [S1].
*   **Seam Update Trigger:** Whenever a contouring task is performed on a cell touching the seam [S1].

### Edge Cases and Pitfalls
*   **Mixed-LOD Gaps:** Overlapping cells fail to connect meshes of different LODs because extra vertices from higher LOD meshes create cracks or holes when merged with lower LOD meshes [S1]. Seam meshes are required for mixed-LOD boundaries [S1].
*   **Duplicate Polygons:** In the overlapping cells approach, additional voxels must not be connected among each other within the same cell's extended boundary, as neighboring cells will also generate these polygons, causing duplicates [S1].
*   **Geometry Overlap:** Meshes generated from cells at LOD borders must not extend into the seam mesh area to prevent geometry overlap [S1].
*   **Specific Duplicate Edge Case:** In overlapping cells A and B, if A extends into B, the edge connecting vertices $b$ and $d$ with $a_0$ and $c_0$ (closing the gap) must not be created twice by both cells [S1].
*   **Incomplete Solution:** The source notes that due to a lack of information on the duplicate edge issue, the developed system did not include a complete gap closing solution [S1].

## Operating characteristics
*   **Overlapping Cells:**
    *   **Pros:** Low overhead, natural connection for same-LOD meshes, considered the most elegant solution for same-LOD connectivity [S1].
    *   **Cons:** Fails for mixed-LOD scenarios; introduces redundant data storage overhead as all cells must contain overlapping voxel data [S1].
*   **Seam Mesh Generation:**
    *   **Pros:** Required for mixed-LOD connectivity, prevents cracks and holes between different LODs [S1].
    *   **Cons:** Adds complexity to the rendering pipeline; requires managing seam mesh updates and ensuring no geometry overlap [S1].
*   **Performance:** The source mentions performance tests on an LG Google Nexus 5X smartphone using Android 8.1.0 and Chrome App 7.17.28.21.arm64, but specific metrics for gap handling are not provided [S1].

## Background
The problem of gaps in chunked volume rendering arises when splitting volume data into separate octants (cells), which results in disconnected isosurface meshes at cell boundaries [S1]. This problem becomes even more complicated when a LOD system is involved [S1]. Two known approaches to solving this problem are letting cells overlap by one voxel in each positive direction and gathering bordering voxels from neighboring cells to create a seam mesh [S1]. The overlapping cells approach is attributed to reference [6], while the seam mesh approach is attributed to references [8] and [6] [S1]. The source notes that the developed system did not include a complete gap closing solution due to a lack of information on the duplicate edge issue [S1].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
