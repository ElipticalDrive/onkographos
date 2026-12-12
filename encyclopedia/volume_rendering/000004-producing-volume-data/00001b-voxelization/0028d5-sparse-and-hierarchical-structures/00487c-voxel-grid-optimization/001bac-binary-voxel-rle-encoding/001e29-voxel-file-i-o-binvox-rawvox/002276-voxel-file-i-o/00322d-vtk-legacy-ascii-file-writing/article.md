# VTK Legacy ASCII File Writing

Also called: VTK ASCII UNSTRUCTURED_GRID Export

## Overview
Exports voxel data to a legacy VTK ASCII `UNSTRUCTURED_GRID` file using hexahedral cells and multiple scalar fields [S1, unofficial]. It differs from binary variants by encoding all data as human-readable text, prioritizing portability and debuggability over file size and parsing speed [S1, unofficial].

## How it works
**Inputs:** A voxel dataset containing `box_min` (3D vector), `box_max` (3D vector), `cell_count` (integer), and scalar fields: `void_ratio` (double), `void_ratio_smoothed` (double), `particle_count` (int), `solid_volume` (double), and `measurement_volume` (double) [S1, unofficial].
**Outputs:** A `.vtk` file in legacy ASCII format [S1, unofficial].

**Data Structures:**
The file represents the volume as an `UNSTRUCTURED_GRID` [S1, unofficial].
*   **POINTS:** A list of $N \times 8$ vertices, where $N$ is `cell_count`. Each vertex is a 3D coordinate $(x, y, z)$ stored as `float` [S1, unofficial].
*   **CELLS:** A list of connectivity arrays. Each cell is defined by 8 vertex indices [S1, unofficial].
*   **CELL_TYPES:** A list of integers indicating cell type. Value `11` corresponds to `VTK_HEXAHEDRON` [S1, unofficial].
*   **CELL_DATA:** Scalar fields associated with each cell [S1, unofficial].

**Steps:**
1.  **Write Header:** Output the string `# vtk DataFile Version 2.0` followed by a title line and `ASCII` [S1, unofficial].
2.  **Write Dataset Type:** Output `DATASET UNSTRUCTURED_GRID` [S1, unofficial].
3.  **Write POINTS:**
    *   Calculate `point_count = cell_count * 8` [S1, unofficial].
    *   Output `POINTS {point_count} float` [S1, unofficial].
    *   For each cell index $i$ from $0$ to `cell_count` - 1:
        *   Compute the 8 corner vertices of the hexahedron defined by `box_min` and `box_max` using local index $j \in [0, 7]$ [S1, unofficial].
        *   Output each coordinate formatted as `{:.17g}` to ensure double precision is preserved in ASCII [S1, unofficial].
4.  **Write CELLS:**
    *   Output `CELLS {cell_count} {cell_count * 9}` [S1, unofficial]. The size is `cell_count * 9` because each cell entry consists of 1 (vertex count) + 8 (indices) integers [S1, unofficial].
    *   For each cell index $i$ from $0$ to `cell_count` - 1:
        *   Calculate `start = i * 8` [S1, unofficial].
        *   Output `8 {start} {start+1} ... {start+7}` [S1, unofficial].
5.  **Write CELL_TYPES:**
    *   Output `CELL_TYPES {cell_count}` [S1, unofficial].
    *   For each cell, output `11` (the VTK type ID for hexahedron) [S1, unofficial].
6.  **Write CELL_DATA:**
    *   Output `CELL_DATA {cell_count}` [S1, unofficial].
    *   For each scalar field (e.g., `void_ratio`):
        *   Output `SCALARS {name} {type} 1` [S1, unofficial].
        *   Output `LOOKUP_TABLE default` [S1, unofficial].
        *   Output the field values, one per line [S1, unofficial].
    *   Repeat for all fields: `void_ratio`, `void_ratio_smoothed`, `particle_count`, `solid_volume`, `measurement_volume` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def write_vtk_legacy_ascii(output_path, box_min, box_max, cell_count, fields):
    """
    Write voxel data to VTK Legacy ASCII UNSTRUCTURED_GRID.
    
    Args:
        output_path: str, path to the output .vtk file
        box_min: tuple/list of 3 floats, [xmin, ymin, zmin]
        box_max: tuple/list of 3 floats, [xmax, ymax, zmax]
        cell_count: int, number of voxels
        fields: dict, mapping field_name (str) to list of values (float/int)
    """
    point_count = cell_count * 8
    
    def get_cell_corners(bmin, bmax):
        xmin, ymin, zmin = bmin
        xmax, ymax, zmax = bmax
        return [
            (xmin, ymin, zmin), (xmax, ymin, zmin),
            (xmin, ymax, zmin), (xmax, ymax, zmin),
            (xmin, ymin, zmax), (xmax, ymin, zmax),
            (xmin, ymax, zmax), (xmax, ymax, zmax)
        ]

    with open(output_path, 'w') as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("Voxel Data Export\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        
        f.write(f"POINTS {point_count} float\n")
        corners = get_cell_corners(box_min, box_max)
        
        for _ in range(cell_count):
            for corner in corners:
                f.write(f"{corner[0]:.17g} {corner[1]:.17g} {corner[2]:.17g}\n")
        
        f.write(f"CELLS {cell_count} {cell_count * 9}\n")
        for i in range(cell_count):
            start_index = i * 8
            indices = [str(start_index + j) for j in range(8)]
            f.write(f"8 {' '.join(indices)}\n")
            
        f.write(f"CELL_TYPES {cell_count}\n")
        for _ in range(cell_count):
            f.write("11\n")
            
        f.write(f"CELL_DATA {cell_count}\n")
        
        for field_name, values in fields.items():
            dtype = "double" if isinstance(values[0], float) else "int"
            f.write(f"SCALARS {field_name} {dtype} 1\n")
            f.write("LOOKUP_TABLE default\n")
            for val in values:
                f.write(f"{val}\n")
```

**Parameters:**
*   `point_count`: Total number of vertices, equal to `cell_count * 8` [S1, unofficial].
*   `cell_count`: Number of voxels/cells [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Coordinates must be written with sufficient precision (e.g., `{:.17g}`) to avoid rounding errors when reading back, as VTK ASCII parsing can be sensitive to float representation [S1, unofficial].
*   **Cell Bounds:** The provided implementation assumes all cells share the same `box_min` and `box_max` [S1, unofficial]. If cells have individual bounds, the `POINTS` section must be generated dynamically per cell, increasing complexity [S1, unofficial].

## Subtopics

### [VTK Legacy Binary File Writing](16669-vtk-legacy-binary-file-writing.md)
Exports a 3D volume to a portable `.vtr` file using inline binary data mode (base64-encoded inside element content) to avoid VTK appended data parsing issues in older readers like ParaView 5.9.1. It builds on [VTK Legacy ASCII File Writing](6698-vtk-legacy-ascii-file-writing.md) by switching from ASCII to binary encoding for efficiency and compatibility.

### VoxelGrid Serialization (Grasshopper)
Removes the `PersistentData` chunk from the writer [S2, unofficial]. Writes the count of grids as an Int32 under the key `GridCount` [S2, unofficial]. Iterates through all persistent data branches and each voxel grid in the current branch [S2, unofficial]. Creates a new chunk named `Grid` with an index counter [S2, unofficial]. Converts the voxel grid to bytes, compresses the bytes, converts to a hex string, and writes to the `Data` field [S2, unofficial]. Writes the `GH_Path` of the data to the `Path` field [S2, unofficial]. The reader reads the grid count, iterates from 0 to count, finds the `Grid` chunk with the current index, reads the hex string and path string, reconstructs the `GH_Path`, converts the hex string to a byte array, decompresses, and converts back to a `VoxelGrid` [S2, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources. [G] Sequential I/O implies $O(N)$ time and memory relative to cell count.

## Background
The VTK Legacy format is a long-standing standard for exchanging unstructured grid data in the Visualization Toolkit (VTK) ecosystem [S1, unofficial]. The ASCII variant is particularly useful for its readability and ease of manual editing [S1, unofficial].

## Sources
[S1] SammySuliman/point-cloud-voxelization, https://github.com/SammySuliman/point-cloud-voxelization, fetched 2026-10-27 (unofficial)
[S2] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
