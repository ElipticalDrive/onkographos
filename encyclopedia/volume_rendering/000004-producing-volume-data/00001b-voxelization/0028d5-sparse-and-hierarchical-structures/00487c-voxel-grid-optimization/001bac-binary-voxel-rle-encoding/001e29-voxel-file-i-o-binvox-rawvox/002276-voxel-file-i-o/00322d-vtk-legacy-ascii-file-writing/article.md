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
        *   Compute the 8 corner vertices of the hexahedron defined by `box_min` and `box_max`. The local index $j \in [0, 7]$ maps to the corners:
            *   $j=0: (x_{min}, y_{min}, z_{min})$
            *   $j=1: (x_{max}, y_{min}, z_{min})$
            *   $j=2: (x_{min}, y_{max}, z_{min})$
            *   $j=3: (x_{max}, y_{max}, z_{min})$
            *   $j=4: (x_{min}, y_{min}, z_{max})$
            *   $j=5: (x_{max}, y_{min}, z_{max})$
            *   $j=6: (x_{min}, y_{max}, z_{max})$
            *   $j=7: (x_{max}, y_{max}, z_{max})$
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
        *   Output `SCALARS {name} double 1` [S1, unofficial].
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
    
    # Helper to generate 8 corner points for a single cell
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
        # 1. Header
        f.write("# vtk DataFile Version 2.0\n")
        f.write("Voxel Data Export\n")
        f.write("ASCII\n")
        
        # 2. Dataset Type
        f.write("DATASET UNSTRUCTURED_GRID\n")
        
        # 3. POINTS
        f.write(f"POINTS {point_count} float\n")
        # Pre-calculate corners for all cells? No, all cells share the same box_min/box_max in this specific export method [S1, unofficial]
        # Note: If cells have different bounds, this logic needs adjustment. The source implies a single bounding box for the export [S1, unofficial].
        corners = get_cell_corners(box_min, box_max)
        
        for i in range(cell_count):
            for corner in corners:
                # Format with high precision to preserve float/double accuracy
                f.write(f"{corner[0]:.17g} {corner[1]:.17g} {corner[2]:.17g}\n")
        
        # 4. CELLS
        # Each cell has 8 vertices. The array stores: 8, v0, v1, ..., v7
        # Total integers = cell_count * 9
        f.write(f"CELLS {cell_count} {cell_count * 9}\n")
        for i in range(cell_count):
            start_index = i * 8
            # Write 8 followed by the 8 vertex indices
            indices = [str(start_index + j) for j in range(8)]
            f.write(f"8 {' '.join(indices)}\n")
            
        # 5. CELL_TYPES
        # 11 is VTK_HEXAHEDRON
        f.write(f"CELL_TYPES {cell_count}\n")
        for i in range(cell_count):
            f.write("11\n")
            
        # 6. CELL_DATA
        f.write(f"CELL_DATA {cell_count}\n")
        
        for field_name, values in fields.items():
            # Determine data type based on values
            if isinstance(values[0], float):
                dtype = "double"
            else:
                dtype = "int"
                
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
*   **Memory:** For large volumes, the ASCII file size can be prohibitively large. Consider binary variants for production use [S1, unofficial].
*   **Cell Bounds:** The provided implementation assumes all cells share the same `box_min` and `box_max`. If cells have individual bounds, the `POINTS` section must be generated dynamically per cell, increasing complexity [S1, unofficial].

## Subtopics

### [VTK Legacy Binary File Writing](16669-vtk-legacy-binary-file-writing.md)
Exports a 3D volume to a portable `.vtr` file using inline binary data mode (base64-encoded inside element content) to avoid VTK appended data parsing issues in older readers like ParaView 5.9.1. It builds on [VTK Legacy ASCII File Writing](6698-vtk-legacy-ascii-file-writing.md) by switching from ASCII to binary encoding for efficiency and compatibility.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of cells, as each cell and point is written sequentially.
*   **Memory Complexity:** $O(N)$ for storing the output buffer or file.
*   **Performance:** ASCII encoding results in significantly larger file sizes compared to binary formats, leading to slower I/O operations for large datasets [S1, unofficial].
*   **Strengths:** Human-readable, easy to debug, widely supported by legacy VTK tools [S1, unofficial].
*   **Limitations:** Large file size, slower parsing, potential precision loss if not formatted correctly [S1, unofficial].
*   **When to Use:** Debugging, small datasets, or when interoperability with legacy tools is required [S1, unofficial].
*   **When Not to Use:** Large-scale production volumes, performance-critical applications [S1, unofficial].

## Background
The VTK Legacy format is a long-standing standard for exchanging unstructured grid data in the Visualization Toolkit (VTK) ecosystem [S1, unofficial]. The ASCII variant is particularly useful for its readability and ease of manual editing [S1, unofficial].

## Sources
[S1] SammySuliman/point-cloud-voxelization, https://github.com/SammySuliman/point-cloud-voxelization, fetched 2026-10-27 (unofficial)
[S2] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
