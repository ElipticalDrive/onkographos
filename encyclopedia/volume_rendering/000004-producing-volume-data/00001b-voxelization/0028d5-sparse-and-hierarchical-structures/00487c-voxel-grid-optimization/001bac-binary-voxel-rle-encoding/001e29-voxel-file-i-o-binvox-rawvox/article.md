# Voxel File I/O (binvox/rawvox)

Also called: Binvox File Writing, Sparse Voxel Grid Export, Text-based Voxel Output, WriteBinvox

## Overview
Voxel File I/O defines procedures for serializing voxel grid data into specific binary or text-based file formats, primarily `binvox` and `rawvox`, to persist 3D geometry and occupancy data for later reconstruction in volume rendering pipelines [S1, unofficial][S2, unofficial][S3, unofficial]. It differs from hierarchical formats like MagicaVoxel or FLVC by focusing on dense grids or simple sparse enumerations without complex scene graphs or chunk-based metadata structures [S2, unofficial].

## How it works
The core logic involves writing headers that define grid dimensions, spatial bounds, and voxel units, followed by the voxel data itself [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `size_x_, size_y_, size_z_`: Integer grid dimensions [S1, unofficial].
    *   `lb_`: Lower bound coordinates (Vec3f/Vec3d) [S1, unofficial].
    *   `unit_`: Voxel unit sizes (Vec3f/Vec3d) [S1, unofficial].
    *   `bound_`: Bounding box object with `norm()` method [S1, unofficial].
    *   `Filled(x, y, z)`: Boolean function returning true if voxel at `(x,y,z)` is occupied [S1, unofficial].
    *   `_grid`: Array of voxel data (e.g., `uint16_t` or `uint8_t`) [S2, unofficial][S3, unofficial].
    *   `_numDivs`: Grid division vector (`glm::uvec3`) [S2, unofficial].
*   **Outputs**:
    *   Binary or ASCII files (`.binvox`, `.rawvox`, `.raw`, `.meta`) [S1, unofficial][S2, unofficial][S3, unofficial].

### Data Structures
*   **Binvox Header**: ASCII text lines.
    *   Line 1: `#binvox 1` [S1, unofficial].
    *   Line 2: `dim bx by bz` (integers) [S1, unofficial].
    *   Line 3: `translate tx ty tz` (doubles, normalized) [S1, unofficial].
    *   Line 4: `scale s` (double) [S1, unofficial].
    *   Line 5: `data` [S1, unofficial].
*   **Rawvox Header**: ASCII text line containing space-separated values: `size_x size_y size_z lb_x lb_y lb_z unit_x unit_y unit_z` [S1, unofficial].
*   **Voxel Metadata Header**: ASCII text lines.
    *   Line 1: `#voxmeta 1` [S1, unofficial].
    *   Line 2: `size_x size_y size_z` [S1, unofficial].

### Numbered Steps

#### Variant 1: Binvox (Binary RLE)
1.  Open output file in binary mode [S1, unofficial].
2.  Calculate dimensions `bx, by, bz` from `size_x_, size_y_, size_z_` [S1, unofficial].
3.  Compute normalization translation `norm_translate` from `lb_` and scale `norm_scale` from `bound_.norm()` [S1, unofficial].
4.  Write header line 1: `#binvox 1` [S1, unofficial].
5.  Write header line 2: `dim bx by bz` [S1, unofficial].
6.  Write header line 3: `translate -norm_translate[0] -norm_translate[2] -norm_translate[1]` (note Z/Y swap) [S1, unofficial].
7.  Write header line 4: `scale norm_scale` [S1, unofficial].
8.  Write header line 5: `data` [S1, unofficial].
9.  Initialize `x = lx`, `y = ly`, `z = lz` (grid bounds) [S1, unofficial].
10. Loop while `x <= ux`:
    a. Get `value = Filled(x, y, z)` [S1, unofficial].
    b. Initialize `count = 0` [S1, unofficial].
    c. Inner loop: while `x <= ux` AND `count < 255` AND `value == Filled(x, y, z)`:
        i. Increment `z` [S1, unofficial].
        ii. If `z > uz`, reset `z = lz` and increment `y` [S1, unofficial].
        iii. If `y > uy`, reset `y = ly` and increment `x` [S1, unofficial].
        iv. Increment `count` [S1, unofficial].
    d. If `value` is true, add `count` to `total_ones` [S1, unofficial].
    e. Write `value` (1 byte) and `count` (1 byte) to output [S1, unofficial].
    f. Increment `bytes_written` by 2 [S1, unofficial].

#### Variant 2: Rawvox (ASCII Header + Binary Data)
1.  Open output file in binary mode [S1, unofficial].
2.  Write header line: `size_x_ size_y_ size_z_ lb_[0] lb_[1] lb_[2] unit_[0] unit_[1] unit_[2]` as ASCII text [S1, unofficial].
3.  Write voxel data bytes sequentially [S1, unofficial].

#### Variant 3: Rawvox Metadata
1.  Derive meta file path by stripping `.rawvox` or `.binvox` extension from base path and appending `.meta` [S1, unofficial].
2.  Open output file in binary mode [S1, unofficial].
3.  Write header line 1: `#voxmeta 1` [S1, unofficial].
4.  Write header line 2: `size_x_ size_y_ size_z_` [S1, unofficial].
5.  Iterate `voxel_index` from 0 to `TotalVoxelSize() - 1` [S1, unofficial].
6.  Write `voxel_index` and `flags` separated by space, followed by newline [S1, unofficial].
7.  Close output stream [S1, unofficial].

#### Variant 4: Raw Compressed Export (Squared)
1.  If `!squared`:
    a. Write `_numDivs` (`glm::uvec3`) [S2, unofficial].
    b. Write entire `_grid` array (`_numDivs.x * _numDivs.y * _numDivs.z * sizeof(uint16_t)`) [S2, unofficial].
2.  If `squared`:
    a. Calculate `end = max(_numDivs.x, _numDivs.y, _numDivs.z)` for all axes [S2, unofficial].
    b. Calculate `start = (end - _numDivs) / 2` [S2, unofficial].
    c. Write `end` (`glm::uvec3`) [S2, unofficial].
    d. Loop `x` from 0 to `end.x`, `y` from 0 to `end.y`, `z` from 0 to `end.z`:
        i. Calculate `currentPosition = (x, y, z) - start` [S2, unofficial].
        ii. If `currentPosition` is within `[0, _numDivs)`, write voxel from `_grid` [S2, unofficial].
        iii. Else, write `VOXEL_EMPTY` [S2, unofficial].

#### Variant 5: Raw Voxel Export (Byte-wise)
1.  Export voxels as byte-wise binary file where each byte corresponds to a material value (`material_interior` or `material_shell`) [S3, unofficial].
2.  The array layout corresponds to the global project bounding box [S3, unofficial].
3.  When loading, reshape 1D array to `(wx, wy, wz)` using column-major (Fortran) order `order='F'` [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def write_binvox(output_path, size_x, size_y, size_z, lb, bound, filled_func):
    """Writes a voxel grid to the Binvox binary RLE format."""
    with open(output_path, 'wb') as f:
        # 1. Header
        bx, by, bz = size_x, size_y, size_z
        norm_translate = lb
        norm_scale = bound.norm()
        
        f.write(b'#binvox 1\n')
        f.write(f'dim {bx} {by} {bz}\n'.encode('ascii'))
        # Binvox format swaps Y and Z in translate line [S1, unofficial]
        f.write(f'translate {-norm_translate[0]} {-norm_translate[2]} {-norm_translate[1]}\n'.encode('ascii'))
        f.write(f'scale {norm_scale}\n'.encode('ascii'))
        f.write(b'data\n')
        
        # 2. Data
        lx, ly, lz = 0, 0, 0
        ux, uy, uz = size_x - 1, size_y - 1, size_z - 1
        
        x, y, z = lx, ly, lz
        while x <= ux:
            value = filled_func(x, y, z)
            count = 0
            
            # RLE Loop [S1, unofficial]
            while x <= ux and count < 255 and filled_func(x, y, z) == value:
                z += 1
                if z > uz:
                    z = lz
                    y += 1
                    if y > uy:
                        y = ly
                        x += 1
                count += 1
            
            # Write 1-byte value, 1-byte count [S1, unofficial]
            f.write(bytes([1 if value else 0, count]))

def write_rawvox(output_path, size_x, size_y, size_z, lb, unit, grid_data):
    """Writes a voxel grid to the Rawvox format (ASCII header + binary payload)."""
    with open(output_path, 'wb') as f:
        # 1. ASCII Header [S1, unofficial]
        header = f"{size_x} {size_y} {size_z} {lb[0]} {lb[1]} {lb[2]} {unit[0]} {unit[1]} {unit[2]}"
        f.write(header.encode('ascii'))
        f.write(b'\n')
        
        # 2. Binary Payload [S1, unofficial]
        f.write(grid_data)

def write_rawvox_meta(output_path, size_x, size_y, size_z, total_voxels, get_flags_func):
    """Writes voxel metadata to a .meta file."""
    with open(output_path, 'wb') as f:
        f.write(b'#voxmeta 1\n')
        f.write(f"{size_x} {size_y} {size_z}\n".encode('ascii'))
        
        for i in range(total_voxels):
            flags = get_flags_func(i)
            f.write(f"{i} {flags}\n".encode('ascii'))
```

### Parameters and Typical Values
*   **Binvox Scale**: Normalized to `bound_.norm()` [S1, unofficial].
*   **Binvox Count Limit**: Maximum run length is 255 (stored in 1 byte) [S1, unofficial].
*   **Rawvox Byte Order**: Can be `row_major` or `column_major` (default often column-major for NumPy compatibility) [S3, unofficial].
*   **Material Values**: Integers between 1 and 255 for byte-wise export [S3, unofficial].

### Edge Cases and Pitfalls
*   **Run Length Overflow**: Binvox RLE counts are limited to 255. If a run exceeds this, it must be split into multiple entries [S1, unofficial].
*   **Coordinate Swapping**: Binvox translate line swaps Y and Z coordinates compared to standard Cartesian order [S1, unofficial].
*   **Memory Layout**: Rawvox files loaded in Python/NumPy require `order='F'` (column-major) to correctly reshape to 3D, whereas C++ arrays are typically row-major [S3, unofficial].
*   **Squared Padding**: When exporting squared raw voxels, empty space must be explicitly filled with `VOXEL_EMPTY` to maintain grid integrity [S2, unofficial].

## Subtopics

### [MagicaVoxel File Output](1752-magicavoxel-file-output.md)
Exports voxel particles to the MagicaVoxel `.vox` binary format, handling grid sizing and chunk structure.

### [MagicaVoxel File Parsing](2405-magicavoxel-file-parsing.md)
A loader for MagicaVoxel `.vox` files (versions 150 and 200) that parses models, palette, MATL materials, and the nTRN/nGRP/nSHP scene graph, converting visible faces into quads within a BVH. It structures data into chunks containing tags, sizes, and child chunks. Unlike Voxel File I/O which uses dense or simple sparse grids, this method handles the hierarchical scene graph and chunk-based binary format specific to Magica Voxel.

### [PLY File Parsing](2781-ply-file-parsing.md)
This method parses the ASCII header of a PLY file to determine vertex counts, property types, and the byte offset of the subsequent data section. It serves as the initial step for extracting structured data from ASCII PLY files.

### [Voxel File I/O](2786-voxel-file-i-o.md)
This method defines procedures for loading and saving voxel data across multiple file formats, including hybrid JSON/binary structures, ASCII headers with binary payloads, and custom binary layouts. It solves the problem of persisting 3D geometry, surface colors, and associated metadata for later reconstruction in volume rendering pipelines. It differs from specific format parsers by providing a generalized framework for handling diverse layouts, often optimizing for sparse surface data or specific engine requirements.

### [FLVC File Format](17392-flvc-file-format.md)
FLVC is a container format for voxel data that supports zlib-compressed content for non-empty volumes. It is designed to store sparse voxel octrees (SVOs) and their associated attributes, providing a structured way to serialize voxel grids with metadata. Unlike raw binary dumps, FLVC includes a header defining volume dimensions, offsets, and attribute schemas, allowing for flexible storage of color, normals, and custom data.

### Voxel Metadata File Output
Derives meta file path by stripping `.rawvox` or `.binvox` extension from base output path and appending `.meta` [S1, unofficial]. Opens output file in binary mode [S1, unofficial]. Writes header line 1: literal string `#voxmeta 1` [S1, unofficial]. Writes header line 2: grid dimensions `size_x_, size_y_, size_z_` separated by spaces [S1, unofficial]. Iterates `voxel_index` from 0 to `TotalVoxelSize() - 1` [S1, unofficial]. Writes voxel index and flags separated by a space, followed by a newline [S1, unofficial]. Closes the output stream [S1, unofficial].

### Rawvox File Writing
Opens output file in binary mode [S1, unofficial]. Writes header: `size_x_ size_y_ size_z_`, then `lb_` components, then `unit_` components [S1, unofficial].

### Raw Compressed Export (Squared)
Exports the voxel grid to a binary file, optionally padding the grid to a cube (squared) by filling empty space with `VOXEL_EMPTY` [S2, unofficial]. If `!squared`, writes `_numDivs` (`glm::uvec3`) and then the entire `_grid` array (`_numDivs.x * _numDivs.y * _numDivs.z * sizeof(uint16_t)`) [S2, unofficial]. If `squared`, calculates `end = max(_numDivs.x, _numDivs.y, _numDivs.z)` for all axes [S2, unofficial]. Calculates `start = (end - _numDivs) / 2` [S2, unofficial]. Writes `end` (`glm::uvec3`) [S2, unofficial]. Loops `x` from 0 to `end.x`, `y` from 0 to `end.y`, `z` from 0 to `end.z`: calculates `currentPosition = (x,y,z) - start` [S2, unofficial]. If `currentPosition` is within `[0, _numDivs)`, writes the voxel from `_grid`; else writes `VOXEL_EMPTY` [S2, unofficial].

### Raw Voxel Export Format
Export of voxels as a byte-wise binary file where each byte corresponds to a material value defined in the XML configuration (`material_interior` or `material_shell`) [S3, unofficial]. Reads the raw file into a numpy array of `uint8`: `arr_vox = np.fromfile(args.rawfile, dtype=np.uint8)` [S3, unofficial]. Reshapes the 1D array into a 3D volume using the dimensions `wx, wy, wz` read from the `.info` file, ensuring column-major order [S3, unofficial]. The `byte_order` parameter determines the memory layout of the exported raw array, either `row_major` or `column_major` [S3, unofficial]. The resulting array in the `.raw` file corresponds to the global project bounding box [S3, unofficial]. When loaded in Python/Numpy, it is reshaped to `(wx, wy, wz)` with `order='F'` (Fortran/column-major order) [S3, unofficial].

## Operating characteristics
*   **Binvox**:
    *   **Compression**: Lossless RLE compression for occupancy data. Efficient for sparse or blocky data.
    *   **Memory**: Low memory overhead during export as it streams data.
    *   **Performance**: Fast for dense grids; RLE encoding adds minimal CPU overhead.
*   **Rawvox**:
    *   **Compression**: None (raw bytes).
    *   **Memory**: High memory requirement for large grids as the entire grid is stored.
    *   **Performance**: Very fast I/O, limited by disk bandwidth.
*   **Strengths**: Simple, widely supported formats.
*   **Limitations**: Binvox does not support color or metadata natively in the basic format. Rawvox lacks compression.

## Background
The Rawvox format is a simpler, custom binary format often used in voxelization tools for direct memory mapping or simple byte-wise material storage [S3, unofficial]. These formats are commonly used in volume rendering pipelines for loading pre-computed voxel grids [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S2] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S3] 3DStuff/voxelizer, https://github.com/3DStuff/voxelizer, fetched 2026-10-27 (unofficial)
