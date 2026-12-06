# Voxel File I/O

Also called: Ken Silverman's VXL, Output Format Handling, VXL, VXL Format, Voxel Export, Voxlap5 VXL Format, Voxmap JSON Loader, Voxmap Load from JSON/Data

## Overview
This method defines procedures for loading and saving voxel data across multiple file formats, including hybrid JSON/binary structures, ASCII headers with binary payloads, and custom binary layouts [S1, S2, unofficial][S3][S5, S6, S7, unofficial]. It solves the problem of persisting 3D geometry, surface colors, and associated metadata for later reconstruction in volume rendering pipelines [S2, unofficial][S3][S5, S6, unofficial]. It differs from specific format parsers by providing a generalized framework for handling diverse layouts, often optimizing for sparse surface data or specific engine requirements [S1, S2, unofficial][S3][S6, S7, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: In-memory voxel grid (geometry and color data), metadata (dimensions, camera position, transformation matrices), and target format specification [S1, S2, unofficial][S3][S6, unofficial].
- **Outputs**: One or more disk files (e.g., `.vxl`, `.json`, `.bin`, `.csv`, `.ply`, `.vtk`) [S1, S2, unofficial][S3][S5, S6, S7, unofficial].

### Data Structures
#### Ken Silverman VXL Format
The VXL format uses a hybrid structure: a fixed binary header followed by a variable-length binary payload containing run-length encoded (RLE) column data [S3].

**Header Layout (Little-Endian):**
1. **Magic Number**: 4 bytes (`uint32`). Must be `0x09072000` [S3].
2. **Width (X)**: 4 bytes (`uint32`). Typically `1024` [S3].
3. **Height (Y)**: 4 bytes (`uint32`). Typically `1024` [S3].
4. **Camera Position**: 24 bytes (`double[3]`). Stored in variable `ipos` [S3].
5. **Unit Right Vector**: 24 bytes (`double[3]`). Stored in variable `istr` [S3].
6. **Unit Down Vector**: 24 bytes (`double[3]`). Stored in variable `ihei` [S3].
7. **Unit Forward Vector**: 24 bytes (`double[3]`). Stored in variable `ifor` [S3].

**Payload Layout:**
The payload is a stream of 4-byte integers (`uint32`) representing RLE segments for each voxel column [S3]. The data is organized by column (Y, then X) [S3]. For each column, the data consists of a sequence of segments [S3]. A segment is defined by 4 integers: `v[0]`, `v[1]`, `v[2]`, `v[3]` [S3].
- `v[0]`: Number of subsequent 4-byte color entries in this segment [S3].
- `v[1]`: Start Z index of the solid block [S3].
- `v[2]`: End Z index of the solid block [S3].
- `v[3]`: Offset or gap parameter for subsequent segments [S3].

Colors are stored as 32-bit integers in ARGB format. The high byte is used for shading scale but can be ignored for geometry [S3].

**In-Memory Representation:**
- **Geometry**: Recommended as a 32MB bit array for a 1024x1024x256 grid [S3].
- **Colors**: Recommended as a hash map due to the sparsity of surface voxels [S3].

### Parameters
- **Magic Number**: `0x09072000` [S3].
- **Dimensions**: X and Y typically `1024`; Z typically `256` [S3].
- **Bounding Box X**: Fixed width `5.0` for the Binary Volume File Format [S5, unofficial].

### Numbered Steps (VXL Format)
1. **Initialize Grid**: Set all voxels in the grid to solid (1) [S3].
2. **Load Header**: Read the first 108 bytes of the file. Verify magic number `0x09072000` and dimensions (typically 1024x1024) [S3].
3. **Load Camera Data**: Read the next 96 bytes into `ipos`, `istr`, `ihei`, `ifor` [S3].
4. **Load Payload**: Read the remainder of the file into a memory buffer `vbuf` [S3].
5. **Process Columns**: Iterate `y` from 0 to 1023, then `x` from 0 to 1023 [S3]:
   a. Initialize `z = 0` [S3].
   b. Enter infinite loop to process segments for the current column:
      i. **Mark Air**: For `i` from `z` to `v[1]-1`, mark voxel `(x,y,i)` as air (0) [S3].
      ii. **Mark Solid & Color**: For `z` from `v[1]` to `v[2]`:
          - Read color from buffer at offset `(z - v[1] + 1) * 4` bytes as a 32-bit integer [S3].
          - Call `setcol(x, y, z, color)` [S3].
      iii. **Check End**: If `v[0] == 0`, break the loop [S3].
      iv. **Advance Z**: Update `z = v[2] - v[1] - v[0] + 2` [S3].
      v.  **Advance Buffer**: Advance buffer pointer `v` by `v[0] * 4` bytes [S3].
      vi. **Process Gaps/Additional Blocks**: For `z` from `z + v[3]` to `v[3] - 1` (note: source loop condition `z < v[3]` with start `z += v[3]` implies a relative range; the loop may be empty depending on values) [S3]:
          - Read color from offset `(z - v[3]) * 4` [S3].
          - Call `setcol(x, y, z, color)` [S3].
      vii. **Advance Buffer**: Advance buffer pointer `v` by `((v[2] - v[1] + 2) * 4)` bytes [S3].
6. **Free Memory**: Release `vbuf` [S3].

### Pseudocode (VXL Loading)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def load_vxl(filename: str):
    with open(filename, 'rb') as f:
        # 1. Read Header
        magic = struct.unpack_from('<I', f.read(4))[0]
        if magic != 0x09072000:
            raise ValueError("Invalid VXL magic number")
        
        width = struct.unpack_from('<I', f.read(4))[0]
        height = struct.unpack_from('<I', f.read(4))[0]
        
        # Camera metadata
        ipos = struct.unpack_from('<ddd', f.read(24))
        istr = struct.unpack_from('<ddd', f.read(24))
        ihei = struct.unpack_from('<ddd', f.read(24))
        ifor = struct.unpack_from('<ddd', f.read(24))
        
        # 2. Load Payload
        f.seek(0, 2)
        payload_size = f.tell() - 108
        f.seek(108)
        vbuf = f.read(payload_size)
        
        # 3. Initialize Grid (All Solid)
        grid = [[[1] * 256 for _ in range(height)] for _ in range(width)]
        
        # 4. Process Columns
        v_ptr = 0
        for y in range(height):
            for x in range(width):
                z = 0
                while True:
                    if v_ptr + 16 > len(vbuf):
                        break
                    
                    v0 = struct.unpack_from('<I', vbuf, v_ptr)[0]
                    v1 = struct.unpack_from('<I', vbuf, v_ptr + 4)[0]
                    v2 = struct.unpack_from('<I', vbuf, v_ptr + 8)[0]
                    v3 = struct.unpack_from('<I', vbuf, v_ptr + 12)[0]
                    
                    # Mark air from current z to v1-1
                    for i in range(z, v1):
                        grid[x][y][i] = 0
                        
                    # Mark solid and colors from v1 to v2
                    for z_curr in range(v1, v2 + 1):
                        color = struct.unpack_from('<I', vbuf, v_ptr + (z_curr - v1 + 1) * 4)[0]
                        grid[x][y][z_curr] = color
                        
                    if v0 == 0:
                        break
                        
                    z = v2 - v1 - v0 + 2
                    v_ptr += v0 * 4
                    
                    # Process additional blocks/gaps
                    z_curr = z + v3
                    while z_curr < v3:
                        color = struct.unpack_from('<I', vbuf, v_ptr + (z_curr - v3) * 4)[0]
                        grid[x][y][z_curr] = color
                        z_curr += 1
                        
                    v_ptr += (v2 - v1 + 2) * 4
    return grid
```

### Other Formats
#### CSV
- **Header**: `x,y,z,phase` [S1, unofficial].
- **Data**: Rows of `x,y,z,phase` values [S1, unofficial].

#### PLY
- **Header**: ASCII PLY header with vertex count and properties `x,y,z` [S1, unofficial].
- **Data**: Vertex coordinates [S1, unofficial].

#### VTK
- **Header**: VTK 3.0 ASCII POLYDATA with `POINTS` and `SCALARS phase` [S1, unofficial].
- **Data**: Point coordinates and phase scalars [S1, unofficial].

#### BIN (Bincode)
- Uses bincode serialization for a compact binary format [S1, unofficial].

#### JSON + Binary (Voxmap)
- **Metadata**: JSON file containing dimensions, paths, and transformation matrices [S2, unofficial].
- **Data**: Binary file referenced by the JSON [S2, unofficial].
- **Step**: Determine base path: if `base + ".data"` exists in the JSON's parent directory, set `meta["base"]` to that path; otherwise use `meta["outbase"]` [S2, unofficial].
- **Transformation**: If meta contains key "A23", load 3x4 transformation matrix `um2px` from keys "A00" to "A23". Compute `px2um` as the inverse of `um2px` [S2, unofficial].

## Subtopics

### [Binvox File Parsing](2862-binvox-file-parsing.md)
Binvox file parsing reads the binary voxel format, interpreting an ASCII header to determine dimensions and metadata, then decompressing run-length encoded (RLE) voxel data into a contiguous memory structure. It differs from general volume I/O methods by specifically handling the binvox format's unique combination of ASCII metadata and binary RLE payload, enabling efficient conversion into Sparse Voxel Octrees (SVO) or dense voxel grids.

### [IMS File Format & Image Stack Class](3322-ims-file-format-image-stack-class.md)
The IMS file format and `ims_base` class provide a mechanism for persisting and managing 3D image stacks (volumes) with typed pixel storage and extensible metadata segments. It solves the problem of storing volumetric data where pixel types are fixed at compile time via templates and metadata is stored as typed binary segments. It differs from generic binary voxel formats by embedding a rigid 16-byte header, supporting memory-mapped loading on Windows, and using a chunked write strategy to handle large volumes without buffer overflow.

### [NRRD-like Volume I/O](4225-nrrd-like-volume-i-o.md)
This method exports and imports volumes in a simple NRRD-like format consisting of two header lines followed by raw binary payload. It solves the problem of persisting and loading volumetric voxel data with explicit dimensional metadata and type information, ensuring that the consumer can reconstruct the volume's geometry and data layout correctly. It differs from binary voxel formats like [Binvox File Parsing](2862-binvox-file-parsing.md) by being text-header-based and explicitly declaring data types, which simplifies parsing logic for fixed-type volumes but lacks the compression or multi-component support of full NRRD implementations.

### [ArrayMesh Byte Reader](4348-arraymesh-byte-reader.md)
The ArrayMesh Byte Reader is an internal Godot engine component that processes raw byte arrays for mesh attributes. It is distinguished from disk-based voxel file parsers like [Binvox File Parsing](2862-binvox-file-parsing.md) by its direct in-memory byte processing and specific signed-to-unsigned normalization.

### [VTK Legacy ASCII File Writing](6698-vtk-legacy-ascii-file-writing.md)
Exports voxel data to a legacy VTK ASCII `UNSTRUCTURED_GRID` file using hexahedral cells and multiple scalar fields. It differs from binary variants by encoding all data as human-readable text, prioritizing portability and debuggability over file size and parsing speed.

### [VRDF File Format / VRDF Loader](6906-vrdf-file-format-vrdf-loader.md)
The VRDF (Volume Rendering Data Format) is a binary file format designed for storing 3D voxel grids alongside associated metadata and transfer functions. It supports continuous floating-point data, multi-channel interleaved data (e.g., label and weight), and embedded JSON metadata.

### [Voxel Interchange Format Serialization](7065-voxel-interchange-format-serialization.md)
Serializes a 3D voxel region into a flat 1D array with metadata for transport or storage.

### [Minecraft Schematic to Voxel Conversion](12823-minecraft-schematic-to-voxel-conversion.md)
Converts a Minecraft `.schematic` file (NBT format) into a `FileToVox` Schematic structure by parsing block IDs, metadata, and colors, then iterating through the voxel grid to populate the output. It differs from generic voxelization methods by directly interpreting Minecraft's specific block ID and metadata system rather than reconstructing geometry from meshes.

### [Qubicle File Parsing](12824-qubicle-file-parsing.md)
This method parses the binary `.qb` file format used by the Qubicle voxel editor to reconstruct a 3D voxel grid. It handles both uncompressed and run-length encoded compressed data streams, applying axis orientation and color format transformations to produce a standardized list of voxel data.

### [Voxel Dataset Loading and Storage](20418-voxel-dataset-loading-and-storage.md)
This method defines procedures to load a voxel dataset from disk into a distributed Transputer network or save it from the network to disk. It solves the transfer of large 3D voxel arrays across a network of subcube processors by distributing data slice-by-slice, where network distributors automatically route slices based on slice number rather than explicit node addressing. It operates directly on a raw, block-aligned binary layout tailored for a specific parallel computing architecture, unlike self-describing container formats.

### PFM File Parsing
Reads a PFM (Portable FloatMap) image file, handling endianness and color format [S4, unofficial]. It reads the header to determine color (PF/Pf) and dimensions [S4, unofficial].

### Binary Volume File Format
A binary file format for storing volume data generated from image slices, containing grid dimensions, bounding box size, and voxel values [S5, unofficial]. It reads slices from input directory, sorted by filename [S5, unofficial]. It determines grid dimensions: `w, h` from first image shape, `len(slices_files)` for depth [S5, unofficial]. It calculates bounding box size: `bbox_size[0] = BBOX_SIZE_X`, `bbox_size[1] = (BBOX_SIZE_X / grid_dim[0]) * (vol_size[1] / vol_size[0]) * grid_dim[1]`, `bbox_size[2] = (BBOX_SIZE_X / grid_dim[0]) * (vol_size[2] / vol_size[0]) * grid_dim[2]` [S5, unofficial]. It writes grid dimensions as integers to file [S5, unofficial]. The file structure is: First 12 bytes: three integers (`int`, 4 bytes each) for `grid_dim[0]`, `grid_dim[1]`, `grid_dim[2]` [S5, unofficial]. Next 12 bytes: three floats (`float`, 4 bytes each) for `bbox_size[0]`, `bbox_size[1]`, `bbox_size[2]` [S5, unofficial]. Remaining bytes: voxel values as `float` (4 bytes each), stored in row-major order (x varying fastest, then y, then z/slice index) [S5, unofficial]. `BBOX_SIZE_X` is a fixed width of the bounding box in X dimension, value `5.0` [S5, unofficial].

### SuperSplat v1.1 Pair Export
Exports voxel data as a SuperSplat v1.1 pair (JSON + BIN) for scene integration, using subtree cursors to avoid restarting traversal per cell [S6, unofficial]. Export carries subtree cursors instead of restarting traversal for every output cell [S6, unofficial]. Logical native bounds remain exact; export alone adds up to three empty cells per axis for v1.1 block alignment, with logical sceneBounds and correctly reflected cell positions [S6, unofficial]. Pair overwrite uses one approval and rollback on ordinary failure/cancellation, with path-bearing diagnostics [S6, unofficial]. Pitfalls: Two-file publication is not crash-atomic or concurrent-reader-atomic [S6, unofficial]. `gridBounds` is written as the whole power-of-two cube instead of the logical grid. Viewers treat space outside `gridBounds` as solid [S6, unofficial]. Padding becomes empty space inside the grid [S6, unofficial]. Example: a 24-unit scene gets 51-unit bounds, and a 301×109×79 grid is exported as 512³ [S6, unofficial]. Overwrite prompt asks once per file. A single 'y' covers the `.json`. The `.bin` prompt then hits end of input and the pair is skipped [S6, unofficial]. Read-only target fails with 'basic_ios::clear: iostream error' (collision_export.cpp:52), with no path or errno [S6, unofficial].

### Binary Export Format
On-disk layout is simple and sparse for Unity BinaryReader mirroring [S7, unofficial]. Write string: Encode s to UTF-8. If `length_bytes==1` and `len>255`, truncate to 255 [S7, unofficial]. Pack length as `<B` (1 byte) or `<H` (2 bytes), then append data [S7, unofficial].

## Operating characteristics
- **Time Complexity**: Depends on the format. VXL parsing is linear with respect to the number of voxels and segments [S3]. JSON/Binary splits require two I/O passes [S1, S2, unofficial][S6, S7, unofficial].
- **Memory Complexity**: VXL loading requires buffering the entire payload in memory (`vbuf`) [S3]. For large volumes, this can be significant [S3]. Hashing for colors reduces memory usage for sparse surfaces [S3].
- **Performance**: VXL is efficient for dense surface data due to RLE. JSON/Binary splits offer flexibility but add overhead [S1, S2, unofficial][S3][S6, S7, unofficial].
- **Strengths**: VXL provides a compact, custom binary format with camera metadata. JSON/Binary splits allow for human-readable metadata [S2, unofficial][S3][S6, S7, unofficial].
- **Limitations**: VXL is proprietary and complex to parse. JSON/Binary splits are not atomic. SuperSplat export has pitfalls with power-of-two padding and non-atomic writes [S6, unofficial].
- **When to use**: Use VXL for Ken Silverman's Voxlap compatibility [S3]. Use JSON/Binary for flexible metadata [S2, unofficial]. Use SuperSplat for Unity/Unreal integration [S6, unofficial].

## Background
The VXL format was defined by Ken Silverman for his Voxlap5 editor [S3]. The format was documented in 2004 [S3]. The JSON/Binary split method is used in the gvox project [S2, unofficial]. The SuperSplat format is used in LichtFeld-Studio [S6, unofficial].

## Sources
[S1] voxelizer-rs, https://github.com/lhemerly/voxelizer-rs, fetched 2026-10-28 (unofficial)
[S2] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S3] vxlform.txt, https://advsys.net/ken/voxlap/vxlform.txt, fetched 2026-10-30
[S4] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S5] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
[S6] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
[S7] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
