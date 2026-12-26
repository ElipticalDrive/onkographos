# Binary Voxel RLE Encoding

Also called: Run-Length Encoding Output Compression, binvox-like RLE, run-length encoded voxel writer

## Overview
Binary Voxel RLE Encoding compresses a 3D voxel grid into a binary stream using run-length encoding (RLE) to store occupancy data efficiently [S1, unofficial]. It solves the problem of storing large, sparse voxel grids by storing only voxels within the minimal bounding box of the mesh, further compressing the output into pairs of (value, count) [S2, unofficial]. It differs from its siblings by focusing on a simple, dense-grid-to-binary-stream conversion without hierarchical structures or complex metadata, relying on a fixed-size byte representation for counts [S2, unofficial].

## How it works
**Inputs:**
- `m_dimX`, `m_dimY`, `m_dimZ`: Integer dimensions of the voxel grid in each axis [S1, unofficial].
- `m_spacing`: Floating-point voxel grid spacing [S1, unofficial].
- `isInside(x, y, z)`: A function returning an integer (0 or 1) indicating if the voxel at coordinate $(x, y, z)$ is occupied [S1, unofficial].
- `x_vox_lb`, `y_vox_lb`, `z_vox_lb`: The lower bounds of the minimal bounding box in voxelized space, used for coordinate reconstruction [S2, unofficial].

**Outputs:**
- A binary file/stream containing an ASCII header followed by RLE-encoded data [S1, unofficial].

**Data Structures:**
- The output stream consists of:
    1. ASCII string `"scale "` followed by the floating-point value of `m_spacing` [S1, unofficial].
    2. ASCII string `"data"` [S1, unofficial].
    3. RLE-encoded pairs [S2, unofficial].
- Each RLE pair consists of:
    - `value`: 1 byte, representing occupancy (0 for empty, 1 for solid) [S2, unofficial].
    - `count`: 2 bytes, representing the run length. The stored value is in the range [0, 255], corresponding to an actual run length of [1, 256] [S2, unofficial].

**Steps:**
1. Write the ASCII header `"scale "` followed by `m_spacing` as a float [S1, unofficial].
2. Write the ASCII header `"data"` [S1, unofficial].
3. Initialize `currentvalue` to `char(isInside(0, 0, 0))` and `current_seen` to 1 [S1, unofficial].
4. Write `currentvalue` to the output stream [S1, unofficial].
5. Loop through the voxel grid in the order: $x$ from 0 to $m\_dimX-1$, $z$ from 0 to $m\_dimY-1$, $y$ from 0 to $m\_dimZ-1$ [S1, unofficial].
    - If $x=0$, $y=0$, and $z=0$, skip the iteration to avoid double-writing the first voxel [S1, unofficial].
    - Compute `nextvalue` = `char(isInside(x, y, z))` [S1, unofficial].
    - If `nextvalue` != `currentvalue` OR `current_seen` == 255:
        - Write `current_seen` to the output stream [S1, unofficial].
        - Reset `current_seen` to 1 [S1, unofficial].
        - Update `currentvalue` = `nextvalue` [S1, unofficial].
        - Write `currentvalue` to the output stream [S1, unofficial].
    - Else:
        - Increment `current_seen` by 1 [S1, unofficial].
6. After the loops, write the final `current_seen` count to the output stream [S1, unofficial].
7. Close the file [S1, unofficial].

**Decoding:**
- To retrieve the original voxel coordinate $(x, y, z)$ from the compressed output, add the lower bound of the minimal bounding box: $(x + x_{vox\_lb}, y + y_{vox\_lb}, z + z_{vox\_lb})$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_binary_voxel_rle(dim_x, dim_y, dim_z, spacing, is_inside):
    """
    Encodes a 3D voxel grid into Binary Voxel RLE format.
    """
    output = bytearray()
    
    # Header
    output.extend(b"scale ")
    output.extend(spacing.to_bytes(4, 'little'))
    output.extend(b"data")
    
    # Initialization
    current_value = is_inside(0, 0, 0)
    current_seen = 1
    
    # Write first voxel value
    output.append(current_value)
    
    # Loop order: x (slowest), z (middle), y (fastest)
    for x in range(dim_x):
        for z in range(dim_y):
            for y in range(dim_z):
                # Skip first voxel as it was already written
                if x == 0 and y == 0 and z == 0:
                    continue
                
                next_value = is_inside(x, y, z)
                
                if next_value != current_value or current_seen == 255:
                    # Write count (2 bytes, little-endian)
                    output.append(current_seen & 0xFF)
                    output.append((current_seen >> 8) & 0xFF)
                    
                    # Reset and write new value
                    current_seen = 1
                    current_value = next_value
                    output.append(current_value)
                else:
                    current_seen += 1
    
    # Write final count
    output.append(current_seen & 0xFF)
    output.append((current_seen >> 8) & 0xFF)
    
    return bytes(output)

def decode_binary_voxel_rle(data, dim_x, dim_y, dim_z, x_lb, y_lb, z_lb):
    """
    Decodes Binary Voxel RLE data back to voxel coordinates.
    """
    occupied = []
    idx = 0
    
    # Skip header: "scale " (6) + float (4) + "data" (4) = 14 bytes
    idx = 14
    
    # Read first value
    current_val = data[idx]; idx += 1
    x, z, y = 0, 0, 0
    
    if current_val == 1:
        occupied.append((x + x_lb, y + y_lb, z + z_lb))
    
    while idx < len(data):
        # Read count (2 bytes, little-endian)
        count = data[idx] | (data[idx + 1] << 8)
        idx += 2
        
        # Advance coordinates by count steps in (x, z, y) order
        for _ in range(count):
            occupied.append((x + x_lb, y + y_lb, z + z_lb))
            y += 1
            if y == dim_z:
                y = 0
                z += 1
                if z == dim_y:
                    z = 0
                    x += 1
        
        # Read next value if available
        if idx < len(data):
            current_val = data[idx]; idx += 1
        else:
            break
            
    return occupied
```

**Parameters:**
- `m_spacing`: Voxel grid spacing, written as a floating-point value [S1, unofficial].
- `m_dimX`, `m_dimY`, `m_dimZ`: Grid dimensions, used as loop bounds [S1, unofficial].

**Edge Cases and Pitfalls:**
- Maximum run length is capped at 255 (char type); when reached, the encoder forces a new run to prevent overflow [S1, unofficial].
- The first voxel (0,0,0) is written before the loop to initialize the run, then skipped inside the loop to avoid double-writing [S1, unofficial].
- The count is stored in two bytes, representing a range of [1, 256] (stored as 0-255) [S2, unofficial].

## Subtopics

### [Run-length encoded voxel runs](1209-run-length-encoded-voxel-runs.md)
A pre-processing optimization for volume rendering that compresses voxel runs via run-length encoding based on pre-classified opacities to skip transparent or opaque regions during rendering. It differs from single-axis methods by constructing a separate encoded volume for each of the three major viewing directions, allowing the renderer to bypass empty space efficiently along the viewing axis.

### [Voxel File I/O (binvox/rawvox)](1698-voxel-file-i-o-binvox-rawvox.md)
Voxel File I/O defines procedures for serializing voxel grid data into specific binary or text-based file formats, primarily `binvox` and `rawvox`, to persist 3D geometry and occupancy data for later reconstruction in volume rendering pipelines. It differs from hierarchical formats like MagicaVoxel or FLVC by focusing on dense grids or simple sparse enumerations without complex scene graphs or chunk-based metadata structures.

### [Voxel Indexing and Bit Compression](1707-voxel-indexing-and-bit-compression.md)
Voxel Indexing and Bit Compression maps 3D voxel coordinates to a 1D linear index and stores occupancy data as a compact bit-packed binary stream. It differs from its parent [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) by storing explicit bit positions rather than run-length pairs, and from siblings like [Run-length encoded voxel runs](1209-run-length-encoded-voxel-runs.md) by prioritizing direct random access via indexing over sequential run traversal.

### [Dense-grid to Voxlap-slab packing](2155-dense-grid-to-voxlap-slab-packing.md)
Converts a dense voxel mask and color grid of size VSID × VSID × MAXZDIM into the Voxlap slab-RLE column format. It seeds an all-solid VXL and carves air voxels using a column function to preserve buried-voxel-aware encoding.

### [RLE4 Compression](4441-rle4-compression.md)
RLE4 Compression converts a dense 3D voxel grid into a sparse, column-oriented structure called **Map4** to solve memory bloat in large volumes with significant empty space. It processes the volume slice-by-slice (XZ planes), encoding runs of empty space (skip) and occupied space (solid) along the Y-axis into 16-bit words, while storing per-voxel color and intensity data in a separate texture buffer. Unlike [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) which stores binary occupancy, RLE4 preserves per-voxel material and intensity information for splatting. It differs from [Run-length encoded voxel runs](1209-run-length-encoded-voxel-runs.md) by using a fixed 16-bit RLE format with specific bit-widths for solid (6 bits) and skip (10 bits) runs, and by including a perturbation step for surface normals.

### RLE Export
The provided source implements a standard `.VOX` file writer rather than RLE compression [S3, unofficial]. It writes a file header (`ID_VOX`, `MV_VERSION`), a `MAIN` chunk with size placeholders, and iterates through spatial cubes to write group (`nGRP`) and shape (`nSHP`) nodes with transforms (`nTRN`) [S3, unofficial]. The data structure `RLEData` is defined with `uint16_t value` and `uint32_t repetitions`, but the actual file output follows the standard chunk-based binary layout [S3, unofficial].

## Operating characteristics
- **Time Complexity:** The compression and decompression are linear with respect to the number of voxels in the minimal bounding box, $O(n)$, where $n$ is the number of voxels [S2, unofficial].
- **Memory Complexity:** The output size is proportional to the number of runs, which is at most $2n$ (alternating value and count) but typically much smaller for smooth or sparse volumes [S2, unofficial].
- **Strengths:** Simple implementation, efficient for sparse volumes within a bounding box [S2, unofficial].
- **Limitations:** The fixed 2-byte count limits run lengths to 256, which may lead to larger files for very long homogeneous runs compared to variable-length encoding [S2, unofficial].
- **When to use:** When the volume is contained within a reasonable bounding box and the data is relatively homogeneous along the encoding axis [S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
Binary Voxel RLE Encoding is a method for compressing voxel grid data, often used in voxelization pipelines for volume rendering [S1, unofficial]. The method was popularized by tools like the `voxelizer` project by kctess5 and topskychen, which use this encoding for outputting voxelized meshes [S1, unofficial][S2, unofficial].

## Sources
[S1] kctess5/voxelizer, https://github.com/kctess5/voxelizer, fetched 2026-10-26 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
