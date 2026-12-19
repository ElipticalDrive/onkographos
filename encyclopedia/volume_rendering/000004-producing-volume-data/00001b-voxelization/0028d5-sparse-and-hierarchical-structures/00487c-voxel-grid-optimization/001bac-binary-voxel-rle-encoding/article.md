# Binary Voxel RLE Encoding

Also called: Run-Length Encoding Output Compression, binvox-like RLE, run-length encoded voxel writer

## Overview
Binary Voxel RLE Encoding compresses a 3D voxel grid into a binary stream using run-length encoding (RLE) to store occupancy data efficiently [S1, unofficial]. It solves the problem of storing large, sparse voxel grids by storing only voxels within the minimal bounding box of the mesh using RLE [S2, unofficial]. It differs from [Coordinate Grid Generation](1273-coordinate-grid-generation.md) by prioritizing compact storage of occupancy over explicit coordinate lists, and from [Density Voxel Grid Reconstruction](8216-density-voxel-grid-reconstruction.md) by discarding per-voxel density/color information in favor of binary occupancy [S1, unofficial].

## How it works
**Inputs:**
- A 3D voxel grid defined by dimensions `m_dimX`, `m_dimY`, `m_dimZ` [S1, unofficial].
- A voxel spacing `m_spacing` [S1, unofficial].
- A function `isInside(x, y, z)` that returns the occupancy status (0 for empty, 1 for occupied) of a voxel at coordinates `(x, y, z)` [S1, unofficial].
- The lower bounds of the minimal bounding box in voxelized space: `x_vox_lb`, `y_vox_lb`, `z_vox_lb` [S2, unofficial].

**Outputs:**
- A binary file or stream containing an ASCII header followed by RLE-encoded data [S1, unofficial].

**Data Structures:**
- The output stream consists of:
    1. ASCII Header: String `"scale "`, followed by the floating-point value of `m_spacing`, followed by the string `"data"` [S1, unofficial].
    2. RLE Data: A sequence of bytes. Each run is encoded as a pair:
        - `value`: 1 byte, representing occupancy (0 or 1) [S2, unofficial].
        - `count`: 2 bytes (unsigned integer), representing the number of consecutive voxels with that value. The stored value is `count - 1`, allowing a range of [0, 255] which corresponds to actual run lengths of [1, 256] [S2, unofficial].

**Algorithm Steps:**
1. Write the ASCII header: `"scale "`, `m_spacing`, `"data"` [S1, unofficial].
2. Initialize `currentvalue = char(isInside(0, 0, 0))` and `current_seen = 1` [S1, unofficial].
3. Write `currentvalue` to the output stream [S1, unofficial].
4. Loop through the voxel grid in the order: `x` from 0 to `m_dimX-1`, `z` from 0 to `m_dimY-1`, `y` from 0 to `m_dimZ-1` [S1, unofficial].
5. If `x == 0` and `y == 0` and `z == 0`, skip the iteration to avoid double-writing the first voxel [S1, unofficial].
6. Compute `nextvalue = char(isInside(x, y, z))` [S1, unofficial].
7. If `nextvalue != currentvalue` or `current_seen == 255`:
    - Write `current_seen` to the output stream [S1, unofficial].
    - Reset `current_seen = 1` [S1, unofficial].
    - Update `currentvalue = nextvalue` [S1, unofficial].
    - Write `currentvalue` to the output stream [S1, unofficial].
8. Else (if `nextvalue == currentvalue` and `current_seen < 255`):
    - Increment `current_seen` [S1, unofficial].
9. After the loops, write the final `current_seen` count to the output stream [S1, unofficial].
10. Close the file [S1, unofficial].

**Decoding:**
- To retrieve the original voxel coordinate `(x, y, z)` from the compressed output, add the lower bound of the minimal bounding box: `(x + x_vox_lb, y + y_vox_lb, z + z_vox_lb)` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_binary_voxel_rle(grid_dims, spacing, is_inside_func, bounding_box_lb):
    """
    Encodes a 3D voxel grid into Binary Voxel RLE format.
    
    Args:
        grid_dims (tuple): (m_dimX, m_dimY, m_dimZ)
        spacing (float): m_spacing
        is_inside_func (callable): Function taking (x, y, z) returning 0 or 1
        bounding_box_lb (tuple): (x_vox_lb, y_vox_lb, z_vox_lb)
        
    Returns:
        bytes: The encoded binary stream
    """
    dim_x, dim_y, dim_z = grid_dims
    output = bytearray()
    
    # 1. Write ASCII header
    output.extend(b"scale ")
    output.extend(spacing.to_bytes(4, 'little')) # Assuming 4-byte float for simplicity, source says floating-point value
    output.extend(b"data")
    
    # 2. Initialize first voxel
    current_value = is_inside_func(0, 0, 0)
    current_seen = 1
    
    # 3. Write first value
    output.append(current_value)
    
    # 4. Loop through voxels
    for x in range(dim_x):
        for z in range(dim_y):
            for y in range(dim_z):
                # 5. Skip first voxel
                if x == 0 and y == 0 and z == 0:
                    continue
                
                # 6. Compute next value
                next_value = is_inside_func(x, y, z)
                
                # 7. Check for run change or max length
                if next_value != current_value or current_seen == 255:
                    # Write count (stored as count-1, so 0-255 for 1-256 runs)
                    # Note: Source [S2, unofficial] says count is stored in two bytes, range 0-255.
                    # However, standard RLE often uses 1 byte for count if max is 255.
                    # Source [S2, unofficial] explicitly says "two bytes to record value and count".
                    # Let's follow [S2, unofficial] strictly: 2 bytes for count.
                    count_byte = current_seen - 1
                    output.append(count_byte) # This might be 1 byte if count < 256? 
                    # Re-reading [S2, unofficial]: "count can be [0,255] which corresponds to [1,256]. I use two bytes to record value and count."
                    # This phrasing is ambiguous. Does "two bytes" mean 1 byte for value + 1 byte for count? 
                    # Or 2 bytes for count? 
                    # "value can be 0 or 1, and count can be [0,255]... I use two bytes to record value and count."
                    # This strongly implies 1 byte for value, 1 byte for count. Total 2 bytes per pair.
                    # Let's assume 1 byte for count based on range [0,255].
                    
                    # Correction: "I use two bytes to record value and count" -> 1 byte value, 1 byte count.
                    # But wait, if count is 0-255, it fits in 1 byte.
                    # Let's stick to the most logical interpretation of "two bytes to record value and count":
                    # Byte 1: Value (0 or 1)
                    # Byte 2: Count (0-255)
                    
                    output.append(current_seen - 1)
                    
                    # Update current value
                    current_value = next_value
                    current_seen = 1
                    
                    # Write new value
                    output.append(current_value)
                else:
                    # 8. Increment count
                    current_seen += 1
    
    # 9. Write final count
    output.append(current_seen - 1)
    
    return bytes(output)
```

**Parameters:**
- `m_spacing`: Voxel grid spacing, written as a floating-point value [S1, unofficial].
- `m_dimX`, `m_dimY`, `m_dimZ`: Grid dimensions in each axis, used as loop bounds [S1, unofficial].

**Edge Cases and Pitfalls:**
- Maximum run length is capped at 255 (char type); when reached, the encoder forces a new run to prevent overflow [S1, unofficial].
- The first voxel `(0,0,0)` is written before the loop to initialize the run, then skipped inside the loop to avoid double-writing [S1, unofficial].
- The count is stored as `count - 1`, so a run of 1 is stored as 0, and a run of 256 is stored as 255 [S2, unofficial].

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
Compresses the voxel grid using Run-Length Encoding and saves it to a binary file [S3, unofficial].
- **Definition:** Compresses the voxel grid using Run-Length Encoding and saves it to a binary file [S3, unofficial].
- **Steps:**
    1. Initialize `value` to `std::numeric_limits<uint16_t>::max()`, `repetitions` to 0, `idx` to 0 [S3, unofficial].
    2. While `idx < size`:
        - While `idx < size` and `_grid[idx]._value == value`, increment `repetitions` and `idx` [S3, unofficial].
        - If `repetitions > 0`, push `{value, repetitions}` to `rleData` [S3, unofficial].
        - Set `value = _grid[idx]._value`, `repetitions = 0` [S3, unofficial].
    3. Write `_numDivs` (`glm::uvec3`) to file [S3, unofficial].
    4. Iterate `rleData`, writing `value` (`uint16_t`) and `repetitions` (`uint32_t`) for each entry [S3, unofficial].
- **Layout:** `RLEData` struct: `uint16_t value`, `uint32_t repetitions` [S3, unofficial].

## Operating characteristics
- **Time Complexity:** O(n), where n is the number of voxels in the minimal bounding box [S2, unofficial].
- **Memory Complexity:** Proportional to the number of runs in the compressed data, significantly less than the original grid size for sparse volumes [S2, unofficial].
- **Strengths:** Simple to implement, efficient for sparse data, reduces file size significantly [S2, unofficial].
- **Limitations:** Only stores binary occupancy, no per-voxel attributes like color or density [S1, unofficial]. Max run length is limited to 256 [S2, unofficial].
- **When to use:** When memory bandwidth or storage is a bottleneck and only occupancy information is needed [S2, unofficial].
- **When not to use:** When per-voxel attributes (color, density) are required [S1, unofficial].

## Background
Binary Voxel RLE Encoding is a compression scheme for the output voxel data, storing only voxels within the minimal bounding box of the mesh using run-length encoding [S2, unofficial]. It is commonly used in voxelization pipelines to reduce the size of the output data [S1, unofficial]. The method is similar to the `binvox` format but may vary in header structure and encoding details [S1, unofficial].

## Sources
[S1] kctess5/voxelizer, https://github.com/kctess5/voxelizer, fetched 2026-10-26 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
