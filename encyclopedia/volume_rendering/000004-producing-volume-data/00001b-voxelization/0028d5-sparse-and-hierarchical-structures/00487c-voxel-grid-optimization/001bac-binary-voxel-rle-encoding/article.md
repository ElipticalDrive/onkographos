# Binary Voxel RLE Encoding

Also called: Run-Length Encoding Output Compression, binvox-like RLE, run-length encoded voxel writer

## Overview
Binary Voxel RLE Encoding compresses a 3D voxel grid into a binary stream using run-length encoding (RLE) to store occupancy data efficiently [S1, unofficial]. It differs from its siblings by focusing on dense binary occupancy within a minimal bounding box rather than hierarchical structures or color-preserving formats [S2, unofficial]. While [Run-length encoded voxel runs](1209-run-length-encoded-voxel-runs.md) creates separate encoded volumes for viewing directions to skip transparent regions during rendering, and [RLE4 Compression](4441-rle4-compression.md) preserves per-voxel material data, Binary Voxel RLE Encoding stores only binary occupancy (0 or 1) [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- A 3D voxel grid defined by dimensions $m\_dimX, m\_dimY, m\_dimZ$ [S1, unofficial].
- A voxel spacing parameter $m\_spacing$ [S1, unofficial].
- A function $isInside(x, y, z)$ that returns 1 if the voxel at $(x, y, z)$ is occupied and 0 otherwise [S1, unofficial].
- The lower bounds of the minimal bounding box in voxelized space: $x_{vox\_lb}, y_{vox\_lb}, z_{vox\_lb}$ [S2, unofficial].

**Outputs:**
- A binary file containing an ASCII header followed by RLE-encoded occupancy data [S1, unofficial].

**Data Structures:**
- The output stream consists of:
    1. ASCII header strings: `"scale "` followed by the floating-point value of $m\_spacing$, and the string `"data"` [S1, unofficial].
    2. A sequence of byte pairs representing runs. Each pair consists of:
        - `value`: 1 byte, representing occupancy (0 or 1) [S2, unofficial].
        - `count`: 1 byte, representing the number of consecutive voxels with that value. The stored value $c \in [0, 255]$ corresponds to a run length of $c+1 \in [1, 256]$ [S2, unofficial].

**Algorithm Steps:**
1. Write the ASCII header: `"scale "` followed by $m\_spacing$, then `"data"` [S1, unofficial].
2. Initialize `currentvalue` to $isInside(0, 0, 0)$ and `current_seen` to 1 [S1, unofficial].
3. Write `currentvalue` to the output stream [S1, unofficial].
4. Loop through the voxel grid in the order: $x$ from 0 to $m\_dimX-1$, $z$ from 0 to $m\_dimY-1$, $y$ from 0 to $m\_dimZ-1$ [S1, unofficial].
5. If $x=0, y=0, z=0$, skip the iteration to avoid double-writing the first voxel [S1, unofficial].
6. Compute `nextvalue` = $isInside(x, y, z)$ [S1, unofficial].
7. If `nextvalue` $\neq$ `currentvalue` or `current_seen` == 255:
    - Write `current_seen` to the output stream [S1, unofficial].
    - Reset `current_seen` to 1 [S1, unofficial].
    - Update `currentvalue` to `nextvalue` [S1, unofficial].
    - Write `currentvalue` to the output stream [S1, unofficial].
8. Otherwise, increment `current_seen` by 1 [S1, unofficial].
9. After the loops, write the final `current_seen` to the output stream [S1, unofficial].
10. Close the file [S1, unofficial].

**Decoding:**
To retrieve the original voxel coordinate $(x, y, z)$ from the compressed output, add the lower bound of the minimal bounding box: $(x + x_{vox\_lb}, y + y_{vox\_lb}, z + z_{vox\_lb})$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_binary_voxel_rle(grid_dims, spacing, is_inside_func, bbox_lb):
    dim_x, dim_y, dim_z = grid_dims
    x_lb, y_lb, z_lb = bbox_lb
    
    output_stream = []
    
    # Write header
    output_stream.append(f"scale {spacing}")
    output_stream.append("data")
    
    # Initialize first voxel
    current_value = 1 if is_inside_func(0, 0, 0) else 0
    current_seen = 1
    
    # Write first value byte
    output_stream.append(current_value)
    
    # Loop through voxels
    for x in range(dim_x):
        for z in range(dim_y):
            for y in range(dim_z):
                # Skip first voxel as it was already written
                if x == 0 and y == 0 and z == 0:
                    continue
                
                next_value = 1 if is_inside_func(x, y, z) else 0
                
                if next_value != current_value or current_seen == 255:
                    # Write count byte (stored as count-1)
                    output_stream.append(current_seen - 1)
                    # Write new value byte
                    output_stream.append(next_value)
                    current_value = next_value
                    current_seen = 1
                else:
                    current_seen += 1
    
    # Write final count byte
    output_stream.append(current_seen - 1)
    
    return output_stream
```

**Parameters:**
- $m\_spacing$: Voxel grid spacing, written as a floating-point value [S1, unofficial].
- $m\_dimX, m\_dimY, m\_dimZ$: Grid dimensions in each axis, used as loop bounds [S1, unofficial].

**Edge Cases and Pitfalls:**
- Maximum run length is capped at 255 (char type); when reached, the encoder forces a new run to prevent overflow [S1, unofficial].
- The first voxel $(0,0,0)$ is written before the loop to initialize the run, then skipped inside the loop to avoid double-writing [S1, unofficial].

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
- **Time Complexity:** The compression process runs in $O(n)$ time, where $n$ is the number of voxels in the minimal bounding box [S2, unofficial].
- **Memory Complexity:** The output size is proportional to the number of runs, which is typically much smaller than $n$ for sparse or uniform regions [S2, unofficial].
- **Performance:** It runs much faster than basic flood fill search [S2, unofficial].
- **Strengths:** Efficiently compresses binary occupancy data; simple to implement; reduces file size significantly for volumes with large uniform regions [S1, unofficial][S2, unofficial].
- **Limitations:** Only stores binary occupancy (no color or density); limited to 256 run lengths per segment; does not handle hierarchical or sparse structures outside the bounding box [S1, unofficial][S2, unofficial].
- **When to use:** When storage space is critical and only binary occupancy is needed; when the volume has large uniform regions [S1, unofficial][S2, unofficial].
- **When not to use:** When color or density information is required; when random access to individual voxels is needed without decoding the entire stream [S1, unofficial][S2, unofficial].

## Background
Binary Voxel RLE Encoding is a method for compressing voxel grid data, primarily used in voxelization pipelines to reduce storage costs [S1, unofficial][S2, unofficial]. It is commonly associated with the `binvox` format, which uses a similar RLE scheme for binary occupancy [S1, unofficial]. The method is implemented in various open-source voxelizers, such as those by kctess5 and topskychen, as a default output format for its simplicity and efficiency [S1, unofficial][S2, unofficial].

## Sources
[S1] kctess5/voxelizer, https://github.com/kctess5/voxelizer, fetched 2026-10-26 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
