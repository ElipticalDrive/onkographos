# VDB Data Loading & 3D Texture Setup

Also called: VDB Loader, VDB to 3D Texture, getVDBData

## Overview
This method loads a VDB-formatted binary file, parses its sparse voxel coordinates and $8 \times 8 \times 8$ tile data, and uploads the resulting volume as a 3D texture [S1, unofficial]. It transfers sparse volumetric data from disk to GPU memory by converting the hierarchical tile structure into a dense 3D texture [S1, unofficial].

## How it works
**Inputs:** A binary VDB file [S1, unofficial].
**Outputs:** A WebGL 3D texture object bound to `gl.TEXTURE0` containing the volume data [S1, unofficial].

**Data Structures:**
1.  **Header:** Fixed-size binary header containing resolution and metadata [S1, unofficial].
2.  **Coordinates:** A flat array of tile indices representing the $(x, y, z)$ positions [S1, unofficial].
3.  **Node Data:** A flat array of tile values, occupying $512$ bytes per tile ($8 \times 8 \times 8$) for 8-bit data [S1, unofficial].
4.  **Cloud Data:** A dense `Uint8Array` of size $\text{resolution}[0] \times \text{resolution}[1] \times \text{resolution}[2]$ [S1, unofficial].

**Steps:**

1.  **Cache Check:** Check `dataRepository` for a cached texture for the file path; return it if it exists [S1, unofficial].
2.  **Initialization:** Create a new 3D texture object, bind it to `gl.TEXTURE0`, and initialize it with a $1 \times 1 \times 1$ `R8` texture [S1, unofficial].
3.  **File Parsing:** Download the file as an `ArrayBuffer` [S1, unofficial].
4.  **Header Extraction:** Parse the header to extract `resolution = [getUint16(0), getUint16(2), getUint16(4)]` and `nodeCount = getUint16(6)` [S1, unofficial].
5.  **Dimension Calculation:** Compute the grid dimensions in tiles:
    $$
    \text{dimensions} = \left[ \frac{\text{resolution}[0]}{8}, \frac{\text{resolution}[1]}{8}, \frac{\text{resolution}[2]}{8} \right]
    $$
    [S1, unofficial].
6.  **Memory Allocation:** Allocate `cloudData` as a `Uint8Array` of size $\text{resolution}[0] \times \text{resolution}[1] \times \text{resolution}[2]$ [S1, unofficial].
7.  **Coordinate Parsing:** Parse coordinates starting at offset 8 as a `Uint16Array` [S1, unofficial].
8.  **Node Data Parsing:** Parse node data starting at offset $8 + \text{coordinates.byteLength}$ as a `Uint8Array` [S1, unofficial].
9.  **Tile Rasterization:** Loop $i$ from $0$ to $\text{nodeCount} - 1$: call `setTile(cloudData, dimensions, coordinates.subarray(i*3, i*3+3), nodeData.subarray(i*512, i*512+512))` [S1, unofficial].
10. **Upload:** Upload `cloudData` to the 3D texture using `gl.texImage3D` with `resolution` dimensions, format `gl.RED`, and type `gl.UNSIGNED_BYTE` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_vdb_to_texture(file_path, gl, data_repository):
    # 1. Cache Check
    if file_path in data_repository:
        return data_repository[file_path]

    # 2. Initialization
    texture = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_3D, texture)
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 1, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, None)

    # 3. File Parsing
    with open(file_path, 'rb') as f:
        buffer = f.read()

    # 4. Header Extraction
    width = (buffer[1] << 8) | buffer[0]
    height = (buffer[3] << 8) | buffer[2]
    depth = (buffer[5] << 8) | buffer[4]
    node_count = (buffer[7] << 8) | buffer[6]
    resolution = [width, height, depth]

    # 5. Dimension Calculation
    dim_x = width // 8
    dim_y = height // 8
    dim_z = depth // 8
    dimensions = [dim_x, dim_y, dim_z]

    # 6. Memory Allocation
    cloud_data = bytearray(width * height * depth)

    # 7. Coordinate Parsing
    coords_offset = 8
    coords_len = node_count * 3 * 2
    coords_data = buffer[coords_offset : coords_offset + coords_len]

    # 8. Node Data Parsing
    node_data_offset = coords_offset + coords_len
    node_data_len = node_count * 512
    node_data = buffer[node_data_offset : node_data_offset + node_data_len]

    # 9. Tile Rasterization
    for i in range(node_count):
        # Extract coordinates (3 uint16 values)
        cx = (coords_data[i * 6 + 1] << 8) | coords_data[i * 6]
        cy = (coords_data[i * 6 + 3] << 8) | coords_data[i * 6 + 2]
        cz = (coords_data[i * 6 + 5] << 8) | coords_data[i * 6 + 4]

        # Extract tile data (512 bytes)
        tile_offset = i * 512
        tile_data = node_data[tile_offset : tile_offset + 512]

        # Populate dense grid
        set_tile(cloud_data, dimensions, resolution, cx, cy, cz, tile_data)

    # 10. Upload
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, width, height, depth, 0, gl.RED, gl.UNSIGNED_BYTE, cloud_data)

    # Cache and Return
    data_repository[file_path] = texture
    return texture

def set_tile(cloud_data, dimensions, resolution, tile_x, tile_y, tile_z, tile_data):
    """
    Rasterizes an 8x8x8 tile into the dense cloud_data array.
    Assumes tile_data is a bytes-like object of length 512.
    """
    res_x, res_y, res_z = resolution
    for z in range(8):
        for y in range(8):
            for x in range(8):
                # Calculate global voxel index
                voxel_x = tile_x * 8 + x
                voxel_y = tile_y * 8 + y
                voxel_z = tile_z * 8 + z
                
                global_idx = (voxel_z * res_y + voxel_y) * res_x + voxel_x
                
                # Tile data is 512 bytes. Linear index in tile.
                tile_idx = z * 64 + y * 8 + x
                cloud_data[global_idx] = tile_data[tile_idx]
```

**Parameters:**
*   `gl.R8` / `gl.RED` / `gl.UNSIGNED_BYTE`: The GPU texture format for single-channel 8-bit data [S1, unofficial].

**Pitfalls:**
*   **Offset Calculation:** Coordinates and data offsets are calculated based on `coordinates.byteLength`; if the header layout (e.g., endianness, data types) does not match the parser exactly, the loader will read garbage data [S1, unofficial].
*   **Resolution Alignment:** The resolution must be a multiple of 8 for the simple division method to work correctly without remainder handling [S1, unofficial].

## Subtopics

### VDB 16-bit Tile Loading
This variant handles VDB files with 16-bit tile data [S1, unofficial]. It parses a more complex header containing format, sparse flag, block size, normalization, and offsets [S1, unofficial]. The header layout specifies: width/height/depth as `uint16` at offsets 0-5, format at 6-7, sparse flag at 8-9, block size at 10-11, `nodeCount` as `uint32` at 12-15, normalization as `float32` at 16-19, and offsets as `int32[3]` at 20-31 [S1, unofficial]. Coordinates are stored as `int32[3]` per node starting at offset 32, followed by `nodeData` as `uint16[512]` per node [S1, unofficial]. The method computes dimensions by rounding resolution up to multiples of 8, then divides by 8 [S1, unofficial]. After rasterizing tiles into a dense grid, 16-bit values are compressed to 8-bit using $v' = 255 \times (v / 65535)$ for $v > 0$, before uploading as an `R8` texture [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Uploading a large 3D texture can be slow depending on the resolution [G].
*   **Strengths:** Simple integration with standard WebGL 3D texture sampling; no custom sparse traversal shaders required [G].
*   **Limitations:** High memory usage for sparse data; loss of precision in 16-bit to 8-bit conversion; rigid grid structure [G].
*   **When to use:** When the volume is dense or the sparsity is low, and simple texture sampling is preferred over sparse traversal [G].
*   **When not to use:** For highly sparse volumes where memory is constrained, or when 16-bit precision is critical and cannot be approximated by 8-bit scaling [G].

## Background
This method is described in the `al-ro/volumetrics` repository [S1, unofficial]. It adapts the VDB file format, commonly used in Houdini and other DCC tools, for web-based rendering by converting it to a WebGL-friendly 3D texture [G].

## Sources
[S1] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
