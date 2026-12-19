# Voxel Chunk Decompression

Also called: Decompress, Voxel Compression and Decompression

## Overview
Voxel Chunk Decompression reconstructs a voxel chunk's internal state from a compressed binary stream or file, validating its integrity and mapping compressed identifiers to concrete block data [S2, unofficial]. It differs from raw memory copying by explicitly handling structural validation (magic number checks) and semantic mapping (root IDs to block patterns) [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A compressed binary buffer containing the voxel chunk data.
- Output: An uncompressed voxel data structure (`OutData`) containing the full voxel grid.

**Data Structures:**
The method operates on a header structure (`FVoxelChunkBufferHeader`) containing `Magic`, `FormatVersion`, `CodecId`, `bPlanar`, `RawBytes`, `NumVoxels`, and payload metadata [S2, unofficial].

**Numbered Steps:**
1. **Header Validation:** Check if the input buffer size is less than `sizeof(FVoxelChunkBufferHeader)`; if so, return false [S2, unofficial]. Memcpy the header into a local `Header` structure [S2, unofficial]. Verify `Header.Magic` matches the expected magic number and `Header.FormatVersion` is supported [S2, unofficial]. Calculate `RawBytes` and `NumVoxels` from the header [S2, unofficial]. If `NumVoxels <= 0`, return false [S2, unofficial]. Allocate `OutData` with a size sufficient to hold `NumVoxels` [S2, unofficial].
2. **Codec Dispatch:** Retrieve the payload pointer and size from the input stream [S2, unofficial]. Get the codec from `Header.CodecId` [S2, unofficial]. If the codec is Raw, verify `PayloadSize >= RawBytes`, memcpy the payload to `OutData`, and return true [S2, unofficial].
3. **Decompression:** Get the format (`Fmt`) from the header [S2, unofficial]. If `bPlanar` is true, allocate a `Planes` buffer, uncompress the payload into `Planes`, and call `ReInterleave(Planes, NumVoxels, OutData)` [S2, unofficial]. Otherwise, uncompress the payload directly into `OutData` [S2, unofficial].
4. **Voxel Component Reconstruction:** After raw data decompression, individual voxel components are reconstructed from packed integer values using `decode_uint_RGBA` [S1, unofficial].

**Decoding Formulas:**
Let `val` be the packed 32-bit integer for a voxel component.
$$ \text{decode\_uint\_RGBA}(val) = \begin{cases} R = (val \gg 24) \ \& \ 0xFF \\ G = (val \gg 16) \ \& \ 0xFF \\ B = (val \gg 8) \ \& \ 0xFF \\ A = val \ \& \ 0xFF \end{cases} $$

The following components are reconstructed from specific packed values:
- **Normal Vector:** Extract `normalRead` from the packed normal data. Scale the Y, Z, and W components by $0.00392156862$, subtract $0.5$, and multiply by $2.0$ to map the range $[0, 1]$ to $[-1, 1]$ [S1, unofficial].
- **Material Index:** Extracted directly from `normalRead.x` [S1, unofficial].
- **Albedo:** Extract `albedoRead.xyz` from the packed albedo data and scale each component by $0.00392156862$ [S1, unofficial].
- **Diffuse Light:** Extract components from `specLightRead` and `diffuseLightRead`. Combine `specLightRead.z` and `diffuseLightRead.x` (upper 8 bits shifted left 8), combine `specLightRead.w` and `diffuseLightRead.y` (lower 8 bits), and combine `diffuseLightRead.z` and `diffuseLightRead.w` similarly. Combine the results via bitwise OR, then scale by $0.0000152590219$ [S1, unofficial].
- **Specular Light:** Extract `albedoRead.w` and `specLightRead.xy`, and scale these components by $0.00392156862$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompress_voxel_chunk(input_buffer: bytes) -> dict:
    """
    Decompresses a voxel chunk from a binary buffer.
    Returns a dictionary containing the decompressed voxel data and metadata.
    """
    # Header validation
    HEADER_SIZE = 32  # Not given in the sources.
    if len(input_buffer) < HEADER_SIZE:
        return {"success": False, "error": "Buffer too small for header"}

    # Parse Header (exact byte layout not given in the sources)
    header = parse_header(input_buffer[:HEADER_SIZE])
    
    # Verify Magic and FormatVersion (exact values not given in the sources)
    if header.magic != EXPECTED_MAGIC or header.format_version != EXPECTED_VERSION:
        return {"success": False, "error": "Invalid header"}
    
    if header.num_voxels <= 0:
        return {"success": False, "error": "Invalid number of voxels"}

    # Allocate output buffer
    out_data = bytearray(header.raw_bytes)

    # Get payload
    payload_start = HEADER_SIZE
    payload_size = len(input_buffer) - payload_start
    payload = input_buffer[payload_start:]

    # Codec dispatch
    if header.codec_id == "RAW":
        if payload_size < header.raw_bytes:
            return {"success": False, "error": "Raw payload too small"}
        out_data[:header.raw_bytes] = payload[:header.raw_bytes]
    else:
        # Compressed codec
        if header.b_planar:
            planes_buffer = bytearray(header.raw_bytes)
            # Codec-specific decompression algorithm not provided in the sources.
            decompress_codec(payload, header.codec_id, planes_buffer)
            re_interleave(planes_buffer, header.num_voxels, out_data)
        else:
            # Codec-specific decompression algorithm not provided in the sources.
            decompress_codec(payload, header.codec_id, out_data)

    # Reconstruct voxel components
    voxels = reconstruct_voxel_components(out_data, header.num_voxels)

    return {"success": True, "voxels": voxels, "num_voxels": header.num_voxels}

def decode_uint_rgba(val: int) -> tuple:
    """Decodes a 32-bit unsigned integer into four 8-bit components (RGBA)."""
    r = (val >> 24) & 0xFF
    g = (val >> 16) & 0xFF
    b = (val >> 8) & 0xFF
    a = val & 0xFF
    return (r, g, b, a)

def reconstruct_voxel_components(out_data: bytearray, num_voxels: int) -> list:
    """Reconstructs individual voxel components from the decompressed byte data."""
    voxels = []
    # Assuming a specific layout where each voxel's components are packed into uint32s.
    # Exact layout per voxel not given in the sources.
    for i in range(num_voxels):
        offset = i * 16  # Example stride; exact stride not given in the sources.
        
        normal_packed = int.from_bytes(out_data[offset:offset+4], byteorder='little')
        albedo_packed = int.from_bytes(out_data[offset+4:offset+8], byteorder='little')
        spec_light_packed = int.from_bytes(out_data[offset+8:offset+12], byteorder='little')
        diffuse_light_packed = int.from_bytes(out_data[offset+12:offset+16], byteorder='little')

        normal_rgba = decode_uint_rgba(normal_packed)
        albedo_rgba = decode_uint_rgba(albedo_packed)
        spec_light_rgba = decode_uint_rgba(spec_light_packed)
        diffuse_light_rgba = decode_uint_rgba(diffuse_light_packed)

        # Reconstruct Normal Vector
        normal_y = (normal_rgba[1] * 0.00392156862 - 0.5) * 2.0
        normal_z = (normal_rgba[2] * 0.00392156862 - 0.5) * 2.0
        normal_w = (normal_rgba[3] * 0.00392156862 - 0.5) * 2.0
        material_index = normal_rgba[0]

        # Reconstruct Albedo
        albedo = (albedo_rgba[0] * 0.00392156862, 
                  albedo_rgba[1] * 0.00392156862, 
                  albedo_rgba[2] * 0.00392156862)

        # Reconstruct Diffuse Light
        diffuse_combined = ((spec_light_rgba[2] << 8) | diffuse_light_rgba[0]) | \
                           ((spec_light_rgba[3] << 8) | diffuse_light_rgba[1]) | \
                           ((diffuse_light_rgba[2] << 8) | diffuse_light_rgba[3])
        diffuse_light = diffuse_combined * 0.0000152590219

        # Reconstruct Specular Light
        specular = (albedo_rgba[3] * 0.00392156862, 
                    spec_light_rgba[0] * 0.00392156862, 
                    spec_light_rgba[1] * 0.00392156862)

        voxels.append({
            "material_index": material_index,
            "normal": (0.0, normal_y, normal_z),
            "albedo": albedo,
            "diffuse_light": diffuse_light,
            "specular_light": specular
        })
    
    return voxels

def parse_header(buffer: bytes) -> dict:
    """Parses the FVoxelChunkBufferHeader from the buffer. Exact struct layout not given in the sources."""
    return {
        "magic": int.from_bytes(buffer[0:4], byteorder='little'),
        "format_version": int.from_bytes(buffer[4:8], byteorder='little'),
        "codec_id": buffer[8:16].decode('utf-8').strip('\x00'),
        "b_planar": buffer[16] == 1,
        "raw_bytes": int.from_bytes(buffer[17:21], byteorder='little'),
        "num_voxels": int.from_bytes(buffer[21:25], byteorder='little')
    }

def decompress_codec(payload: bytes, codec_id: str, output: bytearray):
    """Codec-specific decompression algorithm not provided in the sources."""
    pass

def re_interleave(planes: bytearray, num_voxels: int, output: bytearray):
    """Converts planar storage to interleaved storage. Exact implementation details not given in the sources."""
    pass
```

## Subtopics

### [Voxel Chunk Deserialization](19356-voxel-chunk-deserialization.md)
Voxel Chunk Deserialization reconstructs a voxel chunk's internal state from a binary stream or file, validating its integrity and mapping compressed identifiers to concrete block data. It differs from raw memory copying by explicitly handling structural validation (magic number checks) and semantic mapping (root IDs to block patterns).

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels, $O(N)$, where $N$ is `NumVoxels` [S2, unofficial].
- **Memory Complexity:** Linear with respect to the number of voxels, $O(N)$, for the output data [S2, unofficial]. If `bPlanar` is true, an additional temporary buffer of size $O(N)$ is required [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with chunk size [S2, unofficial].
- **Strengths:** Validates data integrity before processing and supports both planar and interleaved data formats [S2, unofficial].
- **Limitations:** Requires the full header to be present and planar data requires an extra memory allocation and re-interleaving step [S2, unofficial].
- **When to use:** When voxel data is stored in a compressed format and needs to be reconstructed for rendering or simulation [S2, unofficial].
- **When not to use:** When raw, uncompressed data is available or when memory is extremely constrained and the overhead of temporary buffers is unacceptable [S2, unofficial].

## Background
The method is part of the VoxelWorlds engine's voxel data handling system, developed by Daniel Raquel [S2, unofficial]. The specific decoding formulas and header structure are derived from these unofficial sources [S1, unofficial].

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S2] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
