# GLTF/GLB Buffer & Accessor Packing

Also called: GLB Serialization Packing, GLTF Packing

## Overview
Packs Gaussian Splatting attributes into GLTF buffer views and accessors, enforcing 4-byte alignment and handling component types for GLB serialization [S1, unofficial].

## How it works
**Inputs:** Gaussian attributes (positions, scales, rotations, SH coefficients, opacity) in host memory arrays; configuration flags for normalization and min/max computation [S1, unofficial].
**Outputs:** A valid GLB file containing a JSON chunk and a BIN chunk with aligned buffer views [S1, unofficial].

**Data Structures:**
*   `GLTF_ACCESSOR_COMPONENTS`: Maps accessor types to component counts. SCALAR:1, VEC2:2, VEC3:3, VEC4:4, MAT2:4, MAT3:9, MAT4:16 [S1, unofficial].
*   `BufferView`: A slice of the binary buffer. Must be 4-byte aligned.
*   `Accessor`: Metadata describing the data type, count, and component layout within a BufferView.

**Steps:**
1.  **Align Buffer Views:** For each buffer view, if `length % 4 != 0`, allocate `4 - (length % 4)` bytes of padding at the end [S1, unofficial].
2.  **Process Accessors:**
    *   **FLOAT (5126):** Convert array to `Float32Array`. If count is 0, set count to `array.length / comps`. Compute min/max per component if requested [S1, unofficial].
    *   **UNSIGNED_BYTE (5121):** Convert to `Uint8Array`. Set min=[0], max=[255] if requested. Apply normalization flag if set [S1, unofficial].
3.  **Assemble GLB:**
    *   Calculate binary padding length: `binPadLength = pad4Length(byteLength)` [S1, unofficial].
    *   Calculate JSON padding length: `jsonPadLength = pad4Length(jsonChunk.length)` [S1, unofficial].
    *   Compute total file length: `totalLen = 12 + 8 + jsonDataLength + 8 + binDataLength` [S1, unofficial].
    *   Write GLB header: 12 bytes containing magic 'glTF', version 2, and total length [S1, unofficial].
    *   Write JSON chunk header: 8 bytes containing JSON data length and magic 'JSON' [S1, unofficial].
    *   Write JSON data, then JSON padding (if >0) [S1, unofficial].
    *   Write BIN chunk header: 8 bytes containing binary data length, magic 'BIN', and a null padding byte at index 7 [S1, unofficial].
    *   Write binary buffer parts, then binary padding (if >0) [S1, unofficial].
    *   Write all chunks sequentially to the file descriptor [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pad4_length(length):
    """Returns padding bytes needed to align to 4-byte boundary."""
    remainder = length % 4
    return 0 if remainder == 0 else 4 - remainder

def pack_uint32_le(v):
    """Packs an integer into 4 bytes little-endian."""
    return bytes([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF])

def pack_gaussian_to_glb(positions, scales, quats, opacities, sh_coeffs, json_data):
    """
    Packs Gaussian attributes into a GLB file.
    Assumes positions, scales, quats, opacities, sh_coeffs are lists of floats.
    json_data is a dict or list.
    """
    import array
    import json

    # Helper to convert float list to little-endian bytes
    def floats_to_bytes(arr):
        return array.array('f', arr).tobytes()

    # Step 2: Process Accessors (conceptual)
    # Convert arrays to typed buffers (Float32Array/Uint8Array).
    # If count is 0, set count to array.length / comps.
    # Compute min/max per component if requested.
    # Apply normalization flag if set.

    # 1. Create binary buffer from attributes
    binary_parts = []
    binary_parts.append(floats_to_bytes(positions))
    binary_parts.append(floats_to_bytes(scales))
    binary_parts.append(floats_to_bytes(quats))
    binary_parts.append(floats_to_bytes(opacities))
    binary_parts.append(floats_to_bytes(sh_coeffs))

    bin_data = b''.join(binary_parts)
    bin_data_length = len(bin_data)

    # 2. Align binary data
    bin_pad_length = pad4_length(bin_data_length)
    if bin_pad_length > 0:
        bin_data += b'\x00' * bin_pad_length
    bin_data_length_aligned = bin_data_length + bin_pad_length

    # 3. Prepare JSON chunk
    json_chunk = json.dumps(json_data).encode('utf-8')
    json_data_length = len(json_chunk)
    json_pad_length = pad4_length(json_data_length)
    if json_pad_length > 0:
        json_chunk += b' ' * json_pad_length
    json_data_length_aligned = json_data_length + json_pad_length

    # 4. Compute total length
    total_len = 12 + 8 + json_data_length_aligned + 8 + bin_data_length_aligned

    # 5. Write GLB Header
    magic = b'glTF'
    version = 2
    header = magic + pack_uint32_le(version) + pack_uint32_le(total_len)

    # 6. Write JSON Chunk
    json_chunk_header = pack_uint32_le(json_data_length) + b'JSON'

    # 7. Write BIN Chunk
    bin_chunk_header = pack_uint32_le(bin_data_length) + b'BIN\x00'

    # 8. Assemble file
    file_data = header + json_chunk_header + json_chunk + bin_chunk_header + bin_data

    return file_data
```

**Parameters:**
*   `alignment`: Always 4 bytes for GLB [S1, unofficial].
*   `component_type`: FLOAT (5126) or UNSIGNED_BYTE (5121) [S1, unofficial].

**Edge Cases:**
*   **Zero Count:** If accessor count is 0, set count to `array.length / comps` [S1, unofficial].
*   **Alignment:** Failure to pad buffer views or chunks to 4-byte boundaries results in invalid GLB files [S1, unofficial].

## Subtopics

### 3DGS GLTF Extension Structure
Defines the GLTF primitive attributes and extensions required to serialize compressed 3D Gaussian Splatting data for 3D Tiles [S1, unofficial]. It sets `extensionsUsed` to `KHR_gaussian_splatting`, `KHR_gaussian_splatting_compression_spz_2`, and `KHR_materials_unlit`, and `extensionsRequired` to `KHR_gaussian_splatting` and `KHR_gaussian_splatting_compression_spz_2` [S1, unofficial]. It attaches SPZ compressed stream bytes to a buffer view and references it in the `KHR_gaussian_splatting_compression_spz_2` extension [S1, unofficial]. SH coefficient attributes are defined as `SH_DEGREE_1_COEF_0..2` (VEC4, FLOAT), `SH_DEGREE_2_COEF_0..4` (VEC4, FLOAT), and `SH_DEGREE_3_COEF_0..6` (VEC4, FLOAT) [S1, unofficial].

### GLB File Serialization
Focuses on the byte-level assembly of the GLB file. It calculates binary and JSON padding lengths using `pad4Length` [S1, unofficial]. It computes the total file length as `12 + 8 + jsonDataLength + 8 + binDataLength` [S1, unofficial]. It writes the GLB header (12 bytes: magic 'glTF', version 2, total length), JSON chunk header (8 bytes: JSON data length, magic 'JSON'), and BIN chunk header (8 bytes: binary data length, magic 'BIN', null padding byte at index 7) [S1, unofficial]. It assembles chunks in order: GLB header, JSON header, JSON data, JSON padding, BIN header, binary buffer parts, binary padding [S1, unofficial]. It writes all chunks sequentially using `writeAllBuffersSync` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Originated from the need to serialize 3D Gaussian Splatting data for web-based viewers and 3D Tiles [S1, unofficial]. The method is implemented in tools like the `3DGS-PLY-3DTiles-Converter` [S1, unofficial]. It builds on the GLTF 2.0 specification and the GLB binary format [S1, unofficial].

## Sources
[S1] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
