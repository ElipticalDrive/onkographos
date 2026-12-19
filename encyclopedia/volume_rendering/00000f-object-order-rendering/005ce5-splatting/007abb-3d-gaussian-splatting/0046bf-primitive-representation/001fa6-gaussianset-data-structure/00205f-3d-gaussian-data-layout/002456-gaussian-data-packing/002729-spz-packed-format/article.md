# SPZ Packed Format

Also called: NGSP, Niantic Gaussian Packed

## Overview
SPZ Packed Format is a binary format for storing 3D Gaussian splats with low-precision, non-interleaved storage, using ZSTD compression and supporting variable spherical harmonics (SH) degrees up to 4 [S1, unofficial]. It is distinguished from earlier SPZ versions (1–3) by using one ZSTD stream per attribute instead of a single gzip stream, and from generic PLY parsers by its specific handling of quantized fields and coordinate system transformations [S1, unofficial].

## How it works
**Inputs:** A binary stream containing the SPZ file data [S1, unofficial].
**Outputs:** A `GaussianCloud` structure containing unpacked positions, rotations, scales, alphas, colors, and spherical harmonics (SH) coefficients [S1, unofficial].

**Data Structures:**
The format uses a header followed by parallel attribute buffers [S1, unofficial].

1.  **Header (`PackedGaussians`):**
    *   `version` (`uint32_t`): Format version. Default is `LATEST_SPZ_HEADER_VERSION` (4) [S1, unofficial].
    *   `numPoints` (`int32_t`): Number of Gaussian primitives [S1, unofficial].
    *   `shDegree` (`int32_t`): Degree of spherical harmonics (0–4) [S1, unofficial].
    *   `fractionalBits` (`int32_t`): Precision bits for position/scale quantization [S1, unofficial].
    *   `antialiased` (`bool`): Flag indicating antialiasing support [S1, unofficial].
    *   `usesQuaternionSmallestThree` (`bool`): Default `true` [S1, unofficial].
    *   `hadSkippedExtensions` (`bool`): Flag for unknown extensions [S1, unofficial].
    *   Data is stored in separate `std::vector<uint8_t>` buffers for positions, scales, rotations, alphas, colors, and SH [S1, unofficial].

2.  **Single Point View (`PackedGaussian`):**
    *   Represents a single Gaussian for indexing purposes (92 bytes for SH degree 4) [S1, unofficial]:
        *   `position`: `std::array<uint8_t, 9>` (3 floats, 3 bytes each) [S1, unofficial].
        *   `rotation`: `std::array<uint8_t, 4>` (4 bytes) [S1, unofficial].
        *   `scale`: `std::array<uint8_t, 3>` (3 bytes) [S1, unofficial].
        *   `color`: `std::array<uint8_t, 3>` (3 bytes) [S1, unofficial].
        *   `alpha`: `uint8_t` [S1, unofficial].
        *   `shR`, `shG`, `shB`: `std::array<uint8_t, 24>` each (24 coefficients for degree 4) [S1, unofficial].

**Parameters:**
*   `SH_MAX_COEFFS`: 24 (for degree 4) [S1, unofficial].
*   `DEFAULT_SH1_BITS`: 5 (bits for first SH coefficient) [S1, unofficial].
*   `DEFAULT_SH_REST_BITS`: 4 (bits for remaining SH coefficients) [S1, unofficial].
*   `LATEST_SPZ_HEADER_VERSION`: 4 [S1, unofficial].
*   `MIN_ZSTD_SPZ_HEADER_VERSION`: 4 (minimum version supporting ZSTD) [S1, unofficial].
*   `MIN_SMALLEST_THREE_QUATERNIONS_VERSION`: 3 (minimum version using SmallestThree encoding) [S1, unofficial].

**Steps:**

1.  **Read Header:** Read the 4-byte magic number `0x5053474e` ("NGSP") and header fields [S1, unofficial]. If `version < MIN_ZSTD_SPZ_HEADER_VERSION`, decompression must be handled differently (e.g., gzip) [S1, unofficial].
2.  **Decompress Buffers:** Decompress each attribute buffer (positions, rotations, etc.) using ZSTD. The compression is applied per attribute, not to the entire file as a single stream [S1, unofficial].
3.  **Decode Positions:** Each position is 9 bytes (3 floats). Unquantize using `fractionalBits` [G].
4.  **Decode Rotations:** Depending on `version` and `usesQuaternionSmallestThree`:
    *   If `version >= MIN_SMALLEST_THREE_QUATERNIONS_VERSION` and `usesQuaternionSmallestThree` is true, use **SmallestThree** decoding [S1, unofficial].
    *   Otherwise, use **FirstThree** decoding [S1, unofficial].
5.  **Decode Scales:** Unquantize from uint8 to float using `fractionalBits` [G].
6.  **Decode Colors:** Unquantize from uint8 to float. Apply base color scale factor $C_{base} = C_{raw} \times 0.15$ [S1, unofficial].
7.  **Decode Alphas:** Unquantize from uint8 to float [G].
8.  **Decode SH Coefficients:** Unquantize uint8 values to float using $v = \frac{x - 128.0}{128.0}$ [S1, unofficial].
9.  **Apply Extensions:** If `hadSkippedExtensions` is true, parse optional extension blocks (e.g., `CoordinateSystemAdobe`, `SafeOrbitCameraAdobe`) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import math

def decode_spz(data: bytes):
    # 1. Read Header
    magic = struct.unpack('<I', data[0:4])[0]
    if magic != 0x5053474e:
        raise ValueError("Invalid SPZ magic number")
    
    version = struct.unpack('<I', data[4:8])[0]
    num_points = struct.unpack('<i', data[8:12])[0]
    sh_degree = struct.unpack('<i', data[12:16])[0]
    fractional_bits = struct.unpack('<i', data[16:20])[0]
    antialiased = bool(struct.unpack('<B', data[20:21])[0])
    uses_smallest_three = bool(struct.unpack('<B', data[21:22])[0])
    had_skipped_extensions = bool(struct.unpack('<B', data[22:23])[0])
    
    # [Comment] The sources do not specify the exact binary layout for attribute chunk headers or the ZSTD decompression call sequence. The implementer must parse the compressed chunks per attribute and decompress them to obtain the raw byte buffers.
    positions_raw = b""  # Obtained from ZSTD decompression of the positions chunk
    rotations_raw = b""  # Obtained from ZSTD decompression of the rotations chunk
    scales_raw = b""     # Obtained from ZSTD decompression of the scales chunk
    colors_raw = b""     # Obtained from ZSTD decompression of the colors chunk
    alphas_raw = b""     # Obtained from ZSTD decompression of the alphas chunk
    sh_raw = b""         # Obtained from ZSTD decompression of the SH chunk
    
    positions = decode_positions(positions_raw, fractional_bits)
    rotations = decode_rotations(rotations_raw, version, uses_smallest_three)
    scales = decode_scales(scales_raw, fractional_bits)
    colors = decode_colors(colors_raw)
    alphas = decode_alphas(alphas_raw)
    sh_coeffs = decode_sh(sh_raw, sh_degree)
    
    return {
        "num_points": num_points,
        "positions": positions,
        "rotations": rotations,
        "scales": scales,
        "colors": colors,
        "alphas": alphas,
        "sh_coeffs": sh_coeffs
    }

def decode_positions(raw_bytes, fractional_bits):
    positions = []
    for i in range(0, len(raw_bytes), 9):
        x = decode_float_from_bytes(raw_bytes[i:i+3], fractional_bits)
        y = decode_float_from_bytes(raw_bytes[i+3:i+6], fractional_bits)
        z = decode_float_from_bytes(raw_bytes[i+6:i+9], fractional_bits)
        positions.append((x, y, z))
    return positions

def decode_rotations(raw_bytes, version, uses_smallest_three):
    rotations = []
    if version >= 3 and uses_smallest_three:
        for i in range(0, len(raw_bytes), 4):
            comp = struct.unpack('<I', raw_bytes[i:i+4])[0]
            i_largest = comp >> 30
            rotation = [0.0] * 4
            sum_squares = 0.0
            temp_comp = comp
            
            for j in range(3, -1, -1):
                if j != i_largest:
                    mag = temp_comp & 0x1FF
                    negbit = (temp_comp >> 9) & 1
                    temp_comp >>= 10
                    
                    val = math.sqrt(0.5) * mag / 511.0
                    if negbit:
                        val = -val
                    rotation[j] = val
                    sum_squares += val * val
            
            rotation[i_largest] = math.sqrt(max(0.0, 1.0 - sum_squares))
            
            # [G] Apply coordinate system flip to first 3 components if required by extensions.
            flip_q = 1.0 
            rotation[0] *= flip_q
            rotation[1] *= flip_q
            rotation[2] *= flip_q
            
            # [Comment] If c.rotFlipQFunc exists, call it here. Not specified in sources.
            
            rotations.append(rotation)
    else:
        for i in range(0, len(raw_bytes), 3):
            x = (raw_bytes[i] / 127.5) - 1.0
            y = (raw_bytes[i+1] / 127.5) - 1.0
            z = (raw_bytes[i+2] / 127.5) - 1.0
            
            flip_q = 1.0
            x *= flip_q
            y *= flip_q
            z *= flip_q
            
            w = math.sqrt(max(0.0, 1.0 - (x*x + y*y + z*z)))
            rotations.append([x, y, z, w])
            
    return rotations

def decode_scales(raw_bytes, fractional_bits):
    scales = []
    for i in range(0, len(raw_bytes), 3):
        x = decode_float_from_bytes(raw_bytes[i:i+3], fractional_bits)
        y = decode_float_from_bytes(raw_bytes[i+3:i+6], fractional_bits)
        z = decode_float_from_bytes(raw_bytes[i+6:i+9], fractional_bits)
        scales.append((x, y, z))
    return scales

def decode_colors(raw_bytes):
    colors = []
    for i in range(0, len(raw_bytes), 3):
        r = raw_bytes[i] * 0.15
        g = raw_bytes[i+1] * 0.15
        b = raw_bytes[i+2] * 0.15
        colors.append((r, g, b))
    return colors

def decode_alphas(raw_bytes):
    alphas = []
    for byte_val in raw_bytes:
        # [G] Alpha unquantization formula not given in sources; standard uint8 normalization is assumed.
        alphas.append(byte_val / 255.0)
    return alphas

def decode_sh(raw_bytes, sh_degree):
    coeffs = []
    for byte_val in raw_bytes:
        v = (byte_val - 128.0) / 128.0
        coeffs.append(v)
    return coeffs

def decode_float_from_bytes(bytes_3, fractional_bits):
    val = (bytes_3[0] << 16) | (bytes_3[1] << 8) | bytes_3[2]
    # [G] Position/scale unquantization uses fractionalBits for fixed-point scaling.
    return val / (1 << fractional_bits)
```

**Edge Cases and Pitfalls:**
*   **Quaternion Reconstruction:** The fourth component is derived from the unit-length constraint. If numerical error causes $1 - \sum_{i=0}^{2} r_i^2 < 0$, `std::max(0.0f, ...)` ensures the sqrt argument is non-negative [S1, unofficial].
*   **WASM Memory View:** In JavaScript/WebAssembly environments, the typed memory view must be consumed immediately because it detaches if any subsequent WASM allocation grows the heap [S1, unofficial].
*   **Coordinate Systems:** Extensions like `CoordinateSystemAdobe` may require flipping quaternion components or axes. Check `hadSkippedExtensions` and parse extensions if present [S1, unofficial].

## Subtopics

### [SPZ v4 Format Parsing](7954-spz-v4-format-parsing.md)
SPZ v4 format parsing is the method for decoding binary `.spz` files containing compressed 3D Gaussian splat data into a `SplatCloud` structure. It solves the problem of loading high-fidelity Gaussian splat captures in environments lacking native system-level decompression libraries, such as web browsers, by using a built-in ZSTD decoder instead of native gzip. It is distinguished from earlier SPZ versions (1–3) by using one ZSTD stream per attribute instead of a single gzip stream, and from generic PLY parsers by its specific handling of quantized fields and coordinate system transformations.

## Operating characteristics

## Background
The SPZ format was developed by Niantic Labs [S1, unofficial]. Version 4 introduced ZSTD compression per attribute [S1, unofficial]. Version 3 introduced SmallestThree quaternion encoding [S1, unofficial].

## Sources
[S1] nianticlabs/spz, https://github.com/nianticlabs/spz, fetched 2026-10-27 (unofficial)
