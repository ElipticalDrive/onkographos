# PLY to SPLAT Conversion

Also called: Gaussian .splat Export, PLY to Splat Layout Converter, processPlyBuffer

## Overview
This method converts a verified 3D Gaussian Splatting scene stored in an on-disk PLY file into the compact 32-byte-per-Gaussian `.splat` binary format, compatible with standard Gaussian viewers such as `antimatter15/splat` [S1, unofficial]. It performs a strict format conversion that includes spherical harmonic degree-0 to RGB color conversion, scale exponentiation, sigmoid opacity mapping, and quaternion normalization [S1, S3, unofficial]. Some implementations additionally sort the splats by importance (size multiplied by opacity) to optimize view-dependent rendering, while others preserve the original vertex order [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A binary little-endian PLY file containing 3D Gaussian splats. The file must contain vertex properties for position (`x`, `y`, `z`), and optionally `scale_0`, `scale_1`, `scale_2`, `opacity`, `rot_0`..`rot_3`, and `f_dc_0`..`f_dc_2` (SH coefficients) or `red`, `green`, `blue` [S1, S2, S3, unofficial].
- **Output:** A binary buffer or file in `.splat` format, consisting of 32-byte records per Gaussian [S1, S3, unofficial].

**Data Structures:**
The output `.splat` format uses a fixed stride of 32 bytes per splat, stored in little-endian byte order [S1, S3, unofficial]:
- Bytes 0–11: Position (`x`, `y`, `z`) as three `float32` values [S3, unofficial].
- Bytes 12–23: Scales (`scale_x`, `scale_y`, `scale_z`) as three `float32` values (exponentiated from log-space if present) [S3, unofficial].
- Bytes 24–27: Color/Opacity as four `uint8` values (RGBA) [S3, unofficial]. Red, Green, and Blue are derived from SH degree-0 coefficients or raw color attributes, and Alpha is derived from a sigmoid of the raw opacity value [S2, S3, unofficial].
- Bytes 28–31: Rotation as four `uint8` values (quaternion `w`, `x`, `y`, `z` mapped from normalized range [-1, 1] to [0, 255]) [S3, unofficial].

**Steps:**
1. **Header Parsing:** Read the PLY header to locate the `end_header` marker [S3, unofficial]. Verify the format is `binary_little_endian` [S3, unofficial]. Extract the vertex count and property definitions (name, type, offset) [S2, S3, unofficial].
2. **Validation:** Ensure the file is not corrupted, does not contain list properties, and matches the expected SHA-256 hash if verification is enabled [S1, S3, unofficial].
3. **Data Extraction:** Create a `DataView` over the binary data starting after the header [S2, unofficial]. Map PLY types (e.g., `float`, `int`) to `DataView` getter methods (`getFloat32`, `getInt32`) [S2, S3, unofficial].
4. **Importance Calculation (Optional Sorting):** If `scale_0` exists, calculate importance for each vertex: $I = \text{size} \times \alpha$, where $\text{size} = e^{\text{scale}_0} e^{\text{scale}_1} e^{\text{scale}_2}$ and $\alpha = \frac{1}{1 + e^{-\text{opacity}}}$ [S2, unofficial]. Sort vertex indices by importance in descending order [S2, unofficial].
5. **Property Conversion:** For each vertex (in sorted or original order):
   - **Position:** Read `x`, `y`, `z` as `float32` [S3, unofficial].
   - **Scales:** If `scale_0` exists, compute $s_i = e^{\text{scale}_i}$ for $i \in \{0, 1, 2\}$ [S1, S3, unofficial]. If `scale_0` is missing (plain point cloud, e.g., COLMAP), compute the median distance $d_{\text{median}}$ from the median point across a sample of vertices [S3, unofficial]. Set uniform scale $s = \max(10^{-6}, d_{\text{median}} \cdot 0.004)$ [S3, unofficial].
   - **Color:** If `f_dc_0` exists, compute RGB using $C = \text{clamp255}((0.5 + \text{SH\_C0} \cdot f_{\text{dc}}) \cdot 255)$, where $\text{SH\_C0} = 0.28209479177387814$ [S3, unofficial]. If `f_dc_0` is missing, read `red`, `green`, `blue` directly [S2, S3, unofficial].
   - **Opacity:** If `opacity` exists, compute $\alpha = \text{clamp255}(255 / (1 + e^{-\text{opacity}}))$ [S3, unofficial]. If `opacity` is missing, set $\alpha = 255$ [S2, S3, unofficial].
   - **Rotation:** Read `rot_0`..`rot_3`. Normalize the quaternion: $q_{\text{norm}} = q / \|q\|$ [S1, unofficial]. If $\|q\| \approx 0$, default to identity $[1, 0, 0, 0]$ [S3, unofficial]. Map to `uint8`: $q_{\text{uint8}} = \text{clamp255}(q_{\text{norm}} \cdot 128 + 128)$ [S3, unofficial]. If `scale_0` is missing, set rotation to $[255, 0, 0, 0]$ (identity) [S2, unofficial].
6. **Output:** Write the 32-byte records to the output buffer/file in little-endian order [S1, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import re
import struct

SH_C0 = 0.28209479177387814
ROW_BYTES = 32

def clamp255(v):
    return max(0, min(255, int(v)))

def parse_ply_to_splat(ply_buffer):
    # 1. Parse Header
    header_end = ply_buffer.find(b'end_header')
    if header_end < 0:
        raise ValueError("Invalid PLY: no end_header")
    
    header_text = ply_buffer[:header_end].decode('ascii')
    if 'binary_little_endian' not in header_text:
        raise ValueError("Only binary_little_endian PLY is supported")
    
    vertex_count_match = re.search(r'element vertex (\d+)', header_text)
    if not vertex_count_match:
        raise ValueError("Invalid PLY: no vertex count")
    vertex_count = int(vertex_count_match.group(1))
    
    # Parse properties
    props = {}
    row_offset = 0
    for line in header_text.split('\n'):
        if line.startswith('property '):
            parts = line.split()
            ptype = parts[1]
            pname = parts[2]
            
            if ptype == 'float':
                size = 4
                getter = lambda dv, off: struct.unpack_from('<f', dv, off)[0]
            elif ptype == 'double':
                size = 8
                getter = lambda dv, off: struct.unpack_from('<d', dv, off)[0]
            elif ptype == 'int':
                size = 4
                getter = lambda dv, off: struct.unpack_from('<i', dv, off)[0]
            elif ptype == 'uint':
                size = 4
                getter = lambda dv, off: struct.unpack_from('<I', dv, off)[0]
            elif ptype == 'short':
                size = 2
                getter = lambda dv, off: struct.unpack_from('<h', dv, off)[0]
            elif ptype == 'ushort':
                size = 2
                getter = lambda dv, off: struct.unpack_from('<H', dv, off)[0]
            elif ptype == 'uchar':
                size = 1
                getter = lambda dv, off: struct.unpack_from('<B', dv, off)[0]
            else:
                raise ValueError(f"Unsupported PLY type: {ptype}")
            
            props[pname] = {'offset': row_offset, 'size': size, 'getter': getter}
            row_offset += size
    
    if 'x' not in props or 'y' not in props or 'z' not in props:
        raise ValueError("PLY missing position properties")
    
    # 2. Calculate Importance for Sorting (if scales exist)
    has_scale = 'scale_0' in props
    indices = list(range(vertex_count))
    
    if has_scale:
        importance = []
        for i in range(vertex_count):
            base = i * row_offset
            scale_0 = props['scale_0']['getter'](ply_buffer, base + props['scale_0']['offset'])
            scale_1 = props['scale_1']['getter'](ply_buffer, base + props['scale_1']['offset'])
            scale_2 = props['scale_2']['getter'](ply_buffer, base + props['scale_2']['offset'])
            size = math.exp(scale_0) * math.exp(scale_1) * math.exp(scale_2)
            
            opacity_raw = props['opacity']['getter'](ply_buffer, base + props['opacity']['offset']) if 'opacity' in props else 0.0
            opacity = 1.0 / (1.0 + math.exp(-opacity_raw))
            
            importance.append(size * opacity)
        
        indices.sort(key=lambda i: importance[i], reverse=True)
    
    # 3. Handle Plain Point Clouds (No Scale)
    uniform_scale = 0.01
    if not has_scale:
        sample_size = min(vertex_count, 20000)
        step = vertex_count / sample_size
        
        xs = sorted([props['x']['getter'](ply_buffer, i * row_offset + props['x']['offset']) for i in range(0, vertex_count, int(step))])
        ys = sorted([props['y']['getter'](ply_buffer, i * row_offset + props['y']['offset']) for i in range(0, vertex_count, int(step))])
        zs = sorted([props['z']['getter'](ply_buffer, i * row_offset + props['z']['offset']) for i in range(0, vertex_count, int(step))])
        
        med_x = xs[len(xs) // 2]
        med_y = ys[len(ys) // 2]
        med_z = zs[len(zs) // 2]
        
        distances = []
        for i in range(0, vertex_count, int(step)):
            x = props['x']['getter'](ply_buffer, i * row_offset + props['x']['offset'])
            y = props['y']['getter'](ply_buffer, i * row_offset + props['y']['offset'])
            z = props['z']['getter'](ply_buffer, i * row_offset + props['z']['offset'])
            dist = math.sqrt((x - med_x)**2 + (y - med_y)**2 + (z - med_z)**2)
            distances.append(dist)
        
        distances.sort()
        median_dist = distances[len(distances) // 2]
        uniform_scale = max(1e-6, median_dist * 0.004)

    # 4. Build Output Buffer
    output = bytearray(vertex_count * ROW_BYTES)
    f32_view = memoryview(output).cast('f')
    u8_view = memoryview(output).cast('B')
    
    has_sh = 'f_dc_0' in props
    
    for idx, i in enumerate(indices):
        base = i * row_offset
        out_idx = idx * ROW_BYTES
        
        # Position
        f32_view[out_idx + 0] = props['x']['getter'](ply_buffer, base + props['x']['offset'])
        f32_view[out_idx + 1] = props['y']['getter'](ply_buffer, base + props['y']['offset'])
        f32_view[out_idx + 2] = props['z']['getter'](ply_buffer, base + props['z']['offset'])
        
        # Scales
        if has_scale:
            f32_view[out_idx + 3] = math.exp(props['scale_0']['getter'](ply_buffer, base + props['scale_0']['offset']))
            f32_view[out_idx + 4] = math.exp(props['scale_1']['getter'](ply_buffer, base + props['scale_1']['offset']))
            f32_view[out_idx + 5] = math.exp(props['scale_2']['getter'](ply_buffer, base + props['scale_2']['offset']))
        else:
            f32_view[out_idx + 3] = uniform_scale
            f32_view[out_idx + 4] = uniform_scale
            f32_view[out_idx + 5] = uniform_scale
            
        # Color and Opacity
        rgba_offset = out_idx + 24
        
        if has_sh:
            f_dc_0 = props['f_dc_0']['getter'](ply_buffer, base + props['f_dc_0']['offset'])
            f_dc_1 = props['f_dc_1']['getter'](ply_buffer, base + props['f_dc_1']['offset'])
            f_dc_2 = props['f_dc_2']['getter'](ply_buffer, base + props['f_dc_2']['offset'])
            
            u8_view[rgba_offset + 0] = clamp255((0.5 + SH_C0 * f_dc_0) * 255)
            u8_view[rgba_offset + 1] = clamp255((0.5 + SH_C0 * f_dc_1) * 255)
            u8_view[rgba_offset + 2] = clamp255((0.5 + SH_C0 * f_dc_2) * 255)
        else:
            u8_view[rgba_offset + 0] = props['red']['getter'](ply_buffer, base + props['red']['offset']) if 'red' in props else 255
            u8_view[rgba_offset + 1] = props['green']['getter'](ply_buffer, base + props['green']['offset']) if 'green' in props else 255
            u8_view[rgba_offset + 2] = props['blue']['getter'](ply_buffer, base + props['blue']['offset']) if 'blue' in props else 255
            
        # Opacity
        if 'opacity' in props:
            op_raw = props['opacity']['getter'](ply_buffer, base + props['opacity']['offset'])
            u8_view[rgba_offset + 3] = clamp255(255 / (1 + math.exp(-op_raw)))
        else:
            u8_view[rgba_offset + 3] = 255
            
        # Rotation
        rot_offset = out_idx + 28
        qw = props['rot_0']['getter'](ply_buffer, base + props['rot_0']['offset']) if 'rot_0' in props else 1.0
        qx = props['rot_1']['getter'](ply_buffer, base + props['rot_1']['offset']) if 'rot_1' in props else 0.0
        qy = props['rot_2']['getter'](ply_buffer, base + props['rot_2']['offset']) if 'rot_2' in props else 0.0
        qz = props['rot_3']['getter'](ply_buffer, base + props['rot_3']['offset']) if 'rot_3' in props else 0.0
        
        q_norm = math.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
        if q_norm < 1e-6:
            q_norm = 1.0 # Default to identity if zero
            
        u8_view[rot_offset + 0] = clamp255((qw / q_norm) * 128 + 128)
        u8_view[rot_offset + 1] = clamp255((qx / q_norm) * 128 + 128)
        u8_view[rot_offset + 2] = clamp255((qy / q_norm) * 128 + 128)
        u8_view[rot_offset + 3] = clamp255((qz / q_norm) * 128 + 128)
        
    return bytes(output)
```

**Parameters:**
- `SH_C0`: 0.28209479177387814 [S3, unofficial].
- `ROW_BYTES`: 32 [S3, unofficial].
- Uniform scale factor for point clouds: 0.004 * median distance [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Missing Scales:** If `scale_0` is absent, the method assumes a plain point cloud and applies uniform scaling based on scene extent [S3, unofficial].
- **Zero Quaternion:** If the quaternion norm is near zero, it defaults to identity $[1, 0, 0, 0]$ to prevent division by zero [S3, unofficial].
- **Corrupted Files:** The method rejects corrupted PLY files, zero quaternions, and extreme scale values to prevent partial output [S1, unofficial].
- **Format Support:** Only `binary_little_endian` PLY format is supported; other formats (ASCII, binary big-endian) throw an error [S3, unofficial].
- **List Properties:** PLY list properties on vertices are not supported and will throw an error [S3, unofficial].

## Subtopics

### [SURVEYOR PLY to SPLAT Converter](25420-surveyor-ply-to-splat-converter.md)
A high-performance, memory-efficient binary PLY parser that converts 3D Gaussian splat parameters into a chunked binary format, applying local referential mapping, floater pruning, anisotropic scale regularization, and SH_0 to RGB color conversion. Choose this when memory efficiency and preprocessing (pruning, regularization) are required over simple conversion.

## Operating characteristics
- **Time Complexity:** $O(N)$ for parsing and conversion, where $N$ is the number of vertices [S2, S3, unofficial]. Sorting adds $O(N \log N)$ if importance sorting is enabled [S2, unofficial].
- **Memory Complexity:** $O(N)$ for storing the input PLY data and the output `.splat` buffer [S1, S3, unofficial]. The output buffer is exactly $32 \times N$ bytes [S1, S3, unofficial].
- **Performance:** The conversion is CPU-based and can be performed in bounded batches to manage memory usage [S1, unofficial]. The use of `DataView` and typed arrays allows for efficient binary processing without intermediate object creation [S2, S3, unofficial].
- **Strengths:** Produces a compact, viewer-compatible format; handles missing properties gracefully; includes importance sorting for better rendering performance [S1, S2, unofficial].
- **Limitations:** Only supports binary little-endian PLY; does not support list properties; sorting is optional and may not be implemented in all variants [S3, unofficial].

## Background
The `.splat` format was popularized by the `antimatter15/splat` viewer, providing a simple, compact binary representation for 3D Gaussian splats [S1, unofficial]. The conversion method from PLY to `.splat` has been implemented in various open-source projects, including `splats` by saxenabhishek and `Video-to-3D-Gaussian-Splat` by bravaloss, often as part of a larger pipeline for loading and rendering Gaussian splat scenes [S2, S3, unofficial]. The specific `export_verified_gsplat_splat` function was introduced in the World Reconstruction Engine to provide a verified, secure export mechanism [S1, unofficial].

## Sources
[S1] [V2L18.3] Expose self-contained Gaussian viewer export bundle in reconstruction API, https://github.com/tobianahillel-afk/world-reconstruction-engine/pull/343/commits/0df5e27a1c2adcf3277ca17f1f2e43a7e0a78fb4, fetched 2026-11-08 (unofficial)
[S2] saxenabhishek/splats, https://github.com/saxenabhishek/splats, fetched 2026-12-26 (unofficial)
[S3] bravaloss/Video-to-3D-Gaussian-Splat, https://github.com/bravaloss/Video-to-3D-Gaussian-Splat, fetched 2026-12-26 (unofficial)
