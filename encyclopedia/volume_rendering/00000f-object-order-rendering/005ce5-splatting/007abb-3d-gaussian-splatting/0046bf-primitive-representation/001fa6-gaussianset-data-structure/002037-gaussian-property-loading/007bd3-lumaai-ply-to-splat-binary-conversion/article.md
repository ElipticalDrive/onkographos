# LumaAI PLY to Splat Binary Conversion

Also called: convertLumaPlyToSplatData

## Overview
Converts a LumaAI Gaussian Splatting PLY file and its associated metadata JSON into a custom 32-byte-per-vertex binary layout expected by Babylon.js's `GaussianSplattingMesh` renderer [S1, unofficial]. It applies specific remapping, encoding, and quaternion-shuffling logic required by the Babylon.js rendering backend [S1, unofficial].

## How it works
**Inputs:**
- `data`: `ArrayBuffer` or byte sequence containing the LumaAI PLY file [S1, unofficial].
- `metadata`: Object containing `gaussians.bounds` with fields `xyz_min`, `xyz_max`, `scale_min`, `scale_max`, `f_dc_min`, `f_dc_max`, `opacity_min`, `opacity_max`, `rotation_min`, `rotation_max` (all arrays of 3 floats) [S1, unofficial].

**Outputs:**
- `ArrayBuffer`: The converted binary data [S1, unofficial].

**Data Structures:**
- **Output Layout (32 bytes per vertex):**
  - Bytes 0–11: Position (3 × `Float32`, little-endian) [S1, unofficial].
  - Bytes 12–23: Scale (3 × `Float32`, little-endian) [S1, unofficial].
  - Bytes 24–27: RGBA (4 × `Uint8Clamped`). R, G, B from SH coefficients; A from Opacity [S1, unofficial].
  - Bytes 28–31: Rotation (4 × `Uint8Clamped`, packed quaternion) [S1, unofficial].

**Constants:**
- `SH_C0 = 0.28209479177387814` [S1, unofficial].
- Header read limit: 10,240 bytes [S1, unofficial].

**Steps:**
1. **Header Parsing:**
   - Decode the first 10,240 bytes of `data` as UTF-8 [S1, unofficial].
   - Locate the delimiter `"end_header\n"` [S1, unofficial]. If not found or header is empty, return the original `data` buffer unchanged [S1, unofficial].
   - Extract vertex count $V$ using regex `/element vertex (\d+)\n/` [S1, unofficial]. Throw an error if missing [S1, unofficial].
   - Parse property definitions from lines starting with `"property "` [S1, unofficial]. Extract `type` and `name` [S1, unofficial].
   - Calculate `rowOffset` (stride in source PLY) by summing type sizes: `double`=8, `int`/`uint`/`float`=4, `short`/`ushort`=2, `uchar`=1 [S1, unofficial]. Store property metadata (`name`, `type`, `offset`) in a list [S1, unofficial].

2. **Vertex Conversion:**
   - Create output buffer of size $V \times 32$ [S1, unofficial].
   - For each vertex $i$ from 0 to $V-1$:
     - Create typed arrays for the current vertex in the output buffer:
       - `position`: `Float32Array` at offset 0 [S1, unofficial].
       - `scale`: `Float32Array` at offset 12 [S1, unofficial].
       - `rgba`: `Uint8ClampedArray` at offset 24 [S1, unofficial].
       - `rot`: `Uint8ClampedArray` at offset 28 [S1, unofficial].
     - Initialize temporary rotation floats `r0=255, r1=0, r2=0, r3=0` [S1, unofficial].
     - For each property in the parsed list:
       - Read raw value from `data` using `DataView` at `property.offset + i * rowOffset` [S1, unofficial].
       - If type is `ushort`, read as `Uint16` (little-endian) [S1, unofficial]. If `uchar`, read as `Uint8` [S1, unofficial].
       - Apply linear remapping to the source range defined in `metadata`:
         $$v_{dst} = \frac{v_{src} - srcMin}{srcMax - srcMin} \times (dstMax - dstMin) + dstMin$$
         where $srcMin, srcMax$ come from metadata bounds, and $dstMin=0, dstMax=1$ for intermediate processing [S1, unofficial].
       - Process based on property name:
         - **Position (x, y, z):** Store `remapped` value directly into `position[0..2]` [S1, unofficial].
         - **Scale (scale_0, scale_1, scale_2):** Apply exponential function: $s = \exp(v_{remapped})$ [S1, unofficial]. Store into `scale[0..2]` [S1, unofficial].
         - **RGB (red, green, blue):** Store raw `value` directly into `rgba[0..2]` without remapping [S1, unofficial].
         - **SH Coefficients (f_dc_0, f_dc_1, f_dc_2):** Remap using metadata bounds, then encode:
           $$c = (0.5 + SH\_C0 \times v_{remapped}) \times 255$$
           Store into `rgba[0..2]` [S1, unofficial].
         - **SH Coefficient (f_dc_3):** Do **not** remap [S1, unofficial]. Use raw `value`:
           $$c = (0.5 + SH\_C0 \times v_{src}) \times 255$$
           Store into `rgba[3]` [S1, unofficial].
         - **Opacity:** Remap using metadata bounds, apply sigmoid, then scale:
           $$o = \frac{1}{1 + e^{-v_{remapped}}} \times 255$$
           Store into `rgba[3]` [S1, unofficial].
         - **Rotation (rot_0, rot_1, rot_2, rot_3):** Remap using metadata bounds [S1, unofficial]. Store results in temporary floats `r0, r1, r2, r3` [S1, unofficial].

3. **Quaternion Packing:**
   - After processing all properties for a vertex, construct a quaternion [S1, unofficial].
   - Babylon.js `Quaternion` constructor expects order `(x, y, z, w)` [S1, unofficial]. The source properties are `rot_0, rot_1, rot_2, rot_3` [S1, unofficial].
   - Shuffle order: Assign `r1` to x, `r2` to y, `r3` to z, `r0` to w [S1, unofficial].
   - Normalize the quaternion [G].
   - Pack each component $q_{comp}$ into uint8:
     $$q_{packed} = \text{clamp}(q_{comp} \times 128 + 128, 0, 255)$$
   - Store packed components into `rot[0..3]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import re

def convert_luma_ply_to_splat(data: bytes, metadata: dict) -> bytes:
    # 1. Header Parsing
    header_bytes = data[:10240]
    header_text = header_bytes.decode('utf-8')
    
    end_header_marker = "end_header\n"
    end_index = header_text.find(end_header_marker)
    
    if end_index < 0 or not header_text:
        return data  # Return original if invalid header

    # Extract vertex count
    match = re.search(r"element vertex (\d+)\n", header_text)
    if not match:
        raise ValueError("cannot parse vertex count from header!")
    vertex_count = int(match.group(1))

    # Parse properties
    type_sizes = {
        "double": 8, "int": 4, "uint": 4, "float": 4,
        "short": 2, "ushort": 2, "uchar": 1
    }
    
    properties = []
    row_offset = 0
    header_lines = header_text[:end_index].split("\n")
    
    for line in header_lines:
        if line.startswith("property "):
            parts = line.split(" ")
            p_type = parts[1]
            p_name = parts[2]
            if p_type not in type_sizes:
                raise ValueError(f"Unsupported property type: {p_type}")
            properties.append({"name": p_name, "type": p_type, "offset": row_offset})
            row_offset += type_sizes[p_type]

    # 2. Data Conversion
    SH_C0 = 0.28209479177387814
    bounds = metadata["gaussians"]["bounds"]
    
    def remap(val, src_min, src_max, dst_min, dst_max):
        return ((val - src_min) / (src_max - src_min)) * (dst_max - dst_min) + dst_min

    def clamp(val, min_val, max_val):
        return max(min_val, min(max_val, val))

    output_buffer = bytearray(vertex_count * 32)
    header_end_offset = end_index + len(end_header_marker)
    
    for i in range(vertex_count):
        base_offset = header_end_offset + i * row_offset
        
        # Temporary rotation vars
        r0 = 255.0
        r1 = 0.0
        r2 = 0.0
        r3 = 0.0
        
        for prop in properties:
            # Read raw value
            if prop["type"] == "ushort":
                val = int.from_bytes(data[base_offset + prop["offset"]:base_offset + prop["offset"] + 2], byteorder='little')
            elif prop["type"] == "uchar":
                val = data[base_offset + prop["offset"]]
            else:
                continue
            
            # Process based on name
            if prop["name"] in ("x", "y", "z"):
                idx = {"x": 0, "y": 1, "z": 2}[prop["name"]]
                pos_val = remap(val, bounds["xyz_min"][idx], bounds["xyz_max"][idx], 0, 1)
                output_buffer[i * 32 + idx:(i * 32 + idx) + 4] = pos_val.to_bytes(4, byteorder='little', signed=True)
                
            elif prop["name"] in ("scale_0", "scale_1", "scale_2"):
                idx = int(prop["name"][-1])
                scale_val = remap(val, bounds["scale_min"][idx], bounds["scale_max"][idx], 0, 1)
                scl_val = math.exp(scale_val)
                output_buffer[i * 32 + 12 + idx:(i * 32 + 12 + idx) + 4] = scl_val.to_bytes(4, byteorder='little', signed=True)
                
            elif prop["name"] in ("red", "green", "blue"):
                idx = {"red": 0, "green": 1, "blue": 2}[prop["name"]]
                output_buffer[i * 32 + 24 + idx] = val
                
            elif prop["name"] in ("f_dc_0", "f_dc_1", "f_dc_2"):
                idx = int(prop["name"][-1])
                sh_val = remap(val, bounds["f_dc_min"][idx], bounds["f_dc_max"][idx], 0, 1)
                rgba_val = (0.5 + SH_C0 * sh_val) * 255
                output_buffer[i * 32 + 24 + idx] = int(clamp(rgba_val, 0, 255))
                
            elif prop["name"] == "f_dc_3":
                sh_val = (0.5 + SH_C0 * val) * 255
                output_buffer[i * 32 + 27] = int(clamp(sh_val, 0, 255))
                
            elif prop["name"] == "opacity":
                op_val = remap(val, bounds["opacity_min"][0], bounds["opacity_max"][0], 0, 1)
                rgba_val = (1 / (1 + math.exp(-op_val))) * 255
                output_buffer[i * 32 + 27] = int(clamp(rgba_val, 0, 255))
                
            elif prop["name"] in ("rot_0", "rot_1", "rot_2", "rot_3"):
                idx = int(prop["name"][-1])
                rot_val = remap(val, bounds["rotation_min"][idx], bounds["rotation_max"][idx], 0, 1)
                if idx == 0: r0 = rot_val
                elif idx == 1: r1 = rot_val
                elif idx == 2: r2 = rot_val
                elif idx == 3: r3 = rot_val

        # Quaternion Packing
        q_x, q_y, q_z, q_w = r1, r2, r3, r0
        norm = math.sqrt(q_x**2 + q_y**2 + q_z**2 + q_w**2)
        if norm > 0:
            q_x /= norm
            q_y /= norm
            q_z /= norm
            q_w /= norm
            
        output_buffer[i * 32 + 28] = int(clamp(q_x * 128 + 128, 0, 255))
        output_buffer[i * 32 + 29] = int(clamp(q_y * 128 + 128, 0, 255))
        output_buffer[i * 32 + 30] = int(clamp(q_z * 128 + 128, 0, 255))
        output_buffer[i * 32 + 31] = int(clamp(q_w * 128 + 128, 0, 255))

    return bytes(output_buffer)
```

**Edge Cases and Pitfalls:**
- **Missing Header:** If `"end_header\n"` is not found, the function returns the original unmodified buffer instead of throwing an error [S1, unofficial].
- **Quaternion Order:** The source PLY stores rotation as `rot_0` to `rot_3` [S1, unofficial]. The Babylon.js `Quaternion` constructor expects `(x, y, z, w)` [S1, unofficial]. The implementation must shuffle the order to `(r1, r2, r3, r0)` before normalization and packing [S1, unofficial].
- **f_dc_3 Exception:** Unlike `f_dc_0` to `f_dc_2`, `f_dc_3` is **not** remapped using metadata bounds; it uses the raw source value [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(V \times P)$, where $V$ is the vertex count and $P$ is the number of properties per vertex [S1, unofficial].
- **Memory Complexity:** $O(V \times 32)$ bytes for the output buffer [S1, unofficial].
- **Strengths:** Optimized specifically for the LumaAI export format and Babylon.js consumption, handling the specific SH and quaternion encodings required by that stack [S1, unofficial].
- **Limitations:** Tightly coupled to Babylon.js quaternion conventions and LumaAI metadata structure [S1, unofficial]. Not a general-purpose PLY parser [S1, unofficial].

## Background
This method is part of the `luma-splatting-for-babylonjs` project, an unofficial integration of LumaAI Gaussian Splatting data into the Babylon.js 3D engine [S1, unofficial]. It adapts the original `gsplat.js` loader logic to handle LumaAI's specific PLY structure, which differs from the standard INRIA format [S1, unofficial].

## Sources
[S1] drumath2237/luma-splatting-for-babylonjs, https://github.com/drumath2237/luma-splatting-for-babylonjs, fetched 2026-11-04 (unofficial)
