# Gaussian Property Loading

Also called: PLY Property Loading with Fallbacks, PLY Gaussian Loading, PLY Stream Parsing, PLY Parser

## Overview
Gaussian Property Loading is the method for ingesting 3D Gaussian Splatting scene data from Polygon File Format (PLY) files and decoding raw vertex properties into the explicit mathematical parameters (position, scale, rotation, opacity, and spherical harmonics) required by the rasterization pipeline [S1, unofficial][S2, unofficial]. It solves the problem of converting the standardized, often compressed or logarithmically encoded PLY storage format into the structured `GaussianSet` representation [S1, unofficial][S2, unofficial]. It differs from its siblings by focusing on the initial ingestion and decoding of the PLY file into the `GaussianData` structure, whereas [Coordinate System Conversion for Gaussian Splats](3935-coordinate-system-conversion-for-gaussian-splats.md) handles spatial alignment and [INRIA V1 PLY Splat Parsing](6822-inria-v1-ply-splat-parsing.md) addresses specific legacy format variations [S1, unofficial][S2, unofficial].

## How it works
**Inputs:** A PLY file (ASCII or binary, little/big endian) containing vertex elements with properties for position, scale, rotation, opacity, and spherical harmonics (SH) or RGB color [S5, unofficial][S6, unofficial].
**Outputs:** A contiguous array or list of Gaussian objects containing decoded means, normalized quaternions, exponential scales, sigmoid opacities, and SH coefficients [S2, unofficial][S4, unofficial].

**Data Structures:**
The packed Gaussian structure in memory typically consists of:
1. `position`: 3 floats (x, y, z).
2. `logScale`: 3 floats (log of scale factors).
3. `rotQuat`: 4 floats (quaternion components w, x, y, z).
4. `opacityLogit`: 1 float (logit of opacity).
5. `shCoeffs`: A static array of `nShCoeffs` groups of 3 floats (RGB coefficients for each SH degree) [S2, unofficial].

**Numbered Steps:**

1. **File Ingestion:** Read the PLY file into memory [S5, unofficial][S2, unofficial]. Detect format (ASCII or binary) [S6, unofficial]. For binary files, load as a byte stream or `ArrayBuffer` [S2, unofficial].
2. **Header Parsing:** Parse the PLY header to identify the `vertex` element count and property definitions [S2, unofficial]. Map property names to their types (float, uchar, etc.) by reading chunks until `end_header` is found [S2, unofficial].
3. **Property Mapping & Fallbacks:** Identify the specific property names used in the file [S5, unofficial]. Apply fallback logic for compatibility: Scale tries `scale_0/1/2` then `scaling_0/1/2`; Rotation tries `rot_0..3` then `rotation_0..3`; Color/SH tries `f_dc_0/1/2` then `red/green/blue`; Opacity tries `opacity` [S5, unofficial].
4. **Data Extraction:** Extract raw values for each vertex [S2, unofficial]. Position maps `x, y, z` [S3, unofficial]. Scale applies exponential activation to log-scale values: $s = \exp(v)$ [S3, unofficial]. Rotation extracts quaternion components and normalizes: $q_{norm} = q / \|q\|$ [S4, unofficial]. Opacity applies sigmoid activation: $\alpha = \frac{1}{1 + e^{-v}}$ [S3, unofficial].
5. **Spherical Harmonics Processing:** Determine SH degree by counting properties starting with `f_rest_` [S2, unofficial]. Let $n_{rest}$ be this count. Calculate coefficients per color $n_{coeffs} = n_{rest} / 3$ [S2, unofficial]. The degree $L$ is derived from $n_{coeffs} = (L+1)^2 - 1$, so $L = \sqrt{n_{coeffs} + 1} - 1$ [S2, unofficial]. Map `f_dc_0/1/2` to the first 3 SH coefficients (DC term) [S3, unofficial]. Map `f_rest_*` properties to higher-order SH coefficients starting at index 3, sorted by integer suffix [S4, unofficial].
6. **DC Color Computation:** Compute the base color from the DC SH coefficients [S4, unofficial]. The DC coefficient $c_0$ relates to color $C$ by $C = c_0 \cdot C_0 + 0.5$, where $C_0 \approx 0.28209479177387814$ [S4, unofficial][S6, unofficial]. The final color is clamped: $C_{final} = \max(C \cdot C_0 + 0.5, 0)$ [S4, unofficial].
7. **Coordinate System Conversion (Optional):** If the PLY was generated in a different coordinate system, apply axis flips and rotations to positions and quaternions to align with the renderer's coordinate space [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import struct

def load_gaussians_from_ply(file_path):
    """
    Loads 3D Gaussian Splatting data from a PLY file.
    Returns a list of Gaussian dicts with keys: xyz, rot, scale, opacity, shs, dc_colours.
    """
    with open(file_path, 'rb') as f:
        content = f.read()
        
    # 1. Parse Header
    header_end = content.find(b'end_header')
    if header_end == -1:
        raise ValueError("Invalid PLY file: no end_header found")
    
    header_text = content[:header_end].decode('ascii')
    vertex_count = 0
    properties = [] # List of (type_str, name)
    
    for line in header_text.split('\n'):
        line = line.strip()
        if line.startswith('element vertex'):
            vertex_count = int(line.split()[2])
        elif line.startswith('property'):
            parts = line.split()
            properties.append((parts[1], parts[2]))
            
    # 2. Identify Property Names with Fallbacks
    pos_names = ['x', 'y', 'z']
    
    scale_names = []
    if 'scale_0' in [p[1] for p in properties]:
        scale_names = ['scale_0', 'scale_1', 'scale_2']
    elif 'scaling_0' in [p[1] for p in properties]:
        scale_names = ['scaling_0', 'scaling_1', 'scaling_2']
    else:
        raise ValueError("No scale properties found")
        
    rot_names = []
    if 'rot_0' in [p[1] for p in properties]:
        rot_names = ['rot_0', 'rot_1', 'rot_2', 'rot_3']
    elif 'rotation_0' in [p[1] for p in properties]:
        rot_names = ['rotation_0', 'rotation_1', 'rotation_2', 'rotation_3']
    else:
        raise ValueError("No rotation properties found")
        
    has_sh = False
    sh_dc_names = []
    rest_names = []
    total_sh_floats = 0
    
    if 'f_dc_0' in [p[1] for p in properties]:
        has_sh = True
        sh_dc_names = ['f_dc_0', 'f_dc_1', 'f_dc_2']
        rest_names = sorted([k for k, _ in properties if k.startswith('f_rest_')], key=lambda x: int(x.split('_')[1]))
        n_rest = len(rest_names)
        n_coeffs_per_color = n_rest / 3
        sh_degree = math.sqrt(n_coeffs_per_color + 1) - 1
        total_sh_floats = 3 * int((sh_degree + 1)**2)
    elif 'red' in [p[1] for p in properties]:
        has_sh = False
        sh_dc_names = ['red', 'green', 'blue']
        total_sh_floats = 3
    else:
        has_sh = False
        sh_dc_names = ['red', 'green', 'blue']
        total_sh_floats = 3
        
    opacity_name = 'opacity' if 'opacity' in [p[1] for p in properties] else None
        
    # 3. Build Property Offset Map
    # PLY binary properties are stored in the order declared in the header.
    # We calculate byte offsets based on type sizes.
    type_sizes = {'float': 4, 'uchar': 1, 'char': 1, 'short': 2, 'ushort': 2, 'int': 4, 'uint': 4, 'double': 8}
    prop_offsets = {}
    current_offset = 0
    for type_str, name in properties:
        prop_offsets[name] = current_offset
        current_offset += type_sizes.get(type_str, 4)
        
    # 4. Parse Data
    data_offset = header_end + len(b'end_header\n')
    gaussians = []
    
    for i in range(vertex_count):
        g = {}
        base_offset = data_offset + i * current_offset
        
        # Position
        x = struct.unpack_from('<f', content, base_offset + prop_offsets['x'])[0]
        y = struct.unpack_from('<f', content, base_offset + prop_offsets['y'])[0]
        z = struct.unpack_from('<f', content, base_offset + prop_offsets['z'])[0]
        g['xyz'] = [x, y, z]
        
        # Scale (Log scale -> exp)
        s0 = struct.unpack_from('<f', content, base_offset + prop_offsets[scale_names[0]])[0]
        s1 = struct.unpack_from('<f', content, base_offset + prop_offsets[scale_names[1]])[0]
        s2 = struct.unpack_from('<f', content, base_offset + prop_offsets[scale_names[2]])[0]
        g['scale'] = [math.exp(s0), math.exp(s1), math.exp(s2)]
        
        # Rotation (Quaternion -> normalize)
        w = struct.unpack_from('<f', content, base_offset + prop_offsets[rot_names[0]])[0]
        x_q = struct.unpack_from('<f', content, base_offset + prop_offsets[rot_names[1]])[0]
        y_q = struct.unpack_from('<f', content, base_offset + prop_offsets[rot_names[2]])[0]
        z_q = struct.unpack_from('<f', content, base_offset + prop_offsets[rot_names[3]])[0]
        norm = math.sqrt(w*w + x_q*x_q + y_q*y_q + z_q*z_q)
        g['rot'] = [w/norm, x_q/norm, y_q/norm, z_q/norm] if norm > 0 else [1.0, 0.0, 0.0, 0.0]
        
        # Opacity (Logit -> sigmoid)
        if opacity_name:
            op_logit = struct.unpack_from('<f', content, base_offset + prop_offsets[opacity_name])[0]
            g['opacity'] = 1.0 / (1.0 + math.exp(-op_logit))
        else:
            g['opacity'] = 1.0
            
        # SH / Color
        if has_sh:
            sh_data = []
            for name in sh_dc_names:
                val = struct.unpack_from('<f', content, base_offset + prop_offsets[name])[0]
                sh_data.append(val)
            for name in rest_names:
                val = struct.unpack_from('<f', content, base_offset + prop_offsets[name])[0]
                sh_data.append(val)
            g['shs'] = sh_data
            
            # DC Colour Computation
            C0 = 0.28209479177387814
            dc_vals = sh_data[:3]
            g['dc_colours'] = [max(v * C0 + 0.5, 0.0) for v in dc_vals]
        else:
            # RGB Fallback (uchar -> normalized float)
            r = struct.unpack_from('B', content, base_offset + prop_offsets['red'])[0] / 255.0
            g_val = struct.unpack_from('B', content, base_offset + prop_offsets['green'])[0] / 255.0
            b = struct.unpack_from('B', content, base_offset + prop_offsets['blue'])[0] / 255.0
            g['shs'] = [r, g_val, b]
            g['dc_colours'] = [r, g_val, b]
            
        gaussians.append(g)
        
    return gaussians
```

**Edge Cases and Pitfalls:**
- **Precision:** PLY files may use `uchar` for color/opacity. Ensure division by 255.0 is applied correctly [S2, unofficial].
- **Endianness:** Binary PLY files can be little-endian or big-endian. Detect and swap bytes if necessary [S6, unofficial].
- **SH Degree:** The SH degree is not always explicitly stated in the header [S2, unofficial]. It must be inferred from the count of `f_rest_*` properties.
- **Coordinate Systems:** Different tools export PLYs in different coordinate systems (e.g., Z-up vs Y-up) [S1, unofficial]. Coordinate conversion may be required before or after loading.

## Subtopics

### [Gaussian Splat PLY Loader](3254-gaussian-splat-ply-loader.md)
The Gaussian Splat PLY Loader parses 3D Gaussian Splatting scene data from a Polygon File Format (PLY) file, decoding raw vertex properties into a structured Gaussian representation suitable for rendering. It solves the problem of converting the standardized, often compressed or logarithmically encoded PLY storage format into the explicit mathematical parameters (position, scale, rotation, color, opacity) required by the rasterization pipeline. It differs from its siblings by focusing on the initial ingestion and decoding of the PLY file into the `GaussianData` structure, whereas [Coordinate System Conversion for Gaussian Splats](3935-coordinate-system-conversion-for-gaussian-splats.md) handles spatial alignment and [INRIA V1 PLY Splat Parsing](6822-inria-v1-ply-splat-parsing.md) addresses specific legacy format variations.

### [Coordinate System Conversion for Gaussian Splats](3935-coordinate-system-conversion-for-gaussian-splats.md)
This method transforms Gaussian splat attributes (position, rotation, spherical harmonics) between different coordinate systems, such as converting from the Right-handed Up-Back (RUB) format used internally to the Right-handed Down-Forward (RDF) format used in PLY files. It sets apart from sibling loaders by handling the specific axis flips and rotations required for quaternion and spherical harmonic consistency, ensuring that the rendered output remains invariant under coordinate system changes.

### [INRIA V1 PLY Splat Parsing](6822-inria-v1-ply-splat-parsing.md)
The INRIA V1 PLY Splat Parsing method decodes the text-based `.ply` files generated by the original INRIA 3D Gaussian Splatting implementation into an uncompressed, contiguous array of Gaussian properties suitable for rendering or further processing. It solves the problem of interpreting variable-length spherical harmonic (SH) fields and applying specific activation functions (sigmoid for opacity, exponential for scale) and coordinate system transformations required by downstream engines. Unlike the standard `.splat` binary format which uses fixed-width records, this method handles the PLY header's variable field counts to dynamically determine the SH degree (0, 1, or 2) and extract the corresponding coefficients.

### [3D Gaussian Splatting Model Preprocessing and Grid Partitioning](6908-3d-gaussian-splatting-model-preprocessing-and-grid-partition.md)
This method preprocesses a raw 3D Gaussian Splatting model stored in PLY format for use in Unreal Engine. It parses the PLY file, converts coordinate systems and property encodings to match the engine's internal representation, and partitions the Gaussians into a spatial grid for efficient culling and rendering. It differs from generic loaders by applying specific axis swaps, exponential scale decoding, and sigmoid opacity activation required by the target engine's shader pipeline.

### Unreal Engine PLY Gaussian Loader
A method to read standard 3D Gaussian Splatting `.ply` files into Unreal Engine data structures, supporting both ASCII and binary (little/big endian) formats [S6, unofficial]. The parser uses Miniply to load the file [S6, unofficial]. It identifies the file type from constants: `kFileTypes = {"ascii", "binary_little_endian", "binary_big_endian"}` and property types from `kPropertyTypes = {"char", "uchar", "short", "ushort", "int", "uint", "float", "double"}` [S6, unofficial]. The output `FGaussianSplatData` struct contains: `Positions` (TArray<FVector>), `Normals` (TArray<FVector>), `Orientations` (TArray<FQuat>, stored as wxyz from PLY), `Scales` (TArray<FVector>), `Opacity` (TArray<float>), `ZeroOrderHarmonicsCoefficients` (TArray<FVector>), and `HighOrderHarmonicsCoefficients` (TArray<FHighOrderHarmonicsCoefficientsStruct> where `FHighOrderHarmonicsCoefficientsStruct` contains `TArray<FVector> Values`) [S6, unofficial]. The DC color conversion uses the constant $C_0 = 0.28209479177387814$ [S6, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method handles loading PLY files generated by various 3D Gaussian Splatting implementations [S4, unofficial]. Various implementations have developed loaders to interpret these files [S1, unofficial][S2, unofficial][S6, unofficial].

## Sources
[S1] Brush – A new compatible Gaussian splatting engine, https://github.com/ArthurBrussee/brush, fetched 2026-10-26 (unofficial)
[S2] WebGPU Viewer for 3D Gaussian Splatting Real-Time Radiance Field Rendering, https://github.com/cvlab-epfl/gaussian-splatting-web, fetched 2026-10-26 (unofficial)
[S3] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S4] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S5] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
[S6] JI20/unreal-splat, https://github.com/JI20/unreal-splat, fetched 2026-10-27 (unofficial)
