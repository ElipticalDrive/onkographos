# Gaussian Data Packing

Also called: GaussianData::pack

## Overview
Gaussian Data Packing serializes 3D Gaussian Splatting primitives into a contiguous array of 32-bit unsigned integers for GPU consumption [S1, unofficial]. It stores position, scale, rotation, color, and precomputed covariance attributes in a fixed interleaved layout [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of $n$ Gaussian primitives. Each primitive $i$ consists of position $\mathbf{p} = (x, y, z)$ (float32), scale $\mathbf{s} = (s_x, s_y, s_z)$ (float32), rotation $\mathbf{q} = (w, x, y, z)$ (quaternion, float32), and color data derived from PLY properties `f_dc_0..2` or `red/green/blue` (float32) [S1, unofficial].
*   **Output:** `packedData` (a `std::vector<uint32_t>` of size $8n$) and `worldPositions` (a `std::vector<float>` of size $3n$) [S1, unofficial].

**Data Structures:**
The `packedData` array stores two `uvec4` per Gaussian [S1, unofficial]. The layout for Gaussian $i$ (indices $8i$ to $8i+7$) is:
*   `packedData[8i + 0]`: Position X (bit-cast)
*   `packedData[8i + 1]`: Position Y (bit-cast)
*   `packedData[8i + 2]`: Position Z (bit-cast)
*   `packedData[8i + 3]`: Selection flag (0)
*   `packedData[8i + 4]`: Covariance $\sigma_{xx}$ and $\sigma_{xy}$ (packed half-precision)
*   `packedData[8i + 5]`: Covariance $\sigma_{xz}$ and $\sigma_{yy}$ (packed half-precision)
*   `packedData[8i + 6]`: Covariance $\sigma_{yz}$ and $\sigma_{zz}$ (packed half-precision)
*   `packedData[8i + 7]`: Color RGBA (packed 8-bit integer)

**Steps:**
1.  Loop $i$ from $0$ to $n-1$ [S1, unofficial].
2.  Extract position $\mathbf{p}$, scale $\mathbf{s}$, rotation $\mathbf{q}$, and color $\mathbf{c}$ for Gaussian $i$ [S1, unofficial].
3.  Store raw float position components in `worldPositions`: `worldPositions[3i+0] = x`, `worldPositions[3i+1] = y`, `worldPositions[3i+2] = z` [S1, unofficial].
4.  Reinterpret position components as `uint32_t` using `memcpy` into $u_x, u_y, u_z$ [S1, unofficial].
5.  Store $u_x, u_y, u_z$ in `packedData[8i+0]`, `packedData[8i+1]`, `packedData[8i+2]` respectively [S1, unofficial].
6.  Store $0$ in `packedData[8i+3]` as a selection flag [S1, unofficial].
7.  Convert rotation quaternion $\mathbf{q}$ to a $3 \times 3$ rotation matrix $R$ [S1, unofficial].
8.  Create a diagonal scale matrix $S = \text{diag}(s_x, s_y, s_z)$ [S1, unofficial].
9.  Compute $M = R \cdot S$ [S1, unofficial].
10. Compute symmetric 3D covariance matrix elements $\sigma_{0..5}$ into $\sigma$: $\sigma_{xx} = M_{0,0}^2 + M_{1,0}^2 + M_{2,0}^2$, $\sigma_{xy} = M_{0,0}M_{0,1} + M_{1,0}M_{1,1} + M_{2,0}M_{2,1}$, $\sigma_{xz} = M_{0,0}M_{0,2} + M_{1,0}M_{1,2} + M_{2,0}M_{2,2}$, $\sigma_{yy} = M_{0,1}^2 + M_{1,1}^2 + M_{2,1}^2$, $\sigma_{yz} = M_{0,1}M_{0,2} + M_{1,1}M_{1,2} + M_{2,1}M_{2,2}$, $\sigma_{zz} = M_{0,2}^2 + M_{1,2}^2 + M_{2,2}^2$ [S1, unofficial].
11. Pack covariance pairs into `packedData` using `packHalf2x16`: `packedData[8i+4]` stores $(\sigma_{xx}, \sigma_{xy})$, `packedData[8i+5]` stores $(\sigma_{xz}, \sigma_{yy})$, `packedData[8i+6]` stores $(\sigma_{yz}, \sigma_{zz})$ [S1, unofficial].
12. Pack color RGBA into a single `uint32`: `packedColor = r | (g << 8) | (b << 16) | (a << 24)`, and store in `packedData[8i+7]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def pack_gaussians(gaussians):
    """
    gaussians: list of dicts/objects with keys 'pos' (vec3), 'scale' (vec3),
               'rot' (quat), 'color' (vec4 with float components).
    Returns: packed_data (list of int), world_positions (list of float)
    """
    n = len(gaussians)
    packed_data = [0] * (n * 8)
    world_positions = [0.0] * (n * 3)

    for i in range(n):
        g = gaussians[i]
        x, y, z = g['pos']
        sx, sy, sz = g['scale']
        qw, qx, qy, qz = g['rot']
        r_f, g_f, b_f, a_f = g['color']

        # 1. Store raw positions
        world_positions[3*i + 0] = x
        world_positions[3*i + 1] = y
        world_positions[3*i + 2] = z

        # 2. Bit-cast positions to uint32
        ux = struct.unpack('I', struct.pack('f', x))[0]
        uy = struct.unpack('I', struct.pack('f', y))[0]
        uz = struct.unpack('I', struct.pack('f', z))[0]

        packed_data[8*i + 0] = ux
        packed_data[8*i + 1] = uy
        packed_data[8*i + 2] = uz
        packed_data[8*i + 3] = 0  # Selection flag

        # 3. Compute Covariance
        R = quat_to_mat3(qw, qx, qy, qz)
        M00, M01, M02 = R[0][0]*sx, R[0][1]*sy, R[0][2]*sz
        M10, M11, M12 = R[1][0]*sx, R[1][1]*sy, R[1][2]*sz
        M20, M21, M22 = R[2][0]*sx, R[2][1]*sy, R[2][2]*sz

        sigma_xx = M00*M00 + M10*M10 + M20*M20
        sigma_xy = M00*M01 + M10*M11 + M20*M21
        sigma_xz = M00*M02 + M10*M12 + M20*M22
        sigma_yy = M01*M01 + M11*M11 + M21*M21
        sigma_yz = M01*M02 + M11*M12 + M21*M22
        sigma_zz = M02*M02 + M12*M12 + M22*M22

        packed_data[8*i + 4] = pack_half2x16(sigma_xx, sigma_xy)
        packed_data[8*i + 5] = pack_half2x16(sigma_xz, sigma_yy)
        packed_data[8*i + 6] = pack_half2x16(sigma_yz, sigma_zz)

        # 4. Pack color (quantize float to 8-bit integer first)
        r = int(r_f * 255) & 0xFF
        g = int(g_f * 255) & 0xFF
        b = int(b_f * 255) & 0xFF
        a = int(a_f * 255) & 0xFF
        packed_color = r | (g << 8) | (b << 16) | (a << 24)
        packed_data[8*i + 7] = packed_color

    return packed_data, world_positions

def pack_half2x16(v1, v2):
    """Pack two float32 values into a single uint32 using half-precision."""
    h1 = struct.pack('e', v1)
    h2 = struct.pack('e', v2)
    return struct.unpack('I', h1 + h2)[0]

def quat_to_mat3(w, x, y, z):
    """Convert quaternion to 3x3 rotation matrix [G]."""
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return [
        [1 - 2*(yy + zz), 2*(xy - wz), 2*(xz + wy)],
        [2*(xy + wz), 1 - 2*(xx + zz), 2*(yz - wx)],
        [2*(xz - wy), 2*(yz + wx), 1 - 2*(xx + yy)]
    ]
```

**Parameters and Edge Cases:**
*   **Precision:** Position uses full float32 precision via bit-casting [S1, unofficial]. Covariance uses half-precision (float16) packing [S1, unofficial]. Color uses 8-bit integer per channel [S1, unofficial].
*   **Boundary Conditions:** The method assumes valid input quaternions [G].
*   **Color Quantization:** The bitwise color packing assumes integer components in $[0, 255]$; floating-point color data from the source must be quantized or cast before packing [G].

## Subtopics

### [Gaussian Splat Texture Packing](3283-gaussian-splat-texture-packing.md)
Stores packed data into a 2D texture array (`GL_RGBA32UI`) for GPU rendering. Uses fixed-width 2048-pixel texture with row-major layout.

### [SPZ Packed Format](3926-spz-packed-format.md)
Binary storage format for low-precision, non-interleaved data with ZSTD compression. Designed for web/browser loading.

### [SPZ Packed Gaussian Unpacking](3927-spz-packed-gaussian-unpacking.md)
Deserializes SPZ format back to raw floats. Inverts quantization and compression.

### [PNG-based Gaussian Compression](4834-png-based-gaussian-compression.md)
Lossless compression using 8/16-bit PNG images. Leverages spatial locality and Morton code sorting.

### [GLTF/GLB Buffer & Accessor Packing](20588-gltf-glb-buffer-accessor-packing.md)
Packs attributes into GLTF buffer views with 4-byte alignment.

## Operating characteristics
*   **Time Complexity:** $O(n)$, where $n$ is the number of Gaussians [G].
*   **Memory Complexity:** $O(n)$. `packedData` uses $32n$ bytes and `worldPositions` uses $12n$ bytes [S1, unofficial].
*   **Performance:** The method is CPU-bound during packing [G].
*   **Strengths:** Compact representation for GPU consumption [G].
*   **Limitations:** Covariance precision is limited to 16-bit and color is limited to 8-bit per channel [G].

## Background
The method is implemented as part of a 3D Gaussian Splatting rendering pipeline in the `gsplat-opengl` repository [S1, unofficial].

## Sources
[S1] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
