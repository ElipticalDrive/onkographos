# Point Cloud Depth Pass with Atomic Max

Also called: Atomic Max Depth Pass, Compute Shader Atomic Depth Buffer

## Overview
A compute shader pass that stores the closest point cloud depth value for each screen pixel to enable hidden surface rejection [S1, unofficial].

## How it works
**Inputs and Outputs:**
* Input: Point cloud positions in world space and a view-projection matrix [S1, unofficial].
* Output: A depth buffer storing the maximum unsigned integer depth value per screen pixel [S1, unofficial].

**Data Structures:**
* Depth Buffer: A 2D texture or structured buffer sized to the screen resolution [G].
* The specific bit-depth of the buffer is not given in the sources, but the stored values are unsigned integers derived from floating-point depth [S1, unofficial].

**Steps:**
1. Clear Buffer: Set all values in the depth buffer to zero to prevent corruption from the previous frame [S1, unofficial].
2. Project Points: Multiply each point's world-space position by the view-projection matrix to obtain clip-space coordinates; the model matrix is identity because the LOD point cloud's model is stored in world space [S1, unofficial].
3. Convert Depth: Convert the floating-point depth value to an unsigned integer using the `asuint` function; this preserves ordering because normalized floating-point numbers stored in binary guarantee that greater floats are greater as unsigned integers [S1, unofficial].
4. Atomic Write: Write the unsigned integer depth value to the buffer using the `InterlockedMax` intrinsic; this atomic function only writes the value if it is greater than the currently stored value, and requires unsigned integers because floating-point numbers cannot be used directly [S1, unofficial].

**Formulas:**
* Clip-space projection: $\mathbf{p}_{clip} = \mathbf{M}_{vp} \cdot [x, y, z, 1]^T$, where $\mathbf{M}_{vp}$ is the view-projection matrix and $[x, y, z]$ is the world-space point position [S1, unofficial].
* Bitcast conversion: $d_{uint} = \text{asuint}(d_{float})$, reinterpreting the IEEE 754 bit pattern of the depth float as an unsigned integer to preserve monotonic ordering [S1, unofficial].

**Parameters:**
* Shader Compiler: Requires DXC (DirectX Compiler) [S1, unofficial].

**Edge Cases and Pitfalls:**
* Direct floating-point atomics are unsupported by `InterlockedMax`; conversion via `asuint` is mandatory [S1, unofficial].
* DXC compiler integration may vary across engine versions, potentially leaving performance improvements on the table [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def asuint(f):
    """Reinterpret float bits as unsigned int, preserving ordering."""
    return struct.unpack('I', struct.pack('f', f))[0]

def interlocked_max(buffer, index, new_val):
    """Atomic max: update buffer[index] only if new_val is greater."""
    current = buffer[index]
    if new_val > current:
        buffer[index] = new_val
    return current

def point_cloud_depth_pass(points, vp_matrix, width, height):
    # Step 1: Clear buffer to zero
    depth_buffer = [0] * (width * height)

    for point in points:
        # Step 2: Project to clip space (model matrix is identity)
        x, y, z = point
        clip_x = vp_matrix[0][0]*x + vp_matrix[0][1]*y + vp_matrix[0][2]*z + vp_matrix[0][3]
        clip_y = vp_matrix[1][0]*x + vp_matrix[1][1]*y + vp_matrix[1][2]*z + vp_matrix[1][3]
        clip_z = vp_matrix[2][0]*x + vp_matrix[2][1]*y + vp_matrix[2][2]*z + vp_matrix[2][3]
        clip_w = vp_matrix[3][0]*x + vp_matrix[3][1]*y + vp_matrix[3][2]*z + vp_matrix[3][3]

        # Standard clip-space visibility test [G]
        if clip_w > 0 and 0 <= clip_z <= clip_w:
            # Step 3: Convert depth value to unsigned integer
            depth_uint = asuint(clip_z)

            # Map to screen pixel [G]
            ndc_x = clip_x / clip_w
            ndc_y = clip_y / clip_w
            pixel_x = int((ndc_x * 0.5 + 0.5) * width)
            pixel_y = int((1.0 - (ndc_y * 0.5 + 0.5)) * height)
            pixel_idx = pixel_y * width + pixel_x

            # Step 4: Atomic write
            interlocked_max(depth_buffer, pixel_idx, depth_uint)

    return depth_buffer
```

## Subtopics

### Point Cloud Color Pass with Atomic Add
A rasterization phase pass that accumulates color data and point counts for visible points, following the depth pass [S1, unofficial]. It uses `InterlockedAdd` for all three color channels and a color count variable, and tests projected points against the depth buffer with a slight nudge toward the camera to ensure the closest point passes [S1, unofficial]. It is chosen when color accumulation is required after depth resolution [S1, unofficial]. A key limitation is the use of 32-bit atomics instead of 64-bit atomics due to Unity limitations at the time of development [S1, unofficial].

## Operating characteristics
Performance depends on DXC compiler availability, which may leave performance improvements on the table if not fully integrated [S1, unofficial]. The method scales linearly with the number of points for the depth pass [G]. Memory usage is proportional to screen resolution for the depth buffer [G]. Strengths include efficient hidden surface rejection for large point clouds [S1, unofficial]. Limitations include engine-specific atomic width constraints (e.g., 32-bit in Unity) and compiler dependencies [S1, unofficial].

## Background
Described in a pipeline for rendering extremely large point clouds that includes hidden surface rejection and hole filling logic [S1, unofficial]. The technique is implemented using compute shaders and HLSL intrinsics within a Unity-based workflow [S1, unofficial].

## Sources
[S1] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
