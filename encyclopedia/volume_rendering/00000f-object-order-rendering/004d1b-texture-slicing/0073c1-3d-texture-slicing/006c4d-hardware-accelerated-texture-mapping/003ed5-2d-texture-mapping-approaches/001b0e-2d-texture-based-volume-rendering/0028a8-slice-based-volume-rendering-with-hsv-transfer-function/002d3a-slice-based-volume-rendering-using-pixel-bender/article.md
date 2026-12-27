# Slice-based Volume Rendering using Pixel Bender

Also called: Pixel Bender Slice Rendering

## Overview
A real-time volume rendering technique that uses view-aligned slices and a static set of cross sections, implemented via Pixel Bender shaders [S1, unofficial]. It renders volume data directly without building an isosurface, allowing translucent cross-sections and per-slice visibility toggling, unlike surface rendering methods such as marching cubes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A static texture representing volume cross-sections and an object transformation matrix [S1, unofficial].
- Output: Not given in the sources.

**Data Structures:**
- **Volume Texture:** Stored as a static 3D texture (set of cross sections) [S1, unofficial]. Demo implementations pack the data into 2D textures of dimensions $4096 \times 128$ for a $128 \times 128 \times 32$ volume, $2048 \times 64$ for low quality, and $4096 \times 128$ for ultra quality [S1, unofficial].

**Numbered Steps:**
1. Generate view-aligned slices perpendicular to the camera view direction [S1, unofficial].
2. For each pixel on every slice, calculate the point $p$ on the view-aligned slice in eye/world space [S1, unofficial].
3. Determine the position of $p$ in the texture's 3D space using a change of basis transformation [S1, unofficial]. Since eye space equals world space, the transformation is:
   $$ p_{\text{texture}} = M_{\text{object\_inverse}} \cdot p_{\text{eye}} $$
   where $M_{\text{object\_inverse}}$ is the inverse of the object's delta transformation matrix [S1, unofficial].
4. Apply translations and scaling to ensure a uniform and properly centered transformation [S1, unofficial].
5. Since the transformed point $p_{\text{texture}}$ usually lies between two adjacent texture slices, sample both adjacent texture slices using constant $x$ and $y$ coordinates and interpolate the color values [S1, unofficial].
6. Cull half of the back slices to improve performance, as they contribute minimally to the final image [S1, unofficial].
7. Perform these calculations for every pixel on every slice using Pixel Bender shaders [S1, unofficial].

**Parameters:**
- Number of cross sections: 32 (primary example) [S1, unofficial].
- Visible slices: 16 (high/low quality), 50 (ultra quality) [S1, unofficial].

**Pitfalls:**
- Interpolation is not aligned to the view direction, which is technically incorrect but accepted as a performance trade-off [S1, unofficial].
- Pixel Bender in FP10 is slow on conditionals, limiting alpha-testing capabilities [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_slices(volume_texture, inv_transform, num_visible_slices, slice_w, slice_h, num_slices):
    # volume_texture: 2D list of shape (num_slices * slice_w, slice_h)
    # inv_transform: 4x4 list of lists representing M_object_inverse with translations/scaling
    output = [[None] * slice_h for _ in range(num_visible_slices)]
    for s in range(num_visible_slices):
        for y in range(slice_h):
            for x in range(slice_w):
                # 1. Point on view-aligned slice in eye space
                p_eye = [float(x), float(y), float(s), 1.0]
                # 2 & 3. Change of basis to texture space
                p_tex = mat4_mul_vec4(inv_transform, p_eye)
                # 4. Apply translations and scaling (included in inv_transform)
                # 5. Sample adjacent slices with constant x,y and interpolate
                z = p_tex[2]
                z0 = int(math.floor(z))
                z1 = min(z0 + 1, num_slices - 1)
                t = z - z0
                # Texture coordinates are constant for x and y across the slice interpolation
                x_tex = p_tex[0]
                y_tex = p_tex[1]
                # Slices are packed horizontally in the texture
                c0 = sample_2d(volume_texture, (z0 * slice_w) + x_tex, y_tex)
                c1 = sample_2d(volume_texture, (z1 * slice_w) + x_tex, y_tex)
                color = lerp(c0, c1, t)
                output[s][y][x] = color
        # 6. Cull half of the back slices for performance (handled by loop bounds or early exit)
    return output

def mat4_mul_vec4(m, v):
    return [
        m[0][0]*v[0] + m[0][1]*v[1] + m[0][2]*v[2] + m[0][3]*v[3],
        m[1][0]*v[0] + m[1][1]*v[1] + m[1][2]*v[2] + m[1][3]*v[3],
        m[2][0]*v[0] + m[2][1]*v[1] + m[2][2]*v[2] + m[2][3]*v[3],
        m[3][0]*v[0] + m[3][1]*v[1] + m[3][2]*v[2] + m[3][3]*v[3]
    ]

def sample_2d(tex, u, v):
    u0, v0 = int(math.floor(u)), int(math.floor(v))
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    c00 = tex[v0][u0]
    c01 = tex[v0][u1]
    c10 = tex[v1][u0]
    c11 = tex[v1][u1]
    top = lerp(c00, c01, du)
    bottom = lerp(c10, c11, du)
    return lerp(top, bottom, dv)

def lerp(a, b, t):
    return a + (b - a) * t
```

## Operating characteristics
- **Time Complexity:** $O(N_{\text{visible}} \times W \times H)$ per frame, where $N_{\text{visible}}$ is the number of visible slices and $W \times H$ is the slice resolution [S1, unofficial].
- **Memory Usage:** The texture dimensions are explicitly given (e.g., $4096 \times 128$ for a $128 \times 128 \times 32$ volume) [S1, unofficial].
- **Measured Performance:** Real-time on compatible hardware, but scales linearly with visible slice count [S1, unofficial]. Ultra quality (50 slices) is slow [S1, unofficial].
- **Strengths:** Significantly faster than surface rendering methods; allows translucent cross-sections and easy per-slice visibility toggling [S1, unofficial].
- **Limitations:** Interpolation is not aligned to the view direction, which is technically incorrect but accepted as a performance trade-off [S1, unofficial]. Pixel Bender in FP10 is slow on conditionals, limiting alpha-testing capabilities [S1, unofficial].

## Background
Originated by Der Schmale in 2009 as an alternative to sparse voxel octree ray casting using Alchemy [S1, unofficial]. It builds on earlier experiments with object-aligned slices [S1, unofficial].

## Sources
[S1] Slice-based volume rendering using Pixel Bender | Der Schmale, https://www.derschmale.com/2009/07/20/slice-based-volume-rendering-using-pixel-bender/, fetched 2026-10-27 (unofficial)
