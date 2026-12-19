# Slice-based Volume Rendering using Pixel Bender

Also called: Pixel Bender Slice Rendering

## Overview
A real-time volume rendering technique that uses view-aligned slices and a static set of cross sections, implemented via Pixel Bender shaders [S1, unofficial]. It renders volume data directly without building an isosurface, allowing translucent cross-sections and per-slice visibility toggling, unlike surface rendering methods such as marching cubes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A static texture representing volume cross-sections and an object transformation matrix [S1, unofficial].
- Output: A 2D rendered image [S1, unofficial].

**Data Structures:**
- **Volume Texture:** Stored as a 2D texture of dimensions $W \times H$ representing a 3D volume [S1, unofficial].
  - High quality: $4096 \times 128$ texture for a $128 \times 128 \times 32$ volume [S1, unofficial].
  - Low quality: $2048 \times 64$ texture [S1, unofficial].
  - Ultra quality: $4096 \times 128$ texture with 50 visible slices [S1, unofficial].
- **Slice Indexing:** Slices are packed sequentially along the texture width [G].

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
def render_pixel_bender_slices(volume_texture, transform_matrix, num_visible_slices, slice_width, slice_height, num_total_slices):
    # volume_texture: 2D list of shape (num_total_slices * slice_width, slice_height)
    # transform_matrix: 4x4 list of lists combining object inverse, translation, and scaling [G]
    for slice_idx in range(num_visible_slices):
        for y in range(slice_height):
            for x in range(slice_width):
                # 1. Point on view-aligned slice in eye/world space
                p_eye = [x, y, slice_idx, 1.0]
                # 2. Change of basis to texture space
                p_texture = mat4_mul_vec4(transform_matrix, p_eye)
                # 3. Determine adjacent slices and interpolation factor
                z_float = p_texture[2]
                z0 = int(math.floor(z_float))
                z1 = min(z0 + 1, num_total_slices - 1)
                t = z_float - z0
                # 4. Map to texture coordinates (slices stacked horizontally)
                tex_x = (z0 * slice_width) + p_texture[0]
                tex_y = p_texture[1]
                # 5. Sample adjacent slices with constant x,y and interpolate
                c0 = sample_bilinear(volume_texture, tex_x, tex_y)
                c1 = sample_bilinear(volume_texture, tex_x + slice_width, tex_y)
                color = lerp(c0, c1, t)
                # 6. Output pixel
                image[slice_idx * slice_height + y][x] = color

def mat4_mul_vec4(m, v):
    return [
        m[0][0]*v[0] + m[0][1]*v[1] + m[0][2]*v[2] + m[0][3]*v[3],
        m[1][0]*v[0] + m[1][1]*v[1] + m[1][2]*v[2] + m[1][3]*v[3],
        m[2][0]*v[0] + m[2][1]*v[1] + m[2][2]*v[2] + m[2][3]*v[3],
        m[3][0]*v[0] + m[3][1]*v[1] + m[3][2]*v[2] + m[3][3]*v[3]
    ]

def sample_bilinear(texture, u, v):
    u0, v0 = int(math.floor(u)), int(math.floor(v))
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    c00 = texture[v0][u0]
    c01 = texture[v0][u1]
    c10 = texture[v1][u0]
    c11 = texture[v1][u1]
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
- **Limitations:** Interpolation inaccuracy due to non-view-aligned sampling; conditional performance bottlenecks in Pixel Bender FP10 [S1, unofficial].

## Background
Originated by Der Schmale in 2009 as an alternative to sparse voxel octree ray casting using Alchemy [S1, unofficial]. It builds on earlier experiments with object-aligned slices [S1, unofficial].

## Sources
[S1] Slice-based volume rendering using Pixel Bender | Der Schmale, https://www.derschmale.com/2009/07/20/slice-based-volume-rendering-using-pixel-bender/, fetched 2026-10-27 (unofficial)
