# Splat Attributes Pass

Also called: Blending Pass, G-Buffer Pass

## Overview
The Splat Attributes Pass is a fragment-shader-based stage in surface splatting that accumulates weighted geometric and color attributes from overlapping point sprites into a G-Buffer [S1, unofficial]. It solves the problem of reconstructing continuous surface normals and colors from discrete, overlapping splats by performing a depth-aware blending operation that discards fragments occluded by the scene geometry [S1, unofficial].

## How it works
**Inputs:**
* `i.radius`: Splat radius [S1, unofficial].
* `i.color`: Splat base color [S1, unofficial].
* `gl_FragCoord.z`: Fragment depth in normalized device coordinates [S1, unofficial].
* `g_depth`: Depth buffer texture [S1, unofficial].
* `viewport_size`: Render target resolution [S1, unofficial].
* `epsilon`: Depth-proximity falloff constant, typical value 0.25 [S1, unofficial].

**Outputs (G-Buffer Layout):**
* `g_normal` (vec4, location 0): Accumulated weighted normals in `.xyz` [S1, unofficial].
* `g_color` (vec4, location 1): Accumulated weighted color in `.rgb` and accumulated weight in `.a` [S1, unofficial].

**Data Structures:**
* Fragment shader inputs: `gl_PointCoord` (vec2, [0,1]), `gl_FragCoord` (vec4) [S1, unofficial].
* Uniforms: `g_depth` (sampler2D), `viewport_size` (vec2) [S1, unofficial].

**Steps:**
1. **Screen-Space Offset Calculation:** Calculate the vector from the center of the point sprite in screen space [S1, unofficial].
   $$ \text{from\_center\_pt\_spc} = \text{gl\_PointCoord} - \begin{bmatrix} 0.5 \\ 0.5 \end{bmatrix} $$
2. **Circular Masking:** Calculate the squared magnitude of the offset [S1, unofficial].
   $$ \text{mag\_sq} = \text{dot}(\text{from\_center\_pt\_spc}, \text{from\_center\_pt\_spc}) $$
   Discard the fragment if $\text{mag\_sq} > 0.25$ [S1, unofficial].
3. **World-Space Offset Conversion:** Convert the screen-space offset to a world-space offset relative to the splat center [S1, unofficial].
   $$ \text{from\_center\_wld\_spc} = \text{from\_center\_pt\_spc} \times 2 \times i.\text{radius} $$
4. **Depth Offset Calculation:** Calculate the depth offset from the splat's spherical surface to the current fragment position [S1, unofficial].
   $$ \text{depth\_offset} = \sqrt{i.\text{radius}^2 - \text{dot}(\text{from\_center\_wld\_spc}, \text{from\_center\_wld\_spc})} $$
5. **Fragment Depth Computation:** Compute the fragment's depth in view space by subtracting the depth offset from the splat center's linear depth [S1, unofficial].
   $$ \text{depth} = \text{linearDepth}(\text{gl\_FragCoord}.z) - \text{depth\_offset} $$
6. **Occlusion Test:** Sample the depth buffer at the current fragment coordinates [S1, unofficial].
   $$ \text{tex\_coords} = \frac{\text{gl\_FragCoord}.xy}{\text{viewport\_size}} $$
   $$ \text{surface\_depth} = \text{linearDepth}(\text{texture}(g\_depth, \text{tex\_coords}).x) $$
   Discard the fragment if the splat is behind the existing surface geometry ($\text{depth} > \text{surface\_depth}$) [S1, unofficial].
7. **Weight Calculation:** Compute two falloff weights and combine them [S1, unofficial].
   * Radial falloff: $w_1 = 1 - \frac{\sqrt{\text{mag\_sq}}}{0.5}$ [S1, unofficial]
   * Depth-proximity falloff: $w_2 = \frac{\text{surface\_depth} - \text{depth}}{\epsilon}$ [S1, unofficial]
   * Combined weight: $\text{weight} = w_1 \times w_2$ [S1, unofficial]
8. **Normal Computation:** Compute the view-space normal at the fragment position on the splat sphere [S1, unofficial].
   $$ \text{normal} = \text{normalize}\left( \begin{bmatrix} \text{from\_center\_wld\_spc} \\ \text{depth\_offset} \end{bmatrix} \right) $$
9. **Attribute Accumulation:** Add the weighted attributes to the G-Buffer [S1, unofficial].
   $$ g\_normal.xyz += \text{weight} \times \text{normal} $$
   $$ g\_color.rgb += \text{weight} \times i.\text{color} $$
   $$ g\_color.a += \text{weight} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global G-Buffer attachments (zero-initialized before pass)
g_normal = vec4(0.0, 0.0, 0.0, 0.0)
g_color = vec4(0.0, 0.0, 0.0, 0.0)

def linearDepth(ndc_z):
    # Standard NDC to view-space depth conversion [G]
    return 1.0 / ndc_z

def splat_attributes_pass(gl_PointCoord, gl_FragCoord, i_radius, i_color, g_depth_sampler, viewport_size, epsilon):
    # 1. Screen-space offset
    from_center_pt_spc = gl_PointCoord - vec2(0.5, 0.5)

    # 2. Circular mask
    mag_sq = dot(from_center_pt_spc, from_center_pt_spc)
    if mag_sq > 0.25:
        return  # discard

    # 3. World-space offset
    from_center_wld_spc = from_center_pt_spc * 2.0 * i_radius

    # 4. Depth offset
    depth_offset = sqrt(i_radius * i_radius - dot(from_center_wld_spc, from_center_wld_spc))

    # 5. Fragment depth
    center_linear_depth = linearDepth(gl_FragCoord.z)
    depth = center_linear_depth - depth_offset

    # 6. Occlusion test
    tex_coords = gl_FragCoord.xy / viewport_size
    surface_depth_sample = texture(g_depth_sampler, tex_coords).x
    surface_depth = linearDepth(surface_depth_sample)

    if depth > surface_depth:
        return  # discard

    # 7. Weights
    w1 = 1.0 - (sqrt(mag_sq) / 0.5)
    w2 = (surface_depth - depth) / epsilon
    weight = w1 * w2

    # 8. Normal
    normal = normalize(vec3(from_center_wld_spc, depth_offset))

    # 9. Accumulate
    g_normal.xyz += weight * normal
    g_color.rgb += weight * i_color
    g_color.a += weight
```

**Edge Cases and Pitfalls:**
* **Radial falloff:** $w_1 = 1 - \frac{\sqrt{\text{mag\_sq}}}{0.5}$ [S1, unofficial].
* **Depth-proximity falloff:** $w_2 = \frac{\text{surface\_depth} - \text{depth}}{\epsilon}$ [S1, unofficial].
* **Combined weight:** $\text{weight} = w_1 \times w_2$ [S1, unofficial].
* **Epsilon Value:** The choice of `epsilon` affects the depth-proximity falloff smoothness. A typical value is 0.25 [S1, unofficial].
* **Discard Order:** The circular mask must be applied before depth calculations to avoid unnecessary shading for fragments outside the splat [S1, unofficial].

## Subtopics

### [Splat Depth Pass](1078-splat-depth-pass.md)
The Splat Depth Pass computes the depth of the front surface of a point sprite (splat) for each fragment, enabling correct occlusion handling during surface splatting. It differs from standard binary depth testing by applying a small epsilon shift to the calculated depth, which prevents z-fighting and gaps between overlapping splats by ensuring consistent blending at surface boundaries.

### [Radix Sort for Splat Depth](1207-radix-sort-for-splat-depth.md)
Radix Sort for Splat Depth sorts projected 2D splats by their depth relative to the camera to ensure correct alpha blending during rasterization. It sets itself apart from sibling methods by using a 2-pass 16-bit radix sort on the bit pattern of `f32` depths, leveraging the fact that positive float bit patterns preserve ordering when reinterpreted as `u32`.

### [Tile Binning for Splatting](1214-tile-binning-for-splatting.md)
Tile Binning for Splatting groups depth-sorted splats into per-tile buckets to improve cache locality during the compositing phase of Gaussian Splatting rendering. It solves the problem of scattered memory access patterns by organizing splats into coarse depth bins (typically 16x16 pixel blocks) within each tile, serving as the foundational data structure for subsequent rasterization passes. It is distinguished from its siblings by its reliance on a count-then-scatter two-pass approach to organize splats by tile.

### [Continuous Attribute Interpolation](1246-continuous-attribute-interpolation.md)
Continuous Attribute Interpolation is a method for obtaining continuous reconstruction of UV coordinates for attribute interpolation on splats, specifically designed to avoid visual artifacts at splat boundaries. It solves the problem of discontinuous attribute sampling that arises when intersecting view rays with flat splat planes, which can cause large UV coordinate jumps for neighboring fragments. It sets itself apart from naive direct interpolation by using a "correct interpolation" variant that projects intersections onto a plane defined by elevated neighboring points, ensuring smooth attribute transitions.

### [GSplat Skinning Data Loading](2804-gsplat-skinning-data-loading.md)
GSplat Skinning Data Loading computes the final transformation matrix for a Gaussian splat by blending up to four bone matrices weighted by skin weights, then applying a reference inverse transform. It solves the problem of efficiently retrieving and assembling per-splat deformation data on the GPU, supporting two storage backends: Texture2D arrays for portability or StructuredBuffers for direct access.

### [Attribute Accumulation and Blending](13190-attribute-accumulation-and-blending.md)
Attribute Accumulation and Blending is the fragment processing stage in hardware-accelerated surface splatting that reconstructs continuous and cardinal attributes from overlapping splats into a reconstruction buffer. It builds on the [Splat Attributes Pass](1066-splat-attributes-pass.md) and distinguishes itself from siblings like [Splat Depth Pass](1078-splat-depth-pass.md) and [Tile Binning for Splatting](1214-tile-binning-for-splatting.md) by handling two distinct attribute types: continuous attributes are accumulated via weighted blending, while cardinal attributes are resolved via maximum-weight comparison, effectively assigning each screen-space pixel to the splat with the highest weight within an $\varepsilon$-band. This method operates in conjunction with a ternary depth test to manage z-pass, z-fail, and z-blend conditions.

### Front-to-Back Blending Setup
Front-to-Back Blending Setup configures the OpenGL state for the splat accumulation pass [S2, unofficial]. It clears the color buffer with RGBA(0,0,0,0) to ensure zero initial alpha [S2, unofficial]. It disables depth testing and enables blending with separate blend factors: RGB uses `GL_ONE_MINUS_DST_ALPHA` / `GL_ONE`, and Alpha uses `GL_ONE_MINUS_DST_ALPHA` / `GL_ONE` [S2, unofficial]. The blend equation is set to `GL_FUNC_ADD` for both RGB and Alpha [S2, unofficial]. It draws instanced quads using `GL_TRIANGLE_FAN` with 4 vertices per instance, passing `splatCount` instances [S2, unofficial]. Vertex attributes include 'position' (2 floats) and 'index' (1 unsigned int, instanced with divisor 1) [S2, unofficial]. Uniforms passed to the shader include projection (mat4), view (mat4), focal (vec2: fx, fy), viewport (vec2: width, height), and u_texture (sampler2D at unit 0) [S2, unofficial].

### sRGB to Linear Composite Pass
The sRGB to Linear Composite Pass is a full-screen triangle pass that reads an intermediate sRGB-blended splat accumulation texture, converts it to linear space, and outputs for premultiplied alpha blending onto SceneColor [S3, unofficial]. It uses parameters `IntermediateTexture` (Texture2D) and `IntermediateSampler` (SamplerState) [S3, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Measured Performance:** Not given in the sources.
* **Strengths:** Simple implementation leveraging hardware depth testing and fragment discard [S1, unofficial].
* **Limitations:** Requires G-Buffer storage for `g_normal` and `g_color` [S1, unofficial].
* **When to use:** Surface splatting requiring continuous normal and color reconstruction from overlapping point sprites [S1, unofficial].
* **When not to use:** Not given in the sources.

## Background
The Splat Attributes Pass implements the attribute accumulation stage of surface splatting pipelines used in point cloud rendering and Gaussian Splatting [S1, unofficial][S2, unofficial][S3, unofficial]. Its specific implementation, including depth-proximity falloff and G-Buffer accumulation, is documented in these repositories [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
[S2] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
[S3] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
