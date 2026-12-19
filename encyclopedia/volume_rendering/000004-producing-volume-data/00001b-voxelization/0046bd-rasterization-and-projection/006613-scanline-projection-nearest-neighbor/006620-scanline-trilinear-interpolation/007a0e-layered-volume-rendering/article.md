# Layered Volume Rendering

Also called: Parallel Slice Rendering, Volume Layers

## Overview
Layered Volume Rendering approximates a 3D volume by rendering a series of parallel 2D slices perpendicular to the viewing direction and blending them together [S1, unofficial]. It visualizes volumetric data without full ray-marching by leveraging pre-sampled 3D textures [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `texture_volume`: 3D texture sampler containing volumetric data, configured with `filter_linear_mipmap` and `repeat_disable` [S1, unofficial].
    *   `gradient`: 2D texture sampler for color mapping, where the x-coordinate represents intensity and the y-coordinate is fixed at 0 [S1, unofficial].
    *   `exclusion_planes`: Array of up to `MAX_EXCLUSION_PLANES` (4) clipping planes defined as `vec4` ($ax+by+cz+d=0$) [S1, unofficial].
    *   `layers`: Integer count of parallel slices to render. Default: 2 [S1, unofficial].
    *   `opacity`: Scalar multiplier for layer alpha. Default: 1 [S1, unofficial].
    *   `gamma`: Exponent for intensity mapping. Default: 1 [S1, unofficial].
    *   `color_scalar`: Scalar multiplier for gradient-mapped RGB color. Default: 1 [S1, unofficial].
    *   `zoom`: Scaling factor for texture coordinates (subsurface shader variant) [S1, unofficial].
    *   `layer_gap`: Distance offset between layers (main shader variant) [S1, unofficial].
    *   `model_origin_world`: World-space origin of the volume model [S1, unofficial].
    *   `CAMERA_POSITION_WORLD`: World-space camera position [S1, unofficial].
    *   `pos_world`: World-space point on the ray passing through the current fragment [S1, unofficial].
    *   `MODEL_MATRIX`: Model transformation matrix [S1, unofficial].
*   **Outputs:**
    *   `ALBEDO`: Final accumulated RGB color.
    *   `ALPHA`: Final accumulated alpha value.

**Data Structures:**
*   `vec4`: 4-component vector (x, y, z, w).
*   `vec3`: 3-component vector (x, y, z).
*   `exclusion_planes`: Array of `vec4` with maximum size 4.

**Parameters:**
*   `layers`: Number of slices. Higher values increase resolution but increase fill rate cost [S1, unofficial].
*   `opacity`: Alpha multiplier [S1, unofficial].
*   `gamma`: Intensity sharpness control. Smaller values highlight soft areas; larger values highlight hard areas [S1, unofficial].
*   `color_scalar`: Boosts gradient strength [S1, unofficial].

**Algorithm Steps:**
1.  Calculate the plane normal pointing from the model origin to the camera:
    $$ \text{plane\_norm} = \text{normalize}(\text{CAMERA\_POSITION\_WORLD} - \text{model\_origin\_world}) $$ [S1, unofficial]
2.  Initialize the accumulated color and alpha:
    $$ \text{col} = \text{vec4}(0, 0, 0, 0) $$ [S1, unofficial]
3.  Loop through each layer index from $0$ to $\text{layers} - 1$:
    a.  Calculate the fractional position of the current layer between the front and back of the volume:
        $$ \text{layer\_frac} = \frac{\text{layer\_idx} + 1}{\text{layers} + 1} $$ [S1, unofficial]
    b.  Calculate the origin of the current slice plane in world space. The formula depends on the shader variant:
        *   **Subsurface shader:**
            $$ \text{plane\_origin} = \text{model\_origin\_world} + \text{plane\_norm} \times -( \text{layer\_frac} - 0.5 ) \times 2.0 $$ [S1, unofficial]
        *   **Main shader:**
            $$ \text{plane\_origin} = \text{model\_origin\_world} + \text{layer\_gap} \times \text{plane\_norm} \times ( \text{layer\_frac} - 0.5 ) $$ [S1, unofficial]
    c.  Intersect the view ray (originating at `CAMERA_POSITION_WORLD`, passing through `pos_world`) with the current slice plane to find the world-space intersection point $p_{\text{world}}$ [S1, unofficial].
    d.  Check if $p_{\text{world}}$ is excluded by any active exclusion plane. For each plane $i$ in `exclusion_planes`:
        $$ \text{if } \text{dot}(\text{vec4}(p_{\text{world}}, -1.0), \text{exclusion\_planes}[i]) > 0.0 \text{ then skip this layer} $$ [S1, unofficial]
    e.  Transform the world-space intersection point $p_{\text{world}}$ to local model space:
        $$ p_{\text{local}} = (\text{inverse}(\text{MODEL\_MATRIX}) \times \text{vec4}(p_{\text{world}}, 1.0)).\text{xyz} $$ [S1, unofficial]
    f.  Calculate the texture sampling coordinate in normalized device coordinates (0-1). The formula depends on the shader variant:
        *   **Subsurface shader:**
            $$ \text{tex\_sample\_pt} = \frac{p_{\text{local}} \times \text{zoom}}{2.0} + \text{vec3}(0.5, 0.5, 0.5) $$ [S1, unofficial]
        *   **Main shader:**
            $$ \text{tex\_sample\_pt} = p_{\text{local}} + \text{vec3}(0.5, 0.5, 0.5) $$ [S1, unofficial]
    g.  Sample the volume texture at `tex_sample_pt` to get `layer_col`:
        $$ \text{layer\_col} = \text{texture}(\text{texture\_volume}, \text{tex\_sample\_pt}) $$ [S1, unofficial]
    h.  If `layer_col.a` $\le 0.001$, skip this layer [S1, unofficial].
    i.  Map the intensity (red channel) of the volume sample to a color using the gradient texture. Apply gamma correction to the intensity first:
        $$ \text{layer\_col} = \text{texture}(\text{gradient}, \text{vec2}(\text{pow}(\text{layer\_col.r}, \text{gamma}), 0)) $$ [S1, unofficial]
    j.  Apply opacity and color scalar multipliers:
        $$ \text{layer\_col.a} *= \text{opacity} $$ [S1, unofficial]
        $$ \text{layer\_col} *= \text{color\_scalar} $$ [S1, unofficial]
    k.  Blend the layer color into the accumulated color using alpha compositing:
        $$ \text{col.rgb} = \text{col.rgb} + (1.0 - \text{col.a}) \times \text{layer\_col.a} \times \text{layer\_col.rgb} $$ [S1, unofficial]
        $$ \text{col.a} = \text{col.a} + (1.0 - \text{col.a}) \times \text{layer\_col.a} $$ [S1, unofficial]
    l.  If the accumulated alpha `col.a` $\ge 1.0$, clamp it to 1.0 and break the loop (early z-culling) [S1, unofficial].
4.  Output the final accumulated color to `ALBEDO` and `ALPHA` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def layered_volume_rendering(
    texture_volume,
    gradient,
    exclusion_planes,
    layers,
    opacity,
    gamma,
    color_scalar,
    zoom,
    layer_gap,
    model_origin_world,
    camera_position_world,
    pos_world,
    model_matrix,
    use_subsurface_variant=False
):
    # 1. Calculate plane normal
    plane_norm = normalize(camera_position_world - model_origin_world)
    
    # 2. Initialize accumulated color and alpha
    col = vec4(0.0, 0.0, 0.0, 0.0)
    
    # 3. Loop through layers
    for layer_idx in range(layers):
        # a. Calculate fractional position
        layer_frac = (layer_idx + 1) / (layers + 1)
        
        # b. Calculate plane origin (variant-dependent)
        if use_subsurface_variant:
            plane_origin = model_origin_world + plane_norm * (-(layer_frac - 0.5) * 2.0)
        else:
            plane_origin = model_origin_world + layer_gap * plane_norm * (layer_frac - 0.5)
        
        # c. Intersect view ray with plane
        ray_dir = pos_world - camera_position_world
        denom = dot(plane_norm, ray_dir)
        if abs(denom) < 1e-6:
            continue
        t = dot(plane_origin - camera_position_world, plane_norm) / denom
        p_world = camera_position_world + ray_dir * t
        
        # d. Check exclusion planes
        excluded = False
        for i in range(len(exclusion_planes)):
            if dot(vec4(p_world, -1.0), exclusion_planes[i]) > 0.0:
                excluded = True
                break
        if excluded:
            continue
            
        # e. Transform to local model space
        p_local = (inverse(model_matrix) * vec4(p_world, 1.0)).xyz
        
        # f. Calculate texture sampling coordinate (variant-dependent)
        if use_subsurface_variant:
            tex_sample_pt = (p_local * zoom) / 2.0 + vec3(0.5, 0.5, 0.5)
        else:
            tex_sample_pt = p_local + vec3(0.5, 0.5, 0.5)
        
        # g. Sample volume texture
        layer_col = texture(texture_volume, tex_sample_pt)
        
        # h. Skip if alpha is negligible
        if layer_col.a <= 0.001:
            continue
            
        # i. Gradient mapping with gamma correction
        mapped_intensity = pow(layer_col.r, gamma)
        layer_col = texture(gradient, vec2(mapped_intensity, 0.0))
        
        # j. Apply multipliers
        layer_col.a *= opacity
        layer_col *= color_scalar
        
        # k. Alpha compositing
        col.rgb = col.rgb + (1.0 - col.a) * layer_col.a * layer_col.rgb
        col.a = col.a + (1.0 - col.a) * layer_col.a
        
        # l. Early z-culling
        if col.a >= 1.0:
            col.a = 1.0
            break
            
    return col
```

**Edge Cases and Pitfalls:**
*   **Precision:** Division by zero in ray-plane intersection if the ray is parallel to the slice plane. A small epsilon check is required [G].
*   **Boundaries:** Texture sampling coordinates must be handled correctly if `p_local` falls outside the volume bounds, depending on the texture sampler's wrap mode (set to `repeat_disable`) [S1, unofficial].
*   **Degenerate Input:** If `layers` is 0, the loop does not execute, and the output is black/transparent [S1, unofficial].
*   **Unit Mismatch:** `p_local` is expected to reside in a normalized range (typically $[-0.5, 0.5]$) before adding the $0.5$ offset. If the model matrix does not scale the volume to this range, texture coordinates will be out of bounds and sampling will return zero or wrap incorrectly [G].

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(L \cdot N)$, where $L$ is the number of layers and $N$ is the number of fragments/pixels. Higher layer counts increase resolution but increase fill rate cost [S1, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the size of the 3D volume texture. The algorithm does not require additional large buffers beyond the accumulated color/alpha per fragment [G].
*   **Measured Performance:** Performance scales linearly with the number of layers. Higher layer counts increase fill rate cost significantly [S1, unofficial].
*   **Strengths:** Simpler implementation than full ray-marching; leverages hardware texture sampling; early z-culling can optimize performance when opacity is high [S1, unofficial].
*   **Limitations:** Approximation of continuous volume; artifacts may appear if layers are too sparse; fill rate limited by the number of layers [S1, unofficial].
*   **When to use:** Suitable for real-time visualization of volumetric data where performance is critical and high-fidelity ray-marching is not feasible [S1, unofficial].
*   **When not to use:** When accurate light transport or complex scattering effects are required, as this method only performs simple alpha compositing [S1, unofficial].

## Background
Layered Volume Rendering is implemented in the `VolumeLayeredShader` addon for the Godot Engine [S1, unofficial]. It is designed to visualize 3D image data, such as MRI scans, using 3D textures loaded from zip archives of images (e.g., PNG, JPEG) [S1, unofficial]. The method was developed as an unofficial addon, with source code available on GitHub [S1, unofficial].

## Sources
[S1] blackears/godot_volume_layers, https://github.com/blackears/godot_volume_layers, fetched 2026-10-26 (unofficial)
