# Sliced Volume Rendering

Also called: Sliced Volume Rendering with Transfer Functions and Lighting, Viewport Aligned Slices, vl::SlicedVolume

## Overview
Sliced Volume Rendering is a technique that renders volumetric data by dynamically generating $N$ viewport-aligned slice geometries on the fly, which are then rendered using a user-specified GLSL program [S1, unofficial][S2]. It solves the problem of real-time volume visualization with complex lighting and transfer functions by decoupling the geometry generation from the rendering pipeline, allowing for per-pixel lighting calculations (up to 4 lights) and dynamic transfer functions [S1, unofficial]. It builds on [Texture slicing](25-texture-slicing.md) [G]. It differs from standard texture slicing by explicitly generating slice geometry for an Actor rather than relying solely on fixed-function texture mapping, and it differs from [Plane Slicing](845-plane-slicing.md) by automatically aligning slices to the camera viewport to maintain consistent sampling density regardless of viewing angle [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric data (e.g., a 3D scalar field), an axis-aligned bounding box (`AABB`) defining the volume extent, and a user-defined GLSL program [S1, unofficial][S2].
*   **Output:** A rendered image where the volume is visualized via $N$ viewport-aligned slices, with lighting and transfer functions applied per-pixel [S1, unofficial].

**Data Structures:**
The core data structure is `vl::SlicedVolume`, which contains:
*   `mSliceCount` (`int`): The number of slices to generate [S2].
*   `mGeometry` (`ref<Geometry>`): A reference to the geometry object that stores the generated slice vertices and indices [S2].
*   `mBox` (`AABB`): The axis-aligned bounding box enclosing the volume [S2].
*   `mTexCoord[8]` (`fvec3[8]`): An array of 8 `float3` values storing the texture coordinates for the 8 corners of the volume bounding box [S2].

**Numbered Steps:**
1.  **Initialization:** Create a `vl::SlicedVolume` object and bind it to an `Actor` using `bindActor(Actor *actor)` [S1, unofficial][S2]. Set the slice count using `setSliceCount(int count)` [S2]. Define the volume's bounding box using `setBox(const AABB &box)` [S2].
2.  **Texture Coordinate Generation:** Generate texture coordinates for the 8 box corners of the volume [S2].
    *   For the full volume: Call `generateTextureCoordinates(const ivec3 &size)` where `size` is the image dimensions (width, height, depth) [S1, unofficial][S2].
    *   For a subset: Call `generateTextureCoordinates(const ivec3 &img_size, const ivec3 &min_corner, const ivec3 &max_corner)` to visualize a specific region defined by `min_corner` and `max_corner` [S2].
3.  **Shader and Uniform Setup (GLSL Mode):**
    *   Attach the volume luminance vertex and fragment shaders (`volume_luminance_light.vs`, `volume_luminance_light.fs`) to the `GLSLProgram` if using `IF_LUMINANCE` images [S1, unofficial].
    *   Bind the volume data as a 3D texture to texture unit 0. Set the uniform `volume_texunit` to 0 [S1, unofficial].
    *   **Gradient Handling:**
        *   If `PRECOMPUTE_GRADIENT` is `true`: Generate gradient normals using `vl::genGradientNormals(img)` [S1, unofficial]. Bind this gradient texture to texture unit 2 (format `TF_RGBA8`) [S1, unofficial]. Set uniform `precomputed_gradient` to 1 and `gradient_texunit` to 2 [S1, unofficial].
        *   If `PRECOMPUTE_GRADIENT` is `false`: Set uniform `precomputed_gradient` to 0 [S1, unofficial]. Set uniform `gradient_delta` to `fvec3(0.5f/img->width(), 0.5f/img->height(), 0.5f/img->depth())` for on-the-fly normal computation in the shader [S1, unofficial].
    *   Disable alpha testing (`EN_ALPHA_TEST`) because fragment discarding is handled inside the fragment shader [S1, unofficial].
    *   Bind a transfer function texture (e.g., color spectrum) to texture unit 1 if applicable, setting `trfunc_texunit` and `trfunc_delta` uniforms [S1, unofficial].
4.  **Uniform Updates (Per Frame):** Call `updateUniforms()` before rendering [S2]. This updates up to 4 lights in object space via uniforms `light_position[4]` and `light_enable[4]`, computed from lights bound to the current Shader [S2]. Set the uniform `eye_position` to the camera position in object space for specular highlights [S2].
5.  **Rendering:** The `SlicedVolume` generates $N$ viewport-aligned slice geometry for the bound Actor [S2]. Render the Actor using the specified `GLSLProgram` [S2]. The slices sample the 3D volume texture using the interpolated texture coordinates derived from the 8 box corners [S2].

**Formulas:**
*   Gradient delta for on-the-fly normal computation:
    $$ \Delta_{grad} = \left( \frac{0.5}{W}, \frac{0.5}{H}, \frac{0.5}{D} \right) $$
    where $W$, $H$, and $D$ are the width, height, and depth of the input volume image, respectively [S1, unofficial].

**Parameters:**
*   `SLICE_COUNT` (`int`): The number of viewport-aligned slices. Higher values yield better quality but slower rendering. Typical value: 1000 [S1, unofficial][S2].
*   `PRECOMPUTE_GRADIENT` (`bool`): If `true`, generates a separate 3D texture with precomputed gradient normals to speed up fragment shader lighting. Requires `USE_GLSL` [S1, unofficial].
*   `val_threshold` (`float`): A shader uniform controlling the alpha bias/threshold level for volume visualization. Range: 0.0 to 1.0. Modified via mouse wheel [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Requires OpenGL 3D texture support (`Has_Texture_3D`) or GLSL support (`Has_GLSL`). If neither is available, the application exits [S1, unofficial].
*   Failure to call `generateTextureCoordinates` or using incorrect coordinates results in visualizing the entire volume [S2].
*   Non-GLSL mode precomputes the entire volume with transfer function and lighting into a single RGB texture, disabling dynamic lighting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions to ensure self-containment
class BoundingBox:
    def __init__(self, min_pt, max_pt): self.min, self.max = min_pt, max_pt
class Texture3D:
    def __init__(self, data, fmt="TF_RGBA8"): self.data, self.fmt = data, fmt
class ShaderProgram:
    def __init__(self): self.uniforms, self.samplers, self.alpha_test = {}, {}, True
    def set_uniform_i(self, k, v): self.uniforms[k] = v
    def set_uniform_f(self, k, v): self.uniforms[k] = v
    def set_uniform_vec3(self, k, v): self.uniforms[k] = v
    def set_sampler(self, unit, tex): self.samplers[unit] = tex
    def disable_alpha_test(self): self.alpha_test = False
def load_vertex_shader(path): return None # Standard graphics API call
def load_fragment_shader(path): return None # Standard graphics API call
def generate_gradient_normals(img): return img # Standard gradient computation
def create_transfer_function(size, c1, c2): return [c1, c2] # Standard transfer function generation

# 1. Initialization
volume_data = load_volume_data()
actor = Actor()
sliced_vol = SlicedVolumeRenderer()
sliced_vol.bind_actor(actor)
sliced_vol.set_slice_count(1000)
volume_box = BoundingBox(vec3(-10, -10, -10), vec3(10, 10, 10))
sliced_vol.set_box(volume_box)

# 2. Texture Coordinate Generation
w, h, d = volume_data.width, volume_data.height, volume_data.depth
sliced_vol.generate_texture_coordinates(ivec3(w, h, d))

# 3. Shader and Uniform Setup (GLSL Mode)
glsl_program = ShaderProgram()
glsl_program.attach_shader(load_vertex_shader("/glsl/volume_luminance_light.vs"))
glsl_program.attach_shader(load_fragment_shader("/glsl/volume_luminance_light.fs"))
actor.effect().shader().set_render_state(glsl_program)

# Bind volume data as 3D texture to unit 0
actor.effect().shader().set_sampler(0, Texture3D(volume_data))
actor.effect().shader().set_uniform_i("volume_texunit", 0)

# Gradient handling
PRECOMPUTE_GRADIENT = False
if PRECOMPUTE_GRADIENT:
    grad_img = generate_gradient_normals(volume_data)
    actor.effect().shader().set_sampler(2, Texture3D(grad_img, fmt="TF_RGBA8"))
    actor.effect().shader().set_uniform_i("precomputed_gradient", 1)
    actor.effect().shader().set_uniform_i("gradient_texunit", 2)
else:
    actor.effect().shader().set_uniform_i("precomputed_gradient", 0)
    delta = vec3(0.5 / w, 0.5 / h, 0.5 / d)
    actor.effect().shader().set_uniform_vec3("gradient_delta", delta)

# Disable alpha testing; discarding handled in fragment shader
actor.effect().shader().disable_alpha_test()

# Transfer function setup
trfunc_img = create_transfer_function(128, color1, color2)
actor.effect().shader().set_sampler(1, Texture3D(trfunc_img))
actor.effect().shader().set_uniform_i("trfunc_texunit", 1)
actor.effect().shader().set_uniform_f("trfunc_delta", 0.5 / trfunc_img.width)

# 4. Per-Frame Update
def on_render_start(actor, clock, camera, rend, shader):
    sliced_vol.update_uniforms(actor, clock, camera, rend, shader)
    # update_uniforms sets light_position[4], light_enable[4], eye_position

# 5. Rendering
renderer.render(actor)
```

## Subtopics

### [Interactive Slice and Point-Based Volume Rendering](4591-interactive-slice-and-point-based-volume-rendering.md)
Renders a 3D segmentation volume by dynamically extracting a 2D slice, uploading it to a 2D texture, and drawing a slice plane, while overlaying segmentation labels as 3D points. It differs by decoupling volumetric intensity from discrete labels, allowing for distinct rendering pipelines and per-label coloring. Choose when distinct label visualization and per-label coloring are required.

### [VolumeSlice Repaint](18015-volumeslice-repaint.md)
Renders a single volumetric slice onto an HTML5 Canvas by directly manipulating pixel data. It differs by using CPU-based pixel manipulation instead of WebGL shaders for the final compositing step. Choose for web browser visualization of scalar or label data without GPU shader reliance.

## Operating characteristics
*   **Time Complexity:** Rendering time increases linearly with the number of slices $N$ [S1, unofficial][S2].
*   **Memory Complexity:** Requires memory for the volume texture, the generated slice geometry, and optionally a precomputed gradient texture (if `PRECOMPUTE_GRADIENT` is true) [S1, unofficial].
*   **Performance:** Supports real-time lighting with up to 4 lights. Precomputing gradients can speed up rendering at the cost of additional memory [S1, unofficial].
*   **Strengths:** Real-time lighting and transfer functions; dynamic viewport alignment; flexible GLSL integration [S1, unofficial][S2].
*   **Limitations:** Requires OpenGL 3D texture support (`Has_Texture_3D`) or GLSL support (`Has_GLSL`); non-GLSL mode lacks dynamic lighting [S1, unofficial].
*   **When to use:** Real-time volume visualization with complex lighting and transfer functions [S1, unofficial][S2].
*   **When not to use:** When hardware lacks 3D texture or GLSL support; when static precomputed lighting is sufficient and dynamic lighting is not needed [S1, unofficial].

## Background
Sliced Volume Rendering was introduced as part of the Visualization Library (vl) framework [S2]. It is implemented via the `vl::SlicedVolume` class, which acts as an `ActorEventCallback` to generate viewport-aligned slice geometry on the fly [S2]. The method allows for virtually any visual effect through user-specified GLSL programs, supporting per-pixel lighting and transfer functions [S2]. It is documented in the "Sliced Volume Rendering with Transfer Functions and Lighting Tutorial" [S1, unofficial].

## Sources
[S1] Sliced Volume Rendering with Transfer Functions and Lighting Tutorial, https://visualizationlibrary.org/documentation/pag_guide_sliced_volume.html, fetched 2026-10-27 (unofficial)
[S2] SlicedVolume A ActorEventCallback used to render a volume using viewport aligned slices., https://visualizationlibrary.org/documentation/classvl_1_1_sliced_volume.html, fetched 2026-10-27
