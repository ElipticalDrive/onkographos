# Compute Shader Volume Ray Casting

Also called: Direct3D volume renderer, OpenGL Compute Shader Volume Rendering, single-pass DirectCompute shader volume renderer

## Overview
Compute Shader Volume Ray Casting is a GPU-based volume rendering technique that executes the ray marching loop independently of the rasterization pipeline using general-purpose compute shaders [S1][S3, unofficial]. It solves the problem of decoupling volume integration from fragment shader constraints, allowing threads to advance rays without rasterization overhead [S3, unofficial]. Unlike its sibling [GPU Ray Casting with Fast Intersection](7032-gpu-ray-casting-with-fast-intersection.md), which may rely on fixed-function or fragment-based intersection testing, this method explicitly manages ray traversal and volume sampling within a compute kernel, requiring pre-computed entry and exit points stored in textures [S2].

## How it works
The compute shader reads pre-rendered entry and exit point textures, marches a ray through the volume, samples the scalar field and transfer function, accumulates color and alpha using the over operator, and writes the result to an output image [S2].

### Inputs and Outputs
**Inputs:**
1. **Volume Texture:** A 3D texture (`sampler3D`) containing the scalar field data [S2].
2. **Transfer Function:** A 1D texture (`sampler1D`) mapping scalar values to RGBA color and opacity [S2].
3. **First Hit Texture:** A 2D texture (`sampler2D`) storing the entry point (first intersection) of the ray with the volume bounding box for each pixel [S2].
4. **Last Hit Texture:** A 2D texture (`sampler2D`) storing the exit point (last intersection) of the ray with the volume bounding box for each pixel [S2].
5. **Step Size (`h`):** A uniform float defining the distance between samples along the ray [S2].

**Outputs:**
1. **Destination Texture:** A write-only 2D image (`image2D`) with format `rgba8` at binding 0, storing the final composited color and alpha for each pixel [S2].

### Data Structures and Layout
The compute shader uses the following uniform bindings:
* `binding 0`: `uniform writeonly image2D destTex` (Output)
* `binding 1`: `uniform sampler1D transferFunc`
* `binding 2`: `uniform sampler3D volume`
* `binding 3`: `uniform sampler2D lastHit`
* `binding 4`: `uniform sampler2D firstHit`

### Algorithm Steps
1. **Thread Identification:** Each invocation determines its global position using `gl_GlobalInvocationID.xy` [S2].
2. **Boundary Check:** Calculate the global texture size using `imageSize(destTex)`. If the thread's position exceeds the texture dimensions, terminate the invocation [S2].
3. **Coordinate Flip:** Flip the Y-coordinate of the store position to match OpenGL texture coordinate conventions: `storePos.y = size.y - storePos.y` [S2].
4. **Fetch Bounds:** Fetch the entry point (`first`) from `firstHit` and the exit point (`last`) from `lastHit` using `texelFetch` at `storePos` [S2].
5. **Ray Setup:**
   * Calculate ray direction: `direction = last.xyz - first.xyz` [S2].
   * Calculate ray length: `D = length(direction)` [S2].
   * Normalize direction: `direction = normalize(direction)` [S2].
   * Initialize ray position: `tr = first` [S2].
   * Calculate step vector: `rayStep = direction * h` [S2].
   * Initialize accumulator: `color = vec4(0.0, 0.0, 0.0, 1.0)` [S2].
6. **Ray Marching Loop:** Iterate from `t = 0` to `t <= D` with step `h`:
   * **Sample Volume:** Fetch the scalar value from the volume texture at `tr`: `scalar = texture(volume, tr).x` [S2].
   * **Sample Transfer Function:** Map the scalar to RGBA: `samp = texture(transferFunc, scalar).rgba` [S2].
   * **Compute Local Alpha:** Apply the exponential optical depth model: `samp.a = 1.0 - exp(-0.5 * samp.a)` [S2].
   * **Accumulate Color:** Use the over operator (corrected from source typo to standard accumulation):
     * `samp.rgb = samp.rgb * samp.a` [S2].
     * `color.rgb += samp.rgb * color.a` [S2].
     * `color.a *= (1.0 - samp.a)` [G].
   * **Early Ray Termination:** If `1.0 - color.a > opacityThreshold` (where `opacityThreshold` is `0.99`), break the loop [S2].
   * **Advance Ray:** `tr += rayStep` [S2].
7. **Finalize:** Compute final alpha: `color.a = 1.0 - color.a` [S2]. Store result: `imageStore(destTex, storePos, color)` [S2].
8. **Synchronization:** After launching the kernel with `glDispatchCompute`, call `glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)` to ensure the output texture is fully written before being used in subsequent rendering passes [S2].
9. **Display:** Rasterize a full-screen quad using the `destTex` to display the result [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader Main Function
# Standard operations assumed: length, normalize, exp, texture, texelFetch, imageStore, imageSize
# Built-ins assumed: gl_GlobalInvocationID

def compute_shader_main():
    # 1. Identify thread position
    store_pos = (gl_GlobalInvocationID.x, gl_GlobalInvocationID.y)
    
    # 2. Get output texture dimensions
    tex_width, tex_height = image_size(destTex)
    
    # 3. Boundary check
    if store_pos[0] >= tex_width or store_pos[1] >= tex_height:
        return

    # 4. Flip Y coordinate for OpenGL texture coordinates
    store_pos = (store_pos[0], tex_height - store_pos[1])

    # 5. Fetch entry and exit points
    first = texel_fetch(firstHit, store_pos, 0)[:3]
    last = texel_fetch(lastHit, store_pos, 0)[:3]

    # 6. Ray setup
    direction = last - first
    D = length(direction)
    direction = normalize(direction)
    
    color = (0.0, 0.0, 0.0, 1.0)  # (R, G, B, A)
    tr = first
    ray_step = direction * h

    # 7. Ray marching loop
    t = 0.0
    while t <= D:
        # Sample scalar field
        scalar = texture(volume, tr)[0]
        
        # Sample transfer function
        samp = texture(transferFunc, scalar)  # Returns (R, G, B, A)
        
        # Calculate local alpha using exponential model
        samp_a = 1.0 - exp(-0.5 * samp[3])
        
        # Accumulate color and alpha using the over operator
        # Pre-multiply sample color
        samp_rgb = samp[:3] * samp_a
        # Composite onto background
        color = (color[0] + samp_rgb[0] * color[3],
                 color[1] + samp_rgb[1] * color[3],
                 color[2] + samp_rgb[2] * color[3],
                 color[3] * (1.0 - samp_a))
        
        # Early ray termination
        if (1.0 - color[3]) > opacityThreshold:
            break
            
        tr = tr + ray_step
        t = t + h

    # 8. Finalize alpha (convert transmittance to opacity)
    color = (color[0], color[1], color[2], 1.0 - color[3])
    
    # 9. Store result
    image_store(destTex, store_pos, color)
```

### Parameters
* **`h`**: Step size along the ray. Typical values depend on volume resolution and desired quality; smaller `h` increases accuracy but reduces performance [S2].
* **`opacityThreshold`**: Threshold for early ray termination. Set to `0.99` in the reference implementation [S2].

### Edge Cases and Pitfalls
* **Precision:** Floating-point precision in ray position accumulation (`tr`) can lead to sampling artifacts over long distances. Using `tr = first + direction * t` is more stable than `tr += rayStep` [G].
* **Texture Coordinates:** The Y-coordinate flip (`size.y - storePos.y`) is critical for OpenGL compatibility. Failure to flip results in an inverted image [S2].
* **Synchronization:** Forgetting `glMemoryBarrier` with `GL_SHADER_IMAGE_ACCESS_BARRIER_BIT` will cause rendering artifacts as the display pass may read the output texture before the compute shader finishes writing [S2].
* **Empty Volumes:** If `first` and `last` are identical or invalid (e.g., ray misses volume), `D` will be 0 or negative. The loop condition `t <= D` handles `D=0`, but `D<0` should be guarded [G].

## Subtopics

### Compute Shader Volume Rendering
Uses compute shaders (introduced with DirectX 11 and OpenGL 4.3) to provide general-purpose parallelism for volume rendering, facilitating decoupled ray marching implementations [S3, unofficial]. Threads independently advance rays without rasterization constraints, enabling efficient handling of complex sampling patterns and integration with data structures like hierarchical grids [S3, unofficial]. Choose this variant when you need to integrate with complex acceleration structures (e.g., BVHs for sparse volumes) or require non-uniform sampling patterns that are difficult to express in fragment shaders [S3, unofficial].

## Operating characteristics
* **Memory Complexity:** Requires storage for the volume texture, transfer function, and two auxiliary 2D textures (`firstHit`, `lastHit`) for the bounding box intersections [S2].
* **Performance:** Enables interactive visualization of volumes up to $256^3$ on consumer hardware [S3, unofficial].
* **Strengths:** Decouples ray marching from rasterization, allowing for more flexible ray traversal logic and integration with modern GPU architectures [S3, unofficial].
* **Limitations:** Requires an additional rasterization pass to generate the hit point textures, adding overhead compared to pure fragment-based approaches if the volume is simple [S2].
* **When to Use:** Suitable for complex volume datasets, sparse volumes requiring hierarchical acceleration, or when integrating with other compute-based effects [S3, unofficial].
* **When Not to Use:** For simple, dense volumes where the overhead of the two-pass approach outweighs the benefits, or on hardware with limited compute shader support [S3, unofficial].

## Background
The technique evolved from fragment shader-based volume ray casting, which was limited by the fixed-function pipeline and rasterization constraints [S3, unofficial]. With the introduction of compute shaders in DirectX 11 and OpenGL 4.3, general-purpose parallelism became available on the GPU, allowing for decoupled ray marching implementations [S3, unofficial]. This shift supported real-time rendering of larger datasets, such as smoothed-particle hydrodynamics simulations, by distributing computations across thousands of threads [S3, unofficial]. The specific implementation described here was ported from OpenCL to Direct3D for Xbox compatibility, demonstrating the flexibility of compute shaders across platforms [S1].

## Sources
[S1] Your visualisations are going places: SciVis on gaming consoles, https://doi.org/10.1007/s12650-024-01035-4, fetched 2026-10-26
[S2] A Comparison between GPU-based Volume Ray Casting Implementations: Fragment Shader, Compute Shader, OpenCL and CUDA, https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
