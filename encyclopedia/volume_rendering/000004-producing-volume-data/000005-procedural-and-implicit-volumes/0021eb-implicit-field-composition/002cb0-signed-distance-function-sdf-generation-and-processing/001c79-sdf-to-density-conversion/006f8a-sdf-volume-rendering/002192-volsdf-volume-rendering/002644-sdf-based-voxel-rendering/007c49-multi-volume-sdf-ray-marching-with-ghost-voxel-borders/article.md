# Multi-Volume SDF Ray Marching with Ghost Voxel Borders

Also called: Multi-volume continuous smooth surface rendering, Ray marching SDF rendering with ghost borders

## Overview
Multi-Volume SDF Ray Marching with Ghost Voxel Borders is a GPU-accelerated volume rendering technique that renders signed distance fields (SDFs) stored in a large 3D grid of textures using ray marching [S1, unofficial]. It solves the problem of rendering large-scale scenes composed of multiple discrete volume textures by employing a multi-volume grid (typically 8x8x8) and ghost voxel borders to eliminate visible seams or cracks at volume boundaries without requiring neighbor blending during the rendering pass [S1, unofficial]. It builds on [SDF-based Voxel Rendering](3728-sdf-based-voxel-rendering.md) by replacing simple voxel center evaluation with continuous sphere tracing through SDF data [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Camera position (`camera_pos`) and direction (`camera_dir`) passed via push constants [S1, unofficial].
- A uniform array of 512 `sampler3D` textures (`volumeTextures[512]`) representing an 8x8x8 grid of volumes [S1, unofficial].
- Global grid parameters: `GRID_SIZE` (8), `VOLUME_WORLD_SIZE` (2.0), `RES` (128), `GHOST` (1), `TEX_RES` (130) [S1, unofficial].
- Ray marching parameters: `MAX_STEPS` (1024), `MIN_DIST` (0.0001), `MAX_DIST` (200.0), `SURFACE_THRESHOLD` (0.01), `MAX_STEP_SIZE` (0.02) [S1, unofficial].
- `USE_NEIGHBOR_BLEND` flag (default `false`) [S1, unofficial].

**Output:**
- A 2D image (framebuffer) where each pixel is colored based on the first surface intersection found along the ray [S1, unofficial].

### Data Structures
- **Grid Layout:** An 8x8x8 grid of 3D textures, where each texture corresponds to one cell in the world grid [S1, unofficial].
- **Texture Resolution:** Each volume texture has a logical resolution of `RES = 128` voxels, with a physical texture size of `TEX_RES = RES + 2 * GHOST = 130` voxels per dimension to accommodate ghost borders [S1, unofficial].
- **SDF Encoding:** SDF values are stored in the red channel of the texture. The stored value `encoded` (range [0, 1]) is decoded to world-space distance using $sdf_{voxels} = (encoded - 0.5) \times 60.0$ and $sdf_{world} = sdf_{voxels} \times voxel\_size$, where $voxel\_size = VOLUME\_WORLD\_SIZE / RES$ [S1, unofficial].
- **Ray Structure:** Defined by origin `vec3` and direction `vec3` [S1, unofficial].

### Numbered Steps
1. **Compute Shader Dispatch:** Dispatch a compute shader with a local work group size of 16x16 pixels, where each work item processes one pixel [S1, unofficial].
2. **Ray Generation:** Construct a ray with origin `camera_pos` and direction `camera_dir` from push constants [S1, unofficial].
3. **Ray-AABB Intersection:** Intersect the ray with the global grid bounding box defined by $[-grid\_extent, grid\_extent]$, where $grid\_extent = VOLUME\_WORLD\_SIZE \times GRID\_SIZE \times 0.5$ [S1, unofficial]. Calculate entry (`t_near`) and exit (`t_far`) distances [S1, unofficial]. If `t_far < 0` or `t_near > t_far`, return the background color [S1, unofficial].
4. **Dithered Start:** Calculate a dithered offset using interleaved gradient noise based on pixel coordinates to break up banding [S1, unofficial]. Set the start distance $t = \max(t\_near + dither\_offset, MIN\_DIST)$ [S1, unofficial].
5. **Ray Marching Loop:** Iterate up to `MAX_STEPS` times [S1, unofficial]. Calculate current position $pos = ray.origin + t \times ray.direction$ [S1, unofficial]. Evaluate $d = sample\_sdf(pos)$ [S1, unofficial]. If $d < SURFACE\_THRESHOLD$, a surface is hit [S1, unofficial]. Calculate normal, lighting, and return color [S1, unofficial]. Advance $t$ by $\min(d, MAX\_STEP\_SIZE)$ [S1, unofficial].
6. **Background:** If no surface is hit, return the gradient background based on ray direction Y [S1, unofficial].

### Formulas and Definitions
**Ray-AABB Intersection:**
Given ray origin $O$, direction $D$, box min $B_{min}$, box max $B_{max}$:
$$ t_0 = \frac{B_{min} - O}{D}, \quad t_1 = \frac{B_{max} - O}{D} $$
$$ t_{min} = \min(t_0, t_1), \quad t_{max} = \max(t_0, t_1) $$
$$ t_{near} = \max(t_{min}.x, t_{min}.y, t_{min}.z) $$
$$ t_{far} = \min(t_{max}.x, t_{max}.y, t_{max}.z) $$
[Source: S1, unofficial code snippet]

**SDF Sampling (`sample_sdf`):**
1. Compute grid cell index: $grid\_pos = \frac{pos + VOLUME\_WORLD\_SIZE \times GRID\_SIZE \times 0.5}{VOLUME\_WORLD\_SIZE}$ and $grid\_cell = \lfloor grid\_pos \rfloor$ [S1, unofficial].
2. If $grid\_cell$ is outside $[0, GRID\_SIZE)$, return 100.0 [S1, unofficial].
3. Compute local UV: $uv = fract(grid\_pos)$ [S1, unofficial].
4. If `USE_NEIGHBOR_BLEND` is false or not near boundary, sample single volume texture [S1, unofficial].
5. Neighbor blending is disabled by default because ghost borders make it unnecessary [S1, unofficial].

**Volume Texture Sampling (`sample_volume_texture`):**
1. Remap UV from $[0,1]$ to texture coordinates accounting for ghost borders: $uv_{tex} = \frac{uv \times RES + vec3(GHOST)}{TEX\_RES}$ [S1, unofficial].
2. Clamp $uv_{tex}$ to $[0,1]$ [S1, unofficial].
3. Sample red channel from `volumeTextures[volume_idx]` [S1, unofficial].
4. Decode SDF: $sdf_{voxels} = (encoded - 0.5) \times 60.0$ [S1, unofficial].
5. Convert to world units: $sdf_{world} = sdf_{voxels} \times (VOLUME\_WORLD\_SIZE / RES)$ [S1, unofficial].

**Normal Calculation:**
Compute normal using central differences with epsilon $\epsilon = (VOLUME\_WORLD\_SIZE / 128.0) \times 0.75$:
$$ n = sample\_sdf(pos - \epsilon) - sample\_sdf(pos + \epsilon) $$
Normalize if $|n| > 0.00001$ [S1, unofficial].

**Lighting:**
Apply Lambert diffuse shading with a directional light [S1, unofficial]. Optional soft shadows via SDF marching are supported [S1, unofficial].

**Background:**
$$ t = 0.5 \times (direction.y + 1.0) $$
$$ color = mix(vec3(0.1, 0.1, 0.2), vec3(0.4, 0.5, 0.6), t) $$
[Source: S1, unofficial code snippet]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
GRID_SIZE = 8
VOLUME_WORLD_SIZE = 2.0
RES = 128
GHOST = 1
TEX_RES = 130
MAX_STEPS = 1024
MIN_DIST = 0.0001
MAX_DIST = 200.0
SURFACE_THRESHOLD = 0.01
MAX_STEP_SIZE = 0.02
USE_NEIGHBOR_BLEND = False
VOXEL_SIZE = VOLUME_WORLD_SIZE / RES
EPSILON = (VOLUME_WORLD_SIZE / 128.0) * 0.75

# Standard math helpers [G]
def fract(x): return x - floor(x)
def clamp(v, lo, hi): return max(lo, min(hi, v))
def normalize(v): return v / length(v)
def length(v): return (v.x**2 + v.y**2 + v.z**2)**0.5
def dot(a, b): return a.x*b.x + a.y*b.y + a.z*b.z
def mix(a, b, t): return a + t * (b - a)

# Interleaved gradient noise function
def interleaved_gradient_noise(pixel):
    return fract(52.9829189 * fract(0.06711056 * pixel.x + 0.00583715 * pixel.y))

# Ray-AABB intersection
def intersect_aabb(ray_origin, ray_dir, box_min, box_max):
    inv_dir = 1.0 / ray_dir
    t0 = (box_min - ray_origin) * inv_dir
    t1 = (box_max - ray_origin) * inv_dir
    t_min = min(t0, t1)
    t_max = max(t0, t1)
    t_near = max(t_min.x, t_min.y, t_min.z)
    t_far = min(t_max.x, t_max.y, t_max.z)
    return t_near, t_far

# Sample SDF at world position
def sample_sdf(pos, volumeTextures):
    grid_extent = VOLUME_WORLD_SIZE * GRID_SIZE * 0.5
    grid_pos = (pos + grid_extent) / VOLUME_WORLD_SIZE
    grid_cell = floor(grid_pos)
    
    if any(grid_cell < 0) or any(grid_cell >= GRID_SIZE):
        return 100.0
    
    uv = fract(grid_pos)
    
    # Convert 3D grid cell to 1D texture index
    volume_idx = grid_cell[0] + grid_cell[1] * GRID_SIZE + grid_cell[2] * GRID_SIZE * GRID_SIZE
    
    # Remap UV to texture coordinates with ghost borders
    uv_tex = (uv * RES + GHOST) / TEX_RES
    uv_tex = clamp(uv_tex, 0.0, 1.0)
    
    # Sample texture (simplified point lookup)
    encoded = sample_3d_texture(volumeTextures[volume_idx], uv_tex)
    
    # Decode SDF
    sdf_voxels = (encoded - 0.5) * 60.0
    sdf_world = sdf_voxels * VOXEL_SIZE
    
    return sdf_world

# Simple 3D texture sampler [G]
def sample_3d_texture(tex_data, uv):
    # tex_data is a 3D list/array of shape (TEX_RES, TEX_RES, TEX_RES)
    ix = int(uv.x * (TEX_RES - 1))
    iy = int(uv.y * (TEX_RES - 1))
    iz = int(uv.z * (TEX_RES - 1))
    ix = clamp(ix, 0, TEX_RES - 1)
    iy = clamp(iy, 0, TEX_RES - 1)
    iz = clamp(iz, 0, TEX_RES - 1)
    return tex_data[ix][iy][iz]

# Main ray marching function
def render_pixel(pixel_coords, camera_pos, camera_dir, volumeTextures):
    ray_origin = camera_pos
    ray_dir = normalize(camera_dir)
    
    grid_extent = VOLUME_WORLD_SIZE * GRID_SIZE * 0.5
    box_min = vec3(-grid_extent)
    box_max = vec3(grid_extent)
    
    t_near, t_far = intersect_aabb(ray_origin, ray_dir, box_min, box_max)
    
    if t_far < 0 or t_near > t_far:
        return background(ray_dir)
    
    dither = interleaved_gradient_noise(pixel_coords)
    dither_offset = (dither - 0.5) * 0.002
    t = max(t_near + dither_offset, MIN_DIST)
    
    for i in range(MAX_STEPS):
        if t > MAX_DIST:
            break
            
        pos = ray_origin + t * ray_dir
        d = sample_sdf(pos, volumeTextures)
        
        if d < SURFACE_THRESHOLD:
            n = sample_sdf(pos - EPSILON, volumeTextures) - sample_sdf(pos + EPSILON, volumeTextures)
            if length(n) > 0.00001:
                n = normalize(n)
            else:
                n = vec3(0, 1, 0)
            
            light_dir = normalize(vec3(1, 1, 1))
            diff = max(dot(n, light_dir), 0.0)
            color = vec3(diff)
            
            return color
        
        step = min(d, MAX_STEP_SIZE)
        t += step
    
    return background(ray_dir)

# Background gradient
def background(direction):
    t = 0.5 * (direction.y + 1.0)
    return mix(vec3(0.1, 0.1, 0.2), vec3(0.4, 0.5, 0.6), t)
```

### Edge Cases and Pitfalls
- **Boundaries:** If `grid_cell` is outside $[0, GRID\_SIZE)$, the function returns 100.0, effectively treating the area as empty space [S1, unofficial].
- **Ghost Borders:** If `USE_NEIGHBOR_BLEND` is false, the renderer relies entirely on ghost voxel borders to prevent seams [S1, unofficial].
- **Step Size:** `MAX_STEP_SIZE` is set to 0.02 to reduce banding [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method is GPU-accelerated using Vulkan compute shaders with a local work group size of 16x16 pixels [S1, unofficial].
- **Strengths:** Eliminates seams at volume boundaries without runtime blending overhead; supports large-scale scenes via grid decomposition; efficient sphere tracing [S1, unofficial].
- **Limitations:** Requires pre-computed SDF volumes; ghost borders increase memory usage; limited to static scenes unless volumes are updated [S1, unofficial].
- **When to use:** Large-scale scenes with multiple discrete volume components where seamless rendering is critical [S1, unofficial].
- **When not to use:** Scenes requiring dynamic volume updates or complex internal structures not representable by SDFs [S1, unofficial].

## Background
This method was implemented as a Vulkan-based volume renderer for signed distance fields (SDFs) using compute shaders [S1, unofficial]. It demonstrates multi-volume continuous smooth surface rendering with ray marching, lighting, and ghost voxel border handling to eliminate seams [S1, unofficial]. The project was created by Ahmed Ali Adeel [S1, unofficial].

## Sources
[S1] ahmadaliadeel/multi-volume-sdf-raymarching, https://github.com/ahmadaliadeel/multi-volume-sdf-raymarching, fetched 2026-11-02 (unofficial)
