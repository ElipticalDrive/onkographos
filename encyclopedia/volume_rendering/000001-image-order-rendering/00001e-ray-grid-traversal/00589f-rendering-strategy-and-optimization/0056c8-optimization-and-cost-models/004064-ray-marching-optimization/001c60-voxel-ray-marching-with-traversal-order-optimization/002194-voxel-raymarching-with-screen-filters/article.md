# Voxel Raymarching with Screen Filters

Also called: Voxel Transparency Shader

## Overview
Voxel Raymarching with Screen Filters is a fragment shader technique for rendering transparent voxels that combines ray-marched lighting with screen-space filtering passes and explicit velocity/depth buffer generation [S1, unofficial]. It differs from its parent, [Voxel Ray Marching with Traversal Order Optimization](1251-voxel-ray-marching-with-traversal-order-optimization.md), by extending the basic traversal loop with lighting calculations (specular, diffuse, emissive) and explicit screen-space filtering passes [S1, unofficial]. Unlike [Voxel Visualization Ray Marcher](3432-voxel-visualization-ray-marcher.md), which uses fixed-step marching and pre-computed origins, this method uses the ray direction passed as an input parameter and applies screen filters based on hit status [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin, ray direction, scene data (world width, time, screen filter ID, tonemap mode), camera data (previous position/rotation), previous depth texture, color texture [S1, unofficial].
*   **Outputs:** Final color (written to `colorTexture`), velocity vector (written to `velocityTexture`), depth value (written to `currentDepthTexture`), world position (written to `positionTexture` if no filter) [S1, unofficial].

**Data Structures:**
*   `RayHit`: Struct containing `status` (int: 0=empty, 2=world hit, 3=out of bounds), `position` (vec3<f32>), `normal` (vec3<f32>), `uv` (vec2<f32>), `worldUV` (vec2<f32>), `voxelData` (u32), `iterations` (u32) [S1, unofficial].
*   `VoxelData` (u32): Packed 32-bit integer. Bits 7–4 store `albedoIndex` (4 bits, 0-15). Bits 3–0 store `materialIndex` (4 bits, 0-15) [S1, unofficial].
*   `SceneData`: Contains `worldWidth` (f32), `time` (f32), `screenFilter` (int), `tonemap` (int) [S1, unofficial].
*   `CameraData`: Contains `position` (vec3<f32>), `prevPosition` (vec3<f32>), `prevRotation` (mat4<f32>) [S1, unofficial].
*   `Material`: Struct with `emissive` (bool), `specular` (f32) [S1, unofficial].
*   `COLORS`: Array of 16 `vec3<f32>` albedos [S1, unofficial].
*   `MATERIALS`: Array of 16 `Material` structs [G].

**Steps:**

1.  **Ray Marching:**
    *   Initialize `rayPos = floor(rayOrigin)` [S1, unofficial].
    *   Compute `rayStep = sign(rayDir)` [S1, unofficial].
    *   Compute `maxTranslation = ((0.5 + rayPos) + 0.5 * rayStep - rayOrigin) / rayDir` [S1, unofficial].
    *   Compute `deltaTranslation = rayStep / rayDir` [S1, unofficial].
    *   Loop `steps` from 0 to `maxSteps`:
        *   Sample `voxelData = GetVoxel(vec3<u32>(rayPos))` [S1, unofficial].
        *   If `voxelData != 0`:
            *   Compute intersection depth with voxel box `[rayPos, rayPos + 1.0]` using `RayBoxIntersect` [S1, unofficial].
            *   Compute `intersectionPosition = rayOrigin + rayDir * intersectionDepth` [S1, unofficial].
            *   Compute `direction = intersectionPosition - (rayPos + 0.5)` [S1, unofficial].
            *   Compute `absoluteDirection = abs(direction)` [S1, unofficial].
            *   Determine `intersectionNormal` and `uv` based on dominant axis of `absoluteDirection`:
                *   If `absoluteDirection.y` is max: `normal = (0, sign(direction.y), 0)`, `uv = (fract(intersectionPosition.x), fract(intersectionPosition.z))` [S1, unofficial].
                *   Else: `normal = (0, 0, sign(direction.z))`, `uv = (fract(intersectionPosition.x), fract(intersectionPosition.y))` [S1, unofficial].
            *   Set `result` with `status=2`, `position=intersectionPosition`, `normal`, `uv`, `worldUV`, `voxelData`, `iterations=steps`. Return `result` [S1, unofficial].
        *   Advance ray:
            *   `rayAdvanceMask = maxTranslation.xyz <= min(maxTranslation.yzx, maxTranslation.zxy)` [S1, unofficial].
            *   `maxTranslation += rayAdvanceMask * deltaTranslation` [S1, unofficial].
            *   `rayPos += rayAdvanceMask * rayStep` [S1, unofficial].
            *   `steps += 1` [S1, unofficial].
            *   Check bounds: If `rayPos` out of `[0, worldSize)`, set `status=3`, return [S1, unofficial].
    *   If loop finishes without hit, set `status=0`, compute final position via `RayBoxIntersect`, return [S1, unofficial].

2.  **Hit Processing:**
    *   Let `hitWorld = (result.status == 2)` [S1, unofficial].
    *   If `hitWorld`:
        *   Extract `albedoIndex = (result.voxelData >> 4) & 0xF` [S1, unofficial].
        *   Extract `materialIndex = result.voxelData & 0xF` [S1, unofficial].
        *   `albedo = COLORS[albedoIndex]` [S1, unofficial].
        *   `material = MATERIALS[materialIndex]` [G].
        *   Initialize `color = vec3<f32>(0.0)`, `throughput = vec3<f32>(1.0)`, `bounceCount = 0` [G].
        *   **Lighting Loop (Single Bounce in Source):**
            *   Compute `seed = (result.position + vec3<f32>(sceneData.time * 17.0, sceneData.time * 29.0, sceneData.time * 41.0)) * f32(pixelPos.x) / f32(pixelPos.y)` [S1, unofficial].
            *   Compute `specularDir = reflect(rayDir, result.normal)` [S1, unofficial].
            *   Compute `diffuseDir = normalize(result.normal + RandomDirection(seed))` [S1, unofficial].
            *   If `material.emissive`: `color += throughput * albedo`; break loop [S1, unofficial].
            *   If `material.specular > 0.0`: `bounceCount += 1`; `throughput *= (1.0 - material.specular * 0.1)` [S1, unofficial].
            *   Compute `sunContribution = Sunlight(result.position, result.normal)` [S1, unofficial].
            *   `color += throughput * (albedo * sunContribution) * (1.0 - material.specular)` [S1, unofficial].
            *   `throughput *= albedo` [S1, unofficial].
            *   Update `rayDir = mix(diffuseDir, specularDir, material.specular)` [S1, unofficial].
            *   Update `rayPos = result.position - 0.001 * rayDir` [S1, unofficial].
        *   If skybox hit (else branch of world hit, i.e., `status != 2`): `color += throughput * Skybox(rayDir)` [S1, unofficial].
    *   **Screen Filters:**
        *   If `hitWorld && sceneData.screenFilter != 0`:
            *   Filter 1 (Normal): `color = (result.normal / 2.0) + 0.5` [S1, unofficial].
            *   Filter 2 (Position): `color = result.position / f32(sceneData.worldWidth)` [S1, unofficial].
            *   Filter 3 (Iterations): `color = vec3<f32>(1.0 - (f32(result.iterations) / 50.0))` [S1, unofficial].
            *   Filter 4 (Flat color): `norm = (result.normal / 2.0) + 0.5`; `brightness = norm.x * 0.2 + norm.y * 0.4 + norm.z * 0.6`; `color = albedo * brightness` [S1, unofficial].
            *   Filter 5 (Depth): `depth = distance(cameraData.position, result.position)`; `color = vec3<f32>(1.0 - depth / f32(sceneData.worldWidth) * 2.0)` [S1, unofficial].
            *   Filter 6 (Toon):
                *   Sample `d0` from `previousDepthTexture` at `pixelPos` [S1, unofficial].
                *   Sample `d1` at `pixelPos + (1,0)` [S1, unofficial].
                *   Sample `d2` at `pixelPos + (0,1)` [S1, unofficial].
                *   Sample `d3` at `pixelPos + (1,1)` [S1, unofficial].
                *   `mean = (d0 + d1 + d2 + d3) / 4.0` [S1, unofficial].
                *   `variance = (pow(d0 - mean, 2.0) + pow(d1 - mean, 2.0) + pow(d2 - mean, 2.0) + pow(d3 - mean, 2.0)) / 4.0` [S1, unofficial].
                *   `color = (vec3<f32>(1.0) - vec3<f32>(variance)) * albedo` [S1, unofficial].
        *   Else (No Filter):
            *   Write `result.position` to `positionTexture` [S1, unofficial].
            *   Apply Tonemapping: If `sceneData.tonemap == 0`, `color = tonemapACES(color)`. If `sceneData.tonemap == 1`, `color = tonemapReinhard(color)` [S1, unofficial].
    *   **Post-Processing:**
        *   `color = gammaCorrect(color)` [S1, unofficial].
        *   Write `color` to `colorTexture` [S1, unofficial].

3.  **Velocity and Depth Buffer Writing:**
    *   If `!hitWorld`:
        *   Write `vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0)` to `velocityTexture` [S1, unofficial].
        *   Write `vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0)` to `currentDepthTexture` [S1, unofficial].
    *   Else:
        *   `prevPixelPos = WorldToClipSpace(result.position, cameraData.prevPosition, cameraData.prevRotation)` [S1, unofficial].
        *   `pixelVelocity = vec2<f32>(pixelPos) - prevPixelPos` [S1, unofficial].
        *   Write `pixelVelocity` to `velocityTexture` [S1, unofficial].
        *   `depth = distance(cameraData.position, result.position)` [S1, unofficial].
        *   Write `depth` to `currentDepthTexture` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self * s
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def __neg__(self): return Vec3(-self.x, -self.y, -self.z)
    def __getitem__(self, i): return (self.x, self.y, self.z)[i]
    def __repr__(self): return f"Vec3({self.x}, {self.y}, {self.z})"

def floor_v(v): return Vec3(math.floor(v.x), math.floor(v.y), math.floor(v.z))
def sign_v(v): return Vec3(math.copysign(1.0, v.x), math.copysign(1.0, v.y), math.copysign(1.0, v.z))
def abs_v(v): return Vec3(abs(v.x), abs(v.y), abs(v.z))
def max_v(a, b): return Vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z))
def min_v(a, b): return Vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z))
def fract_v(v): return Vec3(v.x - math.floor(v.x), v.y - math.floor(v.y), v.z - math.floor(v.z))
def normalize_v(v):
    l = math.sqrt(v.x**2 + v.y**2 + v.z**2)
    return Vec3(v.x/l, v.y/l, v.z/l) if l > 1e-8 else Vec3(0,0,0)
def reflect_v(I, N): return I - 2.0 * (I.x*N.x + I.y*N.y + I.z*N.z) * N
def mix_v(a, b, t): return a + (b - a) * t
def distance_v(a, b): return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)
def gamma_correct(c): return Vec3(c.x**2.2, c.y**2.2, c.z**2.2)
def tonemap_aces(c): # Standard ACES approximation [G]
    a = c * (2.51 * (c + 0.03))
    b = c * (0.03 * c + 0.15)
    return a / (b + 1.0)
def tonemap_reinhard(c): # Standard Reinhard [G]
    return c / (1.0 + c)
def sun_light(pos, norm): return 1.0 # Standard directional light [G]
def skybox(dir): return Vec3(0.5, 0.5, 0.5) # Standard skybox [G]
def random_direction(seed): # Simple hash-based direction [G]
    h = seed * 127.1 + 311.7
    return normalize_v(Vec3(math.sin(h)*43758.5453, math.sin(h*3.14)*43758.5453, math.sin(h*7.89)*43758.5453))
def world_to_clip(pos, prev_pos, prev_rot): # Standard perspective projection [G]
    return Vec3(pos.x, pos.y, pos.z) # Simplified for pseudocode
def get_voxel(pos): return 0 # Placeholder for texture lookup
def write_texture(tex, pos, val): tex[pos] = val # Standard texture write

COLORS = [Vec3(1,1,1)] * 16
MATERIALS = [type('Mat', (), {'emissive': False, 'specular': 0.0})] * 16 # External lookup [G]

def ray_box_intersect(ray_origin, ray_dir, box_min, box_max):
    origin_to_box_max = (box_max - ray_origin) / ray_dir
    origin_to_box_min = (box_min - ray_origin) / ray_dir
    maximum_vector = max_v(origin_to_box_max, origin_to_box_min)
    minimum_vector = min_v(origin_to_box_max, origin_to_box_min)
    back_intersection_depth = min(maximum_vector.x, min(maximum_vector.y, maximum_vector.z))
    intersection_depth = max(max(minimum_vector.x, 0.0), max(minimum_vector.y, minimum_vector.z))
    return back_intersection_depth > intersection_depth, intersection_depth

def voxel_raymarching_with_screen_filters(pixel_pos, ray_origin, ray_dir, scene_data, camera_data, previous_depth_texture, color_texture, velocity_texture, current_depth_texture, position_texture):
    world_size = float(scene_data.world_width)
    ray_pos = floor_v(ray_origin)
    ray_step = sign_v(ray_dir)
    max_translation = (((Vec3(0.5, 0.5, 0.5) + ray_pos) + Vec3(0.5, 0.5, 0.5) * ray_step) - ray_origin) / ray_dir
    delta_translation = ray_step / ray_dir
    steps = 0
    max_steps = 50
    result_status = 0
    result_iterations = max_steps
    result_position = ray_origin
    result_normal = Vec3(0,0,0)
    result_uv = Vec3(0,0,0)
    result_world_uv = Vec3(0,0,0)
    result_voxel_data = 0

    while steps < max_steps:
        voxel_data = get_voxel(ray_pos)
        if voxel_data != 0:
            hit, intersection_depth = ray_box_intersect(ray_origin, ray_dir, ray_pos, ray_pos + Vec3(1.0, 1.0, 1.0))
            intersection_position = ray_origin + ray_dir * intersection_depth
            direction = intersection_position - (ray_pos + Vec3(0.5, 0.5, 0.5))
            absolute_direction = abs_v(direction)
            if absolute_direction.y > absolute_direction.x and absolute_direction.y > absolute_direction.z:
                intersection_normal = Vec3(0.0, math.copysign(1.0, direction.y), 0.0)
                result_uv = fract_v(intersection_position)
                result_world_uv = fract_v(intersection_position / world_size)
            else:
                intersection_normal = Vec3(0.0, 0.0, math.copysign(1.0, direction.z))
                result_uv = fract_v(intersection_position)
                result_world_uv = fract_v(intersection_position / world_size)
            result_status = 2
            result_position = intersection_position
            result_normal = intersection_normal
            result_voxel_data = voxel_data
            result_iterations = steps
            break
        ray_advance_mask_x = max_translation.x <= min(max_translation.y, max_translation.z)
        ray_advance_mask_y = max_translation.y <= min(max_translation.x, max_translation.z)
        ray_advance_mask_z = max_translation.z <= min(max_translation.x, max_translation.y)
        ray_advance_mask = Vec3(float(ray_advance_mask_x), float(ray_advance_mask_y), float(ray_advance_mask_z))
        max_translation = max_translation + ray_advance_mask * delta_translation
        ray_pos = ray_pos + ray_advance_mask * ray_step
        steps += 1
        if ray_pos.x >= world_size or ray_pos.x < 0.0 or ray_pos.y >= world_size or ray_pos.y < 0.0 or ray_pos.z >= world_size or ray_pos.z < 0.0:
            result_status = 3
            break
    if result_status == 0:
        hit, intersection_depth = ray_box_intersect(ray_origin, ray_dir, ray_pos, ray_pos + Vec3(1.0, 1.0, 1.0))
        result_position = ray_origin + ray_dir * intersection_depth

    hit_world = (result_status == 2)
    color = Vec3(0.0, 0.0, 0.0)
    throughput = Vec3(1.0, 1.0, 1.0)
    bounce_count = 0

    if hit_world:
        albedo_index = (result_voxel_data >> 4) & 0xF
        material_index = result_voxel_data & 0xF
        albedo = COLORS[albedo_index]
        material = MATERIALS[material_index]
        seed = (result_position + Vec3(scene_data.time * 17.0, scene_data.time * 29.0, scene_data.time * 41.0)) * float(pixel_pos.x) / float(pixel_pos.y) if pixel_pos.y != 0 else 0.0
        specular_dir = reflect_v(ray_dir, result_normal)
        diffuse_dir = normalize_v(result_normal + random_direction(seed))
        if material.emissive:
            color = color + throughput * albedo
        else:
            if material.specular > 0.0:
                bounce_count += 1
                throughput = throughput * (1.0 - material.specular * 0.1)
            sun_contribution = sun_light(result_position, result_normal)
            color = color + throughput * (albedo * sun_contribution) * (1.0 - material.specular)
            throughput = throughput * albedo
        ray_dir = mix_v(diffuse_dir, specular_dir, material.specular)
        ray_pos = result_position - Vec3(0.001, 0.001, 0.001) * ray_dir
    else:
        color = color + throughput * skybox(ray_dir)

    if hit_world and scene_data.screen_filter != 0:
        filter_id = scene_data.screen_filter
        if filter_id == 1:
            color = (result_normal / 2.0) + Vec3(0.5, 0.5, 0.5)
        elif filter_id == 2:
            color = result_position / world_size
        elif filter_id == 3:
            color = Vec3(1.0 - (float(result_iterations) / 50.0))
        elif filter_id == 4:
            norm = (result_normal / 2.0) + Vec3(0.5, 0.5, 0.5)
            brightness = norm.x * 0.2 + norm.y * 0.4 + norm.z * 0.6
            color = albedo * brightness
        elif filter_id == 5:
            depth = distance_v(camera_data.position, result_position)
            color = Vec3(1.0 - depth / world_size * 2.0)
        elif filter_id == 6:
            d0 = previous_depth_texture.sample(pixel_pos)
            d1 = previous_depth_texture.sample(pixel_pos + Vec3(1, 0, 0))
            d2 = previous_depth_texture.sample(pixel_pos + Vec3(0, 1, 0))
            d3 = previous_depth_texture.sample(pixel_pos + Vec3(1, 1, 0))
            mean = (d0 + d1 + d2 + d3) / 4.0
            variance = (pow(d0 - mean, 2.0) + pow(d1 - mean, 2.0) + pow(d2 - mean, 2.0) + pow(d3 - mean, 2.0)) / 4.0
            color = (Vec3(1.0, 1.0, 1.0) - Vec3(variance, variance, variance)) * albedo
    else:
        write_texture(position_texture, pixel_pos, result_position)
        if scene_data.tonemap == 0:
            color = tonemap_aces(color)
        elif scene_data.tonemap == 1:
            color = tonemap_reinhard(color)

    color = gamma_correct(color)
    write_texture(color_texture, pixel_pos, color)

    if not hit_world:
        write_texture(velocity_texture, pixel_pos, Vec3(1000000000.0, 1000000000.0, 0.0))
        write_texture(current_depth_texture, pixel_pos, Vec3(1000000000.0, 1000000000.0, 0.0))
    else:
        prev_pixel_pos = world_to_clip(result_position, camera_data.prev_position, camera_data.prev_rotation)
        pixel_velocity = Vec3(float(pixel_pos.x), float(pixel_pos.y), 0.0) - prev_pixel_pos
        write_texture(velocity_texture, pixel_pos, pixel_velocity)
        depth = distance_v(camera_data.position, result_position)
        write_texture(current_depth_texture, pixel_pos, Vec3(depth, depth, 0.0))
```

**Parameters:**
*   `maxSteps`: 50 (inferred from Filter 3 normalization) [S1, unofficial].
*   `worldWidth`: Scene-dependent [S1, unofficial].
*   `screenFilter`: 0-6 [S1, unofficial].
*   `tonemap`: 0 (ACES) or 1 (Reinhard) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Division by zero in seed calculation if `pixelPos.y` is 0 [S1, unofficial].
*   Transparency falls back to grayscale when used outside the same voxel volume due to alpha channel limitations [S2, unofficial].
*   Transparency is not tested in the current project [S2, unofficial].
*   Typo in source variable name `previousDeptTexture` [S1, unofficial].

## Subtopics

### Exit Face Culling in Voxel Raymarching
A rendering optimization that prevents visual artifacts by skipping the drawing of voxel exit faces, only rendering the entry face [S3, unofficial]. During ray traversal, when the ray exits a voxel, immediately skip rendering that face. Only process and render the face where the ray initially entered the voxel [S3, unofficial]. This ensures the "exit" should never ever happen if the ray travels to the next voxel [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps (`maxSteps`) per pixel. Each step involves a voxel lookup and potential intersection calculation [S1, unofficial].
*   **Memory Complexity:** Constant per pixel for registers, plus storage for textures (`colorTexture`, `velocityTexture`, `currentDepthTexture`, `positionTexture`, `previousDepthTexture`) [S1, unofficial].
*   **Performance:** Dependent on `worldWidth` and `maxSteps`. The use of screen filters adds minimal overhead compared to the ray marching itself, except for Filter 6 (Toon) which requires 4 texture samples [S1, unofficial].
*   **Strengths:** Supports complex lighting (specular, diffuse, emissive) and various visual styles via screen filters. Generates velocity and depth buffers for post-processing [S1, unofficial].
*   **Limitations:** Transparency handling is limited and untested [S2, unofficial]. Single-bounce lighting in the provided snippet may not support full path tracing [S1, unofficial].
*   **When to use:** When visual style (filters) and basic lighting are required for voxel data, and velocity/depth buffers are needed [S1, unofficial].
*   **When not to use:** When high-fidelity global illumination or tested transparency is required [S2, unofficial].

## Background
Originating from unofficial WebGPU voxel raymarching implementations [S1, unofficial], this method combines ray marching with screen-space effects. The exit face culling variant was discussed in the context of smooth terrain generation [S3, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] viktor-ferenczi/godot-voxel, https://github.com/viktor-ferenczi/godot-voxel, fetched 2026-10-24 (unofficial)
[S3] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
