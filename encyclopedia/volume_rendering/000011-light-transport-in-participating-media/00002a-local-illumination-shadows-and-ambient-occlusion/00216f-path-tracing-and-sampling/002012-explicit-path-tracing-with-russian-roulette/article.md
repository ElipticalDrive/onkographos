# Explicit Path Tracing with Russian Roulette

Also called: Implicit Path Tracing, Monte Carlo Path Tracing, Path Tracing with Russian Roulette and Material Sampling

## Overview
Explicit Path Tracing with Russian Roulette is a forward path tracing algorithm that simulates light transport by recursively tracing rays from the camera, accumulating color contributions from surface interactions until a maximum bounce count is reached or a probabilistic termination condition is met [S2, unofficial]. It distinguishes itself from sibling methods like [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md) by explicitly managing recursion depth and using Russian Roulette based on surface albedo to terminate paths, rather than relying solely on fixed depth limits or implicit termination strategies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `Scene` struct containing a `Camera`, an `SdfMap` (Signed Distance Field map) implementing intersection and shading, and a `background_color` function [S2, unofficial]. The scene includes an object vector where the last object represents the light source [S1, unofficial].
*   **Output:** A pixel color value (`Vec3`) representing the accumulated radiance [S2, unofficial].

**Data Structures:**
*   `Scene`:
    *   `camera`: `Camera` struct [S2, unofficial].
    *   `map`: `Box<dyn SdfMap>` interface for ray intersection and normal retrieval [S2, unofficial].
    *   `background_color`: `Box<dyn Fn(Vec3) -> Vec3 + Sync>` function to evaluate background color given a direction [S2, unofficial].
    *   `objects`: Vector of scene objects [S1, unofficial].
*   `Camera`:
    *   `position`: `Vec3` camera origin [S2, unofficial].
    *   `left`, `forward`, `up`: `Vec3` basis vectors [S2, unofficial].
    *   `focal_length`: `f32` derived from angle of view [S2, unofficial].
    *   `aspect_ratio`: `f32` width/height ratio [S2, unofficial].
    *   `focus_dist`: `f32` distance to look-at point [S2, unofficial].
    *   `aperture`: `f32` for depth of field [S2, unofficial].
*   `Ray`:
    *   `origin`: `Vec3` [S2, unofficial].
    *   `direction`: `Vec3` (normalized) [S2, unofficial].
*   `HitInfo` (returned by `ray_intersection`):
    *   `position`: `Vec3` [S2, unofficial].
    *   `material`: Enum `Material` (Lambertian, Emissive, Specular) [S2, unofficial].
    *   `object_index`: `usize` used to identify light sources [S1, unofficial].

**Parameters:**
*   `MAX_BOUNCES`: `i32 = 4`. Maximum recursion depth [S2, unofficial].
*   `SURFACE_DIST`: `f32 = 0.001`. Epsilon to prevent self-intersection [S2, unofficial].
*   `WIDTH`: `i32 = 800`. Render width [S2, unofficial].
*   `HEIGHT`: `i32 = 600`. Render height [S2, unofficial].
*   `SAMPLE_COUNT`: `i32 = 100`. Samples per pixel [S2, unofficial].

**Algorithm Steps:**
1.  **Camera Ray Generation:** For each pixel $(i, j)$, generate jittered coordinates:
    $$ x = -0.5 + \frac{j + \text{jitter}_x}{\text{width} - 1.0} $$
    $$ y = 0.5 - \frac{i + \text{jitter}_y}{\text{height} - 1.0} $$
    where $\text{jitter}_x, \text{jitter}_y \in [-0.5, 0.5]$ are uniform random numbers [S2, unofficial].
    Compute the ray origin and direction using the camera's `get_ray` method, which accounts for depth of field if `aperture > 0` [S2, unofficial].
2.  **Path Tracing Loop (`cast_ray`):**
    Initialize `acc = Vec3::ONE` (throughput) and `bounces = 0` [S2, unofficial].
    Enter a loop:
    a.  **Termination Check:** If `bounces > MAX_BOUNCES`, set `acc = Vec3::ZERO` and break [S2, unofficial].
    b.  **Ray Intersection:** Call `scene.map.ray_intersection(origin, direction)` [S2, unofficial].
    c.  **Miss Handling:** If no hit (`None`), multiply `acc` by `scene.background_color(direction)` and break [S2, unofficial].
    d.  **Hit Handling:** Retrieve `hit_info`.
        i.  **Emissive Material:** If `Material::Emissive { color }`, multiply `acc` by `color` and break (path terminates at light) [S2, unofficial].
        ii. **Light Source Check:** If `hit_info.object_index == objects.size() - 1`, add the light's radiance to the contribution and break [S1, unofficial]. *Pitfall:* The loop must skip indirect sampling for the light source to prevent double counting [S1, unofficial].
        iii. **Lambertian Material:** If `Material::Lambertian { color }`:
            *   Multiply `acc` by `color`.
            *   Compute normal: `normal = scene.map.normal(hit_info.position)` [S2, unofficial].
            *   Offset origin: `origin = hit_info.position + 2.0 * SURFACE_DIST * normal` [S2, unofficial].
            *   Sample direction: `direction = sampling::cos_weighted_hemisphere(normal)` [S2, unofficial].
        iv. **Specular Material:** If `Material::Specular { color, specularity, fuzziness }`:
            *   Compute normal.
            *   Offset origin: `origin = hit_info.position + 2.0 * SURFACE_DIST * normal` [S2, unofficial].
            *   Generate random float `rand`.
            *   If `rand < specularity`:
                *   Compute specular reflection: `specular_dir = direction - 2.0 * direction.dot(normal) * normal` [S2, unofficial].
                *   Perturb: `direction = (specular_dir + fuzziness * sampling::uniform_ball()).normalize()`.
                *   If `direction.dot(normal) < 0.0`, set `acc = Vec3::ZERO` and break [S2, unofficial].
            *   Else (diffuse component):
                *   Multiply `acc` by `color`.
                *   `direction = sampling::cos_weighted_hemisphere(normal)` [S2, unofficial].
    e.  **Russian Roulette / Continuation:**
        *   Calculate `Q = max(acc.x, acc.y, acc.z)` [S1, unofficial].
        *   *Note:* Source [S2, unofficial] relies on `MAX_BOUNCES` for termination, while Source [S1, unofficial] explicitly defines the method using Russian Roulette based on albedo [S1, S2, unofficial].
        *   Generate a random number $\xi \in [0, 1)$. If $\xi < Q$, update `acc = acc / Q` and continue; otherwise, terminate the path by setting `acc = Vec3::ZERO` and breaking [S1, unofficial].
    f.  **Increment Bounces:** `bounces += 1` [S2, unofficial].
3.  **Direct Lighting (Optional/Integrated):**
    Some implementations calculate direct lighting separately using `getPixelColorWithSphereLightDBG` with $N=1$ sample before the indirect loop [S1, unofficial]. If integrated, the total color is $L = L_{direct} + L_{indirect}$ [S1, unofficial].
4.  **Accumulation:**
    Sum the results of `SAMPLE_COUNT` rays per pixel and divide by `SAMPLE_COUNT` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
from typing import Tuple, List, Callable, Optional

class Vec3:
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z
    def add(self, o) -> 'Vec3': return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def sub(self, o) -> 'Vec3': return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def mul(self, s) -> 'Vec3': return Vec3(self.x*s, self.y*s, self.z*s)
    def dot(self, o) -> float: return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o) -> 'Vec3': return Vec3(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def length(self) -> float: return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self) -> 'Vec3':
        l = self.length()
        return Vec3(self.x/l, self.y/l, self.z/l) if l > 1e-8 else Vec3(0,0,0)
    def clamp(self, mn: 'Vec3', mx: 'Vec3') -> 'Vec3':
        return Vec3(max(mn.x, min(self.x, mx.x)), max(mn.y, min(self.y, mx.y)), max(mn.z, min(self.z, mx.z)))
    def max_component(self) -> float: return max(self.x, self.y, self.z)

class Material: pass
class Lambertian(Material):
    def __init__(self, color: Vec3): self.color = color
class Emissive(Material):
    def __init__(self, color: Vec3): self.color = color
class Specular(Material):
    def __init__(self, color: Vec3, specularity: float, fuzziness: float):
        self.color, self.specularity, self.fuzziness = color, specularity, fuzziness

class HitInfo:
    def __init__(self, position: Vec3, material: Material, object_index: int):
        self.position, self.material, self.object_index = position, material, object_index

class SdfMap:
    def ray_intersection(self, origin: Vec3, direction: Vec3) -> Optional[HitInfo]: raise NotImplementedError
    def normal(self, position: Vec3) -> Vec3: raise NotImplementedError

class Scene:
    def __init__(self, camera, map: SdfMap, background_color: Callable[[Vec3], Vec3], objects: list):
        self.camera, self.map, self.background_color, self.objects = camera, map, background_color, objects

class Camera:
    def __init__(self, position: Vec3, look_at: Vec3, up: Vec3, angle_of_view: float, aspect_ratio: float, aperture: float):
        self.position = position
        self.focal_length = 0.5 / math.tan(0.5 * angle_of_view)
        self.forward = (look_at - position).normalize()
        self.left = self.forward.cross(up).normalize()
        self.up = self.left.cross(self.forward)
        self.focus_dist = (look_at - position).length()
        self.aspect_ratio = aspect_ratio
        self.aperture = aperture

    def get_ray(self, x: float, y: float) -> Tuple[Vec3, Vec3]:
        dx, dy = uniform_disk()
        offset = Vec3(0.5 * self.aperture * (dx * self.left.x + dy * self.up.x),
                      0.5 * self.aperture * (dx * self.left.y + dy * self.up.y),
                      0.5 * self.aperture * (dx * self.left.z + dy * self.up.z))
        origin = self.position.add(offset)
        dir_vec = Vec3(self.focus_dist * (x / self.focal_length * self.left.x + y / (self.focal_length * self.aspect_ratio) * self.up.x + self.forward.x) - offset.x,
                       self.focus_dist * (x / self.focal_length * self.left.y + y / (self.focal_length * self.aspect_ratio) * self.up.y + self.forward.y) - offset.y,
                       self.focus_dist * (x / self.focal_length * self.left.z + y / (self.focal_length * self.aspect_ratio) * self.up.z + self.forward.z) - offset.z)
        return origin, dir_vec.normalize()

def uniform_disk() -> Tuple[float, float]:
    while True:
        x, y = 2.0 * random.random() - 1.0, 2.0 * random.random() - 1.0
        if x*x + y*y <= 1.0: return x, y

def uniform_ball() -> Vec3:
    while True:
        x, y, z = 2.0 * random.random() - 1.0, 2.0 * random.random() - 1.0, 2.0 * random.random() - 1.0
        if x*x + y*y + z*z <= 1.0: return Vec3(x, y, z).normalize()

def cos_weighted_hemisphere(normal: Vec3) -> Vec3:
    u1, u2 = random.random(), random.random()
    r = math.sqrt(u1)
    theta = 2.0 * math.pi * u2
    x = r * math.cos(theta)
    y = r * math.sin(theta)
    z = math.sqrt(max(0.0, 1.0 - u1))
    if abs(normal.x) > 0.999:
        tangent = Vec3(0, 1, 0)
    else:
        tangent = Vec3(1, 0, 0).sub(normal.mul(normal.dot(Vec3(1,0,0)))).normalize()
    bitangent = normal.cross(tangent)
    return tangent.mul(x).add(bitangent.mul(y)).add(normal.mul(z))

def cast_ray(scene: Scene, origin: Vec3, direction: Vec3, max_bounces: int = 4, surface_dist: float = 0.001) -> Vec3:
    acc = Vec3(1.0, 1.0, 1.0)
    bounces = 0
    while True:
        if bounces > max_bounces:
            acc = Vec3(0.0, 0.0, 0.0)
            break
        hit_info = scene.map.ray_intersection(origin, direction)
        if hit_info is None:
            acc = acc.mul(scene.background_color(direction))
            break
        mat = hit_info.material
        pos = hit_info.position
        normal = scene.map.normal(pos)
        if isinstance(mat, Emissive):
            acc = acc.mul(mat.color)
            break
        if hit_info.object_index == len(scene.objects) - 1:
            acc = acc.mul(mat.color)
            break
        if isinstance(mat, Lambertian):
            acc = acc.mul(mat.color)
            Q = acc.max_component()
            if Q < 1e-4:
                acc = Vec3(0.0, 0.0, 0.0)
                break
            if random.random() < Q:
                acc = acc.mul(Vec3(1.0/Q, 1.0/Q, 1.0/Q))
            else:
                acc = Vec3(0.0, 0.0, 0.0)
                break
            origin = pos.add(normal.mul(2.0 * surface_dist))
            direction = cos_weighted_hemisphere(normal)
        elif isinstance(mat, Specular):
            origin = pos.add(normal.mul(2.0 * surface_dist))
            rand_val = random.random()
            if rand_val < mat.specularity:
                spec_dir = direction.sub(normal.mul(2.0 * direction.dot(normal)))
                direction = spec_dir.add(uniform_ball().mul(mat.fuzziness)).normalize()
                if direction.dot(normal) < 0.0:
                    acc = Vec3(0.0, 0.0, 0.0)
                    break
            else:
                acc = acc.mul(mat.color)
                direction = cos_weighted_hemisphere(normal)
            Q = acc.max_component()
            if Q < 1e-4:
                acc = Vec3(0.0, 0.0, 0.0)
                break
            if random.random() < Q:
                acc = acc.mul(Vec3(1.0/Q, 1.0/Q, 1.0/Q))
            else:
                acc = Vec3(0.0, 0.0, 0.0)
                break
        bounces += 1
    return acc

def render(scene: Scene, width: int = 800, height: int = 600, sample_count: int = 100) -> List[List[Vec3]]:
    pixels = [[Vec3(0,0,0) for _ in range(width)] for _ in range(height)]
    for i in range(height):
        for j in range(width):
            color_sum = Vec3(0,0,0)
            for _ in range(sample_count):
                jitter_x = random.random() - 0.5
                jitter_y = random.random() - 0.5
                x = -0.5 + (j + jitter_x) / (width - 1.0)
                y = 0.5 - (i + jitter_y) / (height - 1.0)
                ray = scene.camera.get_ray(x, y)
                color_sum = color_sum.add(cast_ray(scene, ray.origin, ray.direction))
            pixels[i][j] = color_sum.mul(1.0 / sample_count)
    return pixels
```

## Subtopics

### [Path Tracing with Discrete Event Sampling](5168-path-tracing-with-discrete-event-sampling.md)
Path Tracing with Discrete Event Sampling replaces continuous Russian Roulette termination with a discrete probabilistic decision between absorption, scattering, and null events at each sampled point. Unlike Explicit Path Tracing with Russian Roulette, which uses continuous probability based on albedo/extinction ratios, this method explicitly handles null events (transmittance without interaction) to improve efficiency in sparse media by skipping non-interacting steps. It supports temperature-dependent emission and Henyey-Greenstein phase function scattering.

### [Recursive Trace Function](9277-recursive-trace-function.md)
The Recursive Trace Function is the core recursive routine used in backward path tracing with Directed Distance Fields (DDF) to compute light transport for subsequent bounces. It handles intersection, shading, and recursion logic for a single light path segment.

### Russian Roulette for Scattering Albedo
A variance reduction technique using the scattering albedo to decide whether to continue tracing a scattered ray or terminate it [S3, unofficial]. The scattering albedo is defined as $\alpha = \sigma_s / \sigma_t$ [S3, unofficial]. The Monte Carlo estimator for the diffusion term uses Russian Roulette: if a random number $\xi < \alpha$, the contribution is calculated as $L_{diffusion,N} = \frac{1}{N} \sum J(s_j')$; otherwise, the contribution is 0 [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Depends heavily on scene complexity and material properties [S2, unofficial].
*   **Strengths:** Unbiased, handles complex lighting and shadows naturally, simple to implement for surface materials [S2, unofficial].
*   **Limitations:** High variance in noisy scenes, requires many samples for convergence, inefficient for participating media without specific volume interaction extensions [S2, unofficial].
*   **When to use:** General surface rendering, architectural visualization, when unbiased results are required [S2, unofficial].
*   **When not to use:** Real-time applications, highly participating media without optimization, when deterministic results are needed [S2, unofficial].

## Background
Originating from the foundational work on Monte Carlo rendering, Explicit Path Tracing with Russian Roulette is a standard technique in offline rendering [S1, S2, unofficial]. The specific implementation details cited here are derived from unofficial educational repositories [S1, S2, unofficial] and lecture slides on volume rendering [S3, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering and Scattering Theory, https://www.scribd.com/document/912805133/02941-Slides-07-Volumes, fetched 2026-10-29 (unofficial)
