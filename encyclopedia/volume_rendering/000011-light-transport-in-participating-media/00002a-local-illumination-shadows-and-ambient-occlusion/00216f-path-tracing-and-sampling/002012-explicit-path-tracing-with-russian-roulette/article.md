# Explicit Path Tracing with Russian Roulette

Also called: Implicit Path Tracing, Monte Carlo Path Tracing, Path Tracing with Russian Roulette and Material Sampling

## Overview
Explicit Path Tracing with Russian Roulette simulates light transport by tracing rays from the camera into a scene, accumulating color contributions from surface interactions until a maximum bounce count is reached or a probabilistic termination condition is met [S2, unofficial]. It builds on [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) by using material albedo to decide path survival, and differs from [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md) by focusing on surface shading with cosine-weighted hemisphere sampling for diffuse bounces [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `Scene` struct containing a `Camera`, an `SdfMap` interface, and a background color function [S2, unofficial]. Parameters include `MAX_BOUNCES = 4`, `SURFACE_DIST = 0.001`, `WIDTH = 800`, `HEIGHT = 600`, and `SAMPLE_COUNT = 100` [S2, unofficial].
*   **Output:** A `Vec3` representing the accumulated pixel color.

**Data Structures:**
*   `Scene`: `camera` (Camera), `map` (Box<dyn SdfMap> providing `ray_intersection` and `normal`), `background_color` (Fn(Vec3) -> Vec3) [S2, unofficial].
*   `Camera`: `position`, `left`, `forward`, `up` (Vec3), `focal_length`, `aspect_ratio`, `focus_dist`, `aperture` (f32) [S2, unofficial].
*   `Ray`: `origin` (Vec3), `direction` (Vec3, normalized) [S2, unofficial].
*   `Material`: Enum with variants `Lambertian { color: Vec3 }`, `Emissive { color: Vec3 }`, `Specular { color: Vec3, specularity: f32, fuzziness: f32 }` [S2, unofficial].

**Algorithm Steps:**
1.  **Camera Ray Generation:** For pixel coordinates $(i, j)$, generate jittered coordinates $x = -0.5 + (j + \text{jitter}_x) / (\text{width} - 1.0)$ and $y = 0.5 - (i + \text{jitter}_y) / (\text{height} - 1.0)$ using uniform random jitter [S2, unofficial]. Compute ray origin $o = \text{position} + 0.5 \times \text{aperture} \times (dx \times \text{left} + dy \times \text{up})$ where $(dx, dy)$ comes from uniform disk sampling [S2, unofficial]. Compute direction $d = \text{normalize}(\text{focus\_dist} \times (x / \text{focal\_length} \times \text{left} + y / (\text{focal\_length} \times \text{aspect\_ratio}) \times \text{up} + \text{forward}) - \text{offset})$ [S2, unofficial].
2.  **Initialization:** Initialize accumulation color $\text{acc} = (1.0, 1.0, 1.0)$ and bounce counter $\text{bounces} = 0$ [S2, unofficial].
3.  **Intersection Loop:** While $\text{bounces} \le \text{MAX\_BOUNCES}$:
    a. Query `scene.map.ray_intersection(origin, direction)` [S2, unofficial].
    b. If miss, multiply $\text{acc}$ by `scene.background_color(direction)` and break [S2, unofficial].
    c. If hit, retrieve `hit_info`. Compute $\text{normal} = \text{scene.map.normal(hit\_info.position)}$ [S2, unofficial].
4.  **Material Shading:**
    a. **Lambertian:** $\text{acc} \leftarrow \text{acc} \times \text{hit\_info.material.color}$ [S2, unofficial].
    b. **Emissive:** $\text{acc} \leftarrow \text{acc} \times \text{hit\_info.material.color}$ and break [S2, unofficial].
    c. **Specular:** Compute specular reflection $\text{specular} = \text{direction} - 2.0 \times \text{direction} \cdot \text{normal} \times \text{normal}$ [S2, unofficial]. If random float $< \text{specularity}$, perturb with fuzziness: $\text{direction} = \text{normalize}(\text{specular} + \text{fuzziness} \times \text{uniform\_ball}())$ [S2, unofficial]. If $\text{direction} \cdot \text{normal} < 0.0$, set $\text{acc} = (0.0, 0.0, 0.0)$ and break [S2, unofficial]. Otherwise, $\text{acc} \leftarrow \text{acc} \times \text{color}$ and sample $\text{direction} = \text{cos\_weighted\_hemisphere}(\text{normal})$ [S2, unofficial].
5.  **Russian Roulette & Offset:** Calculate $Q = \max(\text{material.color.x}, \text{material.color.y}, \text{material.color.z})$ [S1, unofficial]. If $\text{rand}() > Q$, terminate path by returning $(0.0, 0.0, 0.0)$ [S1, unofficial]. Update $\text{origin} = \text{hit\_info.position} + 2.0 \times \text{SURFACE\_DIST} \times \text{normal}$ to prevent self-intersection [S2, unofficial]. Increment $\text{bounces}$ [S2, unofficial].
6.  **Return:** Sum results over `SAMPLE_COUNT` iterations per pixel and divide by sample count [S2, unofficial]. Apply gamma encoding $\text{pixel}^{\frac{1}{2.2}}$ and clamp to $[0, 255]$ for output [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

# Constants from evidence
MAX_BOUNCES = 4
SURFACE_DIST = 0.001

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __mul__(self, other): return Vec3(self.x*other, self.y*other, self.z*other)
    def __rmul__(self, other): return self.__mul__(other)
    def __add__(self, other): return Vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self): l = self.length(); return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3(0,0,0)
    def cross(self, other): return Vec3(self.y*other.z - self.z*other.y, self.z*other.x - self.x*other.z, self.x*other.y - self.y*other.x)

class Material:
    LAMBERTIAN = 0
    EMISSIVE = 1
    SPECULAR = 2
    def __init__(self, mtype, color, specularity=0.0, fuzziness=0.0):
        self.type = mtype; self.color = color; self.specularity = specularity; self.fuzziness = fuzziness

class HitInfo:
    def __init__(self, position, material): self.position = position; self.material = material

class SdfMap:
    def ray_intersection(self, origin, direction): pass # Scene-dependent geometry query
    def normal(self, position): pass # Scene-dependent gradient approximation

class Camera:
    def __init__(self, position, look_at, up, angle_of_view, aspect_ratio, aperture):
        self.position = position
        self.forward = (look_at - position).normalize()
        self.left = self.forward.cross(up).normalize()
        self.up = self.left.cross(self.forward)
        self.focal_length = 0.5 / math.tan(0.5 * angle_of_view)
        self.aspect_ratio = aspect_ratio
        self.focus_dist = (look_at - position).length()
        self.aperture = aperture

    def get_ray(self, x, y):
        dx, dy = uniform_disk()
        offset = Vec3(0.5 * self.aperture * (dx * self.left.x + dy * self.up.x),
                      0.5 * self.aperture * (dx * self.left.y + dy * self.up.y),
                      0.5 * self.aperture * (dx * self.left.z + dy * self.up.z))
        origin = self.position + offset
        direction = (Vec3(self.focus_dist * (x / self.focal_length * self.left.x + y / (self.focal_length * self.aspect_ratio) * self.up.x + self.forward.x) - offset.x,
                          self.focus_dist * (x / self.focal_length * self.left.y + y / (self.focal_length * self.aspect_ratio) * self.up.y + self.forward.y) - offset.y,
                          self.focus_dist * (x / self.focal_length * self.left.z + y / (self.focal_length * self.aspect_ratio) * self.up.z + self.forward.z) - offset.z)).normalize()
        return origin, direction

def uniform_disk():
    while True:
        x = 2.0 * random.random() - 1.0
        y = 2.0 * random.random() - 1.0
        if x*x + y*y <= 1.0: return x, y

def uniform_ball():
    while True:
        x = 2.0 * random.random() - 1.0
        y = 2.0 * random.random() - 1.0
        z = 2.0 * random.random() - 1.0
        if x*x + y*y + z*z <= 1.0: return Vec3(x, y, z).normalize()

def cos_weighted_hemisphere(normal):
    # Standard cosine-weighted hemisphere sampling [G]
    u = 2.0 * math.pi * random.random()
    v = random.random()
    x = math.cos(u) * math.sqrt(v)
    y = math.sin(u) * math.sqrt(v)
    z = math.sqrt(max(0.0, 1.0 - v))
    if abs(normal.x) < 0.999:
        tangent = Vec3(1, 0, 0).cross(normal).normalize()
    else:
        tangent = Vec3(0, 1, 0).cross(normal).normalize()
    bitangent = normal.cross(tangent)
    return (tangent * x + bitangent * y + normal * z).normalize()

def cast_ray(scene, origin, direction):
    acc = Vec3(1.0, 1.0, 1.0)
    bounces = 0
    while bounces <= MAX_BOUNCES:
        hit_info = scene.map.ray_intersection(origin, direction)
        if hit_info is None:
            return acc * scene.background_color(direction)
        
        material = hit_info.material
        position = hit_info.position
        normal = scene.map.normal(position)
        
        if material.type == Material.EMISSIVE:
            return acc * material.color
            
        if material.type == Material.LAMBERTIAN:
            acc = acc * material.color
            Q = max(material.color.x, material.color.y, material.color.z)
            if random.random() > Q:
                return Vec3(0.0, 0.0, 0.0)
            origin = position + Vec3(2.0 * SURFACE_DIST * normal.x, 2.0 * SURFACE_DIST * normal.y, 2.0 * SURFACE_DIST * normal.z)
            direction = cos_weighted_hemisphere(normal)
            
        elif material.type == Material.SPECULAR:
            origin = position + Vec3(2.0 * SURFACE_DIST * normal.x, 2.0 * SURFACE_DIST * normal.y, 2.0 * SURFACE_DIST * normal.z)
            if random.random() < material.specularity:
                specular = direction - 2.0 * direction.dot(normal) * normal
                direction = (specular + material.fuzziness * uniform_ball()).normalize()
                if direction.dot(normal) < 0.0:
                    return Vec3(0.0, 0.0, 0.0)
            else:
                acc = acc * material.color
                Q = max(material.color.x, material.color.y, material.color.z)
                if random.random() > Q:
                    return Vec3(0.0, 0.0, 0.0)
                direction = cos_weighted_hemisphere(normal)
                
        bounces += 1
    return Vec3(0.0, 0.0, 0.0)
```

**Parameters:**
*   `MAX_BOUNCES`: Integer, typically 4 [S2, unofficial].
*   `SURFACE_DIST`: Float, typically 0.001, used as an epsilon to offset the ray origin along the normal to prevent self-intersection (shadow acne) [S2, unofficial].
*   `Q`: The maximum component of the surface color, used as the survival probability in Russian Roulette [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Light Source Double Counting:** Light sources are often represented as the last object in the scene vector (index `objects.size() - 1`). The loop for sampling indirect bounces must skip hits on the light source to prevent double counting its emission [S1, unofficial].
*   **Self-Intersection:** Failing to offset the new ray origin by `2.0 * SURFACE_DIST` along the normal can cause the ray to immediately re-intersect the same surface, leading to incorrect shading or infinite loops [S2, unofficial].
*   **Precision:** Using `clamp` for the cosine term prevents negative values due to floating-point errors [S1, unofficial].

## Subtopics

### [Path Tracing with Discrete Event Sampling](5168-path-tracing-with-discrete-event-sampling.md)
Path Tracing with Discrete Event Sampling is a path tracing algorithm for participating media that replaces continuous Russian Roulette termination with a discrete probabilistic decision between absorption, scattering, and null events at each sampled point. Unlike Explicit Path Tracing with Russian Roulette, which uses continuous probability based on albedo/extinction ratios, this method explicitly handles null events (transmittance without interaction) to improve efficiency in sparse media by skipping non-interacting steps. It supports temperature-dependent emission and Henyey-Greenstein phase function scattering.

### [Recursive Trace Function](9277-recursive-trace-function.md)
The Recursive Trace Function is the core recursive routine used in backward path tracing with Directed Distance Fields (DDF) to compute light transport for subsequent bounces. It handles intersection, shading, and recursion logic for a single light path segment.

### Russian Roulette for Scattering Albedo
A variance reduction technique using the scattering albedo to decide whether to continue tracing a scattered ray or terminate it [S3, unofficial]. The scattering albedo is defined as $\alpha = \sigma_s / \sigma_t$ [S3, unofficial]. The Monte Carlo estimator for the diffusion term uses Russian Roulette: if a random number $\xi < \alpha$, the contribution is calculated as $L_{diffusion,N} = \frac{1}{N} \sum_{j=1}^N J(s_j')$; otherwise, the contribution is 0 [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering and Scattering Theory, https://www.scribd.com/document/912805133/02941-Slides-07-Volumes, fetched 2026-10-29 (unofficial)
