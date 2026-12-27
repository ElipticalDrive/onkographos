# SDF Cloud Rendering


## Overview
SDF Cloud Rendering is a technique for rendering volumetric clouds using Signed Distance Fields (SDFs) via ray marching in a fragment shader, utilizing warped sphere primitives and smooth unions to create complex shapes [S1, unofficial].

## How it works
The method renders clouds by marching a ray through a procedural SDF scene defined by warped spheres [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: Fragment coordinates (`gl_FragCoord`), screen resolution (`screenSize`), and a random seed (`seed`) [S1, unofficial].
*   **Outputs**: A final color value with alpha 1.0 [S1, unofficial].

### Data Structures
No external data structures are used [S1, unofficial]. All geometry is defined procedurally within the shader [S1, unofficial].

### Parameters
*   `MAX_MARCHING_STEPS`: Integer constant, value `100` [S1, unofficial].
*   `MIN_DIST`: Float constant, value `0.0` [S1, unofficial].
*   `MAX_DIST`: Float constant, value `100.0` [S1, unofficial].
*   `EPSILON`: Float constant, value `0.0001` [S1, unofficial].
*   `STEP_SCALE`: Float constant, value `0.67` [S1, unofficial].
*   `EXPOSURE`: Float constant, value `1.0` [S1, unofficial].
*   `WHITE`: Float constant, value `200.0` [S1, unofficial].
*   `LIGHT`: Constant vector, value `vec3(-10.0, 10.0, 3.0)` [S1, unofficial].
*   `fieldOfView`: Fixed at `45.0` degrees [S1, unofficial].

### Formulas
**Smooth Union**: Blends two SDFs $d_1$ and $d_2$ with factor $k$:
$$ h = \text{clamp}\left(0.5 + 0.5 \frac{d_2 - d_1}{k}, 0.0, 1.0\right) $$
$$ \text{result} = \text{mix}(d_2, d_1, h) - k \cdot h \cdot (1.0 - h) $$

**Hable Tone Mapping**: Maps linear color $x$ to $[0,1]$:
$$ \text{result} = \frac{x(Ax + CB) + DE}{x(Ax + B) + DF} - \frac{E}{F} $$
Where $A=0.15, B=0.50, C=0.10, D=0.20, E=0.02, F=0.30$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from source
MAX_MARCHING_STEPS = 100
MIN_DIST = 0.0
MAX_DIST = 100.0
EPSILON = 0.0001
WHITE = 200.0
LIGHT_POS = [-10.0, 10.0, 3.0]
STEP_SCALE = 0.67
EXPOSURE = 1.0

# Standard vector operations
def vec3(x, y, z):
    return [x, y, z]

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    return [v[0]/l, v[1]/l, v[2]/l]

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def mix(a, b, t):
    return a + t * (b - a)

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def max_val(a, b):
    return a if a > b else b

def jitter(mix_amount, offset, seed):
    """Generates a fractal noise-like value using sine waves."""
    amount = 0.0
    scale = 1.0
    offset += seed
    for _ in range(3):
        amount += math.sin((offset * 1234.0 + mix_amount) * scale) / scale
        scale *= 2.0
    amount *= 0.09
    return amount

def warp(v, scale, seed):
    """Warps a 3D vector using jitter functions on each axis."""
    jx = jitter(v[0], 0.0, seed)
    jy = jitter(v[1], 0.2, seed)
    jz = jitter(v[2], 0.5, seed)
    return [v[0] + scale * jx, v[1] + scale * jy, v[2] + scale * jz]

def smooth_union(d1, d2, k):
    """Smoothly blends two distance values."""
    h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return mix(d2, d1, h) - k * h * (1.0 - h)

def sphere_sdf(sample_point, origin, radius):
    """Returns the signed distance from sample_point to the sphere."""
    return length([sample_point[i] - origin[i] for i in range(3)]) - radius

def scene_sdf(sample_point, seed):
    """Constructs the cloud scene using warped spheres."""
    warped = warp(sample_point, 1.5, seed)
    
    d1 = sphere_sdf(warped, [0.5, 0.0, 0.0], 1.0)
    d2 = sphere_sdf(warped, [-0.5, -0.4, 0.2], 0.5)
    
    smoothed = smooth_union(d1, d2, 0.4)
    
    d3 = sphere_sdf(warped, [-0.8, 0.55, 0.2], 0.3)
    
    return min(smoothed, d3)

def ray_direction(field_of_view, size, frag_coord):
    """Calculates the ray direction for a given fragment."""
    xy = [frag_coord[i] - size[i] / 2.0 for i in range(2)]
    z = size[1] / math.tan(math.radians(field_of_view) / 2.0)
    return normalize([xy[0], xy[1], -z])

def ray_march_distance(eye, marching_direction, start, end, seed):
    """Marches the ray to find the intersection with the SDF."""
    depth = start
    for _ in range(MAX_MARCHING_STEPS):
        pos = [eye[i] + depth * marching_direction[i] for i in range(3)]
        dist = scene_sdf(pos, seed)
        if dist < EPSILON:
            return depth
        # Fix: prevent backward marching when inside the SDF, which causes oscillation/inf
        depth += max_val(dist, 0.0) * STEP_SCALE
        if depth >= end:
            return end
    return end

def calculate_shadow(origin, dir, seed):
    """Calculates shadowing by marching along the light direction."""
    k = 2.0
    t = 100.0 * EPSILON
    res = 1.0
    for _ in range(MAX_MARCHING_STEPS):
        pos = [origin[i] + t * dir[i] for i in range(3)]
        h = scene_sdf(pos, seed)
        if h < EPSILON:
            return 0.0
        # Fix: prevent backward marching
        t += max_val(h, 0.0) * STEP_SCALE
        res = min(res, k * h / t)
    return res

def tone_map(x):
    """Applies Hable's tone mapping curve."""
    A = 0.15
    B = 0.50
    C = 0.10
    D = 0.20
    E = 0.02
    F = 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - (E / F)

def tone_map_vec(v):
    """Applies tone mapping to each component of a vector."""
    return [tone_map(v[0]), tone_map(v[1]), tone_map(v[2])]

def render(frag_coord, screen_size, seed):
    """Main render function for a single pixel."""
    dir = ray_direction(45.0, screen_size, frag_coord)
    eye = [0.0, 0.0, 8.0]
    
    dist = ray_march_distance(eye, dir, MIN_DIST, MAX_DIST, seed)
    
    if dist > MAX_DIST - EPSILON:
        # Render sky gradient
        d = dot(dir, normalize([0.0, -1.0, 0.0]))
        d *= 6.0
        d = d / 2.0 + 0.5
        d = clamp(d, 0.0, 1.0)
        sky_color = mix([4.0, 40.0, 100.0], [20.0, 100.0, 100.0], d)
        return sky_color
    
    # Calculate intersection point
    intersection = [eye[i] + dist * dir[i] for i in range(3)]
    
    # Lighting
    to_light = normalize([LIGHT_POS[i] - intersection[i] for i in range(3)])
    shadow_val = calculate_shadow(intersection, to_light, seed)
    
    dark_color = [5.0, 8.0, 20.0]
    light_color = [100.0, 100.0, 100.0]
    color = mix(dark_color, light_color, shadow_val)
    
    return color

def main(frag_coord, screen_size, seed):
    """Entry point for the fragment shader."""
    color = render(frag_coord, screen_size, seed)
    
    # Tone mapping and scaling
    w_scale = 1.0 / tone_map(EXPOSURE * WHITE)
    final_color = tone_map_vec([EXPOSURE * c for c in color])
    w_scaled_color = [final_color[i] * w_scale for i in range(3)]
    
    return [w_scaled_color[0], w_scaled_color[1], w_scaled_color[2], 1.0]
```

### Edge Cases and Pitfalls
The source implementation uses `precision mediump float`, which may lead to jittering artifacts or incorrect intersections in high-resolution renders [S1, unofficial]. Using higher precision is recommended for production [G]. The `STEP_SCALE` constant of `0.67` scales the distance step to prevent overshooting the surface [S1, unofficial].

## Operating characteristics
Time complexity is $O(N \cdot M)$, where $N$ is the number of pixels and $M$ is `MAX_MARCHING_STEPS` [G]. Memory complexity is $O(1)$ as no textures or voxel grids are stored [G]. The source uses a fixed `MAX_MARCHING_STEPS` of 100 [S1, unofficial]. Not given in the sources: measured performance, scaling behavior, or specific hardware limitations.

## Background
SDF Cloud Rendering was created by Dave Pagurek as a small experiment for Graphics Interface 2019 [S1, unofficial].

## Sources
[S1] davepagurek/sdf-clouds, https://github.com/davepagurek/sdf-clouds, fetched 2026-10-27 (unofficial)
