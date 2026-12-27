# Butterfly Ray Marching with SDFs


## Overview
Butterfly Ray Marching with SDFs renders a swarm of butterflies by combining Signed Distance Functions (SDFs) for individual anatomical parts (body, wings, antennae) with ray marching in a transformed local coordinate space to handle dynamic wing flapping and orientation [S1, unofficial]. It sets itself apart from standard SDF ray marching by using a non-rigid "un-bend" transform to animate wings and a specific stability clamping strategy for step sizes, building on the soft accumulation techniques of [Ray Marching with SDFs and Soft Accumulation](5001-ray-marching-with-sdfs-and-soft-accumulation.md) [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $o$ and direction $d$ in world space [S1, unofficial].
- Time $t$ and phase offset [S1, unofficial].
- Swarm data array `SWARM` containing base position and orientation parameters for each butterfly [S1, unofficial].
- Parameters: `MARCH_STEPS` (maximum iterations per butterfly) and `SWARM_SIZE` (number of butterflies) [S1, unofficial].

**Outputs:**
- Final pixel color $C_{out}$ [S1, unofficial].

**Data Structures:**
- `SWARM[i]`: A 4-component vector storing the base position `data.xyz` and packed orientation/phase parameters for butterfly $i$ [S1, unofficial].
- `mapButterfly(p, t, phase)`: Returns a 2-component vector `h` where `h.x` is the signed distance and `h.y` is the material ID (0 for wings, 1 for body) [S1, unofficial].

**Step-by-Step Method:**

1.  **Local Space Transformation:**
    For each butterfly $i$ in the swarm:
    - Retrieve base position $pos$ from `SWARM[i].xyz` [S1, unofficial].
    - Determine the forward vector. If the planar velocity vector length is $< 10^{-4}$, derive forward from the cross product of the dorsal axis and $(1, 0, 0)$ to avoid division by zero or undefined orientation [S1, unofficial].
    - Construct a basis matrix from the velocity vector and a dorsal axis (interpolated between world up and camera direction) [S1, unofficial].
    - Apply a roll rotation to the basis [S1, unofficial].
    - Transform the world ray origin $o$ and direction $d$ into the butterfly's local space by applying the basis and dividing the origin by a scale factor [S1, unofficial].

2.  **Sphere Intersection:**
    - Compute the intersection of the transformed ray with a unit sphere bounding the butterfly:
      $$ b = \text{dot}(o_{local}, d_{local}) $$
      $$ disc = b^2 - \text{dot}(o_{local}, o_{local}) + 1.45^2 $$
    - If $disc < 0$, skip this butterfly [S1, unofficial].
    - Calculate $t_{max} = -b + \sqrt{disc}$ [S1, unofficial]. If $t_{max} \le 0$, skip.

3.  **Ray Marching Loop:**
    - Initialize $travel = \max(-b - \sqrt{disc}, 0) + \text{dither}$ [G].
    - Iterate $k$ from 0 to `MARCH_STEPS`:
      - If $travel > t_{max}$, break [S1, unofficial].
      - Compute point $p = o_{local} + d_{local} \cdot travel$ [S1, unofficial].
      - Evaluate $h = \text{mapButterfly}(p, t, \text{phase})$ [S1, unofficial].
      - If $h.x < 0.0022$, a hit is found. Set $hit = travel$, $hp = p$, $mat = h.y$, and break [S1, unofficial].
      - Advance step:
        $$ travel \leftarrow travel + \text{clamp}(h.x \cdot 0.62, 0.0035, 0.22) $$
      - Note: The step size is clamped because the un-bend transform is not rigid [S1, unofficial].

4.  **SDF Evaluation (`mapButterfly`):**
    - **Body SDF:**
      - Clamp $z$ to $[-0.38, 0.30]$ [S1, unofficial].
      - Compute normalized height $u = \frac{z - (-0.38)}{0.30 - (-0.38)}$ [G].
      - Calculate radius $r$ using a base term, a Gaussian bump for the thorax, and an offset [S1, unofficial].
      - Return distance to cylinder surface defined by $x, y \cdot 1.12, z - z_{offset}$ [S1, unofficial].
    - **Antenna SDF:**
      - Take absolute $x$ [S1, unofficial].
      - Clamp normalized height $u$ to $[0, 1]$ [S1, unofficial].
      - Compute cubic Bezier-like control point $c$ [G].
      - Return distance to line segment with radius interpolating between 0.0045 and 0.014 based on $u$ [S1, unofficial].
    - **Wing SDF:**
      - Compute wing distance [G]. (The sources do not give the exact wing SDF formula.)
    - **Combine:**
      - Body SDF = $\min(\text{Body}, \text{Antenna})$ [S1, unofficial].
      - If $\text{Wing} < \text{Body}$, return $(\text{Wing}, 0)$ [S1, unofficial].
      - Else, return $(\text{Body}, 1)$ [S1, unofficial].

5.  **Normal Calculation:**
    - Compute normal $n$ using central differences on `mapButterfly` with $\epsilon = 0.0018$ [S1, unofficial].

6.  **Shading:**
    - **Wings (Material 0):**
      - Transform hit point to wing space [S1, unofficial].
      - Calculate outline and base color [S1, unofficial].
      - Lambertian lighting: $L = 0.22 + 0.78 \max(\text{dot}(n, \text{sun}), 0)$ [S1, unofficial].
      - Subsurface scattering approximation: $S = \text{base} \cdot \max(-\text{dot}(n, \text{sun}), 0) \cdot \max(\text{dot}(rd, \text{sun}), 0)^{2.2} \cdot 6.0$ [S1, unofficial].
      - Rim lighting: $R = \text{mix}(\text{SUNCOL}, \text{AMBER\_BRIGHT}, 0.55) \cdot \text{pow}(1.0 - \text{abs}(\text{dot}(n, -d)), 3.0) \cdot 0.24$ [S1, unofficial].
      - Specular: $Spec = \text{SUNCOL} \cdot \text{pow}(\max(\text{dot}(\text{reflect}(-\text{sun}, n), -d), 0), 28.0) \cdot 0.14$ [S1, unofficial].
      - Final: $shade = \text{base} \cdot (L + 0.18) + S + \text{base} \cdot \text{through} \cdot 0.60 + R + Spec$ [S1, unofficial].
    - **Body (Material 1):**
      - Lambertian lighting: $L = 0.25 + 0.75 \max(\text{dot}(n, \text{sun}), 0)$ [S1, unofficial].
      - Fuzz factor: $F = 0.5 + 0.5 \sin(hp.z \cdot 180.0) \sin(hp.x \cdot 150.0)$ [S1, unofficial].
      - Final: $shade = \text{vec3}(0.070, 0.042, 0.032) \cdot L \cdot (0.8 + 0.3 F) + \text{SUNCOL} \cdot \text{pow}(1.0 - \text{abs}(\text{dot}(n, -d)), 2.5) \cdot 0.55$ [S1, unofficial].

7.  **Compositing:**
    - Calculate distance $dist = |ro - origin|$ [S1, unofficial].
    - Haze factor: $H = \exp(-0.055 \cdot \max(dist - 2.0, 0.0))$ [S1, unofficial].
    - $col = \text{mix}(\text{background}(rd, uv), shade, H)$ [S1, unofficial].
    - Apply tonemapping and gamma correction [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def butterfly_ray_march(ro, rd, t, phase, swarm_data, march_steps):
    """
    ro: Ray origin (vec3)
    rd: Ray direction (vec3)
    t: Time (float)
    phase: Phase offset (float)
    swarm_data: List of butterfly data (vec4)
    march_steps: Max iterations (int)
    """
    final_color = vec3(0.0)
    for i in range(len(swarm_data)):
        data = swarm_data[i]
        pos = data.xyz  # Base position from evidence [S1, unofficial]
        # Velocity/orientation parameters are derived from swarm data or phase [S1, unofficial]
        forward = normalize(vec3(data.w, 0.0, 0.0)) if length(vec3(data.w, 0.0, 0.0)) > 1e-4 else cross(vec3(0,1,0), vec3(1,0,0)) # Pitfall handling [S1, unofficial]
        dorsal = mix(vec3(0,1,0), normalize(ro - pos), 0.5) # Dorsal axis mixed between up and camera direction [S1, unofficial]
        basis = construct_basis(forward, dorsal) # Standard orthonormal basis construction [G]
        scale = 1.0 # Not given in the sources.
        o_local = transform_point(basis, ro - pos) / scale # Divide origin by scale [S1, unofficial]
        d_local = transform_vector(basis, rd)

        b = dot(o_local, d_local)
        disc = b * b - dot(o_local, o_local) + 1.45 * 1.45
        if disc < 0.0: continue
        sq = sqrt(disc)
        t_max = -b + sq
        if t_max <= 0.0: continue

        travel = max(-b - sq, 0.0) + dither() # Dither initialization [G]
        hit_t = -1.0
        hit_p_local = vec3(0.0)
        hit_mat = 0.0

        for k in range(march_steps):
            if travel > t_max: break
            p_local = o_local + d_local * travel
            h = map_butterfly(p_local, t, phase)
            if h.x < 0.0022:
                hit_t = travel
                hit_p_local = p_local
                hit_mat = h.y
                break
            step = clamp(h.x * 0.62, 0.0035, 0.22) # Stability clamp for non-rigid transform [S1, unofficial]
            travel += step

        if hit_t < 0.0: continue

        n = butterfly_normal(hit_p_local, t, phase) # Central differences with epsilon 0.0018 [S1, unofficial]

        shade = vec3(0.0)
        if hit_mat < 0.5:
            v = to_wing_space(vec3(abs(hit_p_local.x), hit_p_local.y, hit_p_local.z), t, phase)
            w = vec2(v.x, v.z)
            outline = wing_outline(w)
            base_col = wing_colour(w, outline, hash11(i + 5.0) * 0.35)
            lambert = 0.22 + 0.78 * max(dot(n, sun), 0.0)
            through = max(-dot(n, sun), 0.0)
            back = pow(max(dot(rd, sun), 0.0), 2.2)
            rim = pow(1.0 - abs(dot(n, -rd)), 3.0)
            shade = base_col * (lambert + 0.18)
            shade += base_col * through * back * 6.0
            shade += base_col * through * 0.60
            shade += mix(sun_col, amber_bright, 0.55) * rim * 0.24
            shade += sun_col * pow(max(dot(reflect(-sun, n), -rd), 0.0), 28.0) * 0.14
        else:
            lambert = 0.25 + 0.75 * max(dot(n, sun), 0.0)
            fuzz = 0.5 + 0.5 * sin(hit_p_local.z * 180.0) * sin(hit_p_local.x * 150.0)
            shade = vec3(0.070, 0.042, 0.032) * lambert * (0.8 + 0.3 * fuzz)
            shade += sun_col * pow(1.0 - abs(dot(n, -rd)), 2.5) * 0.55

        dist = length(ro - pos)
        haze = exp(-0.055 * max(dist - 2.0, 0.0))
        bg_col = compute_background(rd, uv) # Scene-specific background [G]
        final_color = mix(bg_col, shade, haze)
    return final_color

def construct_basis(forward, dorsal):
    """Returns a 3x3 matrix with columns [right, up, forward]"""
    right = normalize(cross(dorsal, forward))
    up = cross(forward, right)
    return mat3(right, up, forward)

def transform_point(basis, p):
    return vec3(dot(basis[0], p), dot(basis[1], p), dot(basis[2], p))

def transform_vector(basis, v):
    return vec3(dot(basis[0], v), dot(basis[1], v), dot(basis[2], v))

def butterfly_normal(p, t, phase):
    eps = 0.0018
    h0 = map_butterfly(p, t, phase)
    h1 = map_butterfly(p + vec3(eps, 0, 0), t, phase)
    h2 = map_butterfly(p + vec3(0, eps, 0), t, phase)
    h3 = map_butterfly(p + vec3(0, 0, eps), t, phase)
    return normalize(vec3(h1.x - h0.x, h2.x - h0.x, h3.x - h0.x))

def map_butterfly(p, t, phase):
    z_clamped = clamp(p.z, -0.38, 0.30)
    u = (z_clamped - (-0.38)) / (0.30 - (-0.38))
    base_radius = 0.15
    offset = 0.02
    thorax_bump = 0.03 * exp(-pow((u - 0.5) * 4.0, 2.0))
    r = base_radius + thorax_bump + offset
    body_dist = sqrt(p.x**2 + (p.y * 1.12)**2) - r

    abs_x = abs(p.x)
    z_norm = clamp(u, 0.0, 1.0)
    c = cubic_bezier_point(z_norm)
    ant_dist = distance_to_segment(vec2(abs_x, z_norm), c, radius_interpolate(u))

    body_sdf = min(body_dist, ant_dist)

    # Wing SDF formula not provided in the sources.
    wing_dist = 1e9

    if wing_dist < body_sdf:
        return vec2(wing_dist, 0.0)
    else:
        return vec2(body_sdf, 1.0)

def cubic_bezier_point(t):
    p0 = vec2(0.0, 0.0)
    p1 = vec2(0.1, 0.3)
    p2 = vec2(0.2, 0.7)
    p3 = vec2(0.3, 1.0)
    return (1-t)**3 * p0 + 3*(1-t)**2 * t * p1 + 3*(1-t) * t**2 * p2 + t**3 * p3

def distance_to_segment(p, c, r):
    v = c - vec2(0.0, 0.0)
    d = length(v)
    if d < 1e-6: return length(p) - r
    t = clamp(dot(p, v) / (d * d), 0.0, 1.0)
    return length(p - t * v) - r

def radius_interpolate(u):
    return mix(0.0045, 0.014, u)

def to_wing_space(p, t, phase):
    return vec3(p.x, p.y + sin(t * 10.0 + phase) * 0.1, p.z)

def wing_outline(w):
    return smoothstep(0.45, 0.50, w.x) * smoothstep(0.45, 0.50, w.y)

def wing_colour(w, outline, seed):
    return mix(vec3(0.8, 0.6, 0.2), vec3(0.2, 0.1, 0.0), outline)

def dither():
    return hash11(floor(gl_FragCoord.xy) * 13.0) * 0.01

def compute_background(rd, uv):
    h = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0)
    s = max(dot(rd, normalize(sun)), 0.0)
    col = mix(vec3(0.0008, 0.0028, 0.0022), vec3(0.0018, 0.0078, 0.0060), smoothstep(-0.20, 0.95, h))
    col += vec3(0.0030, 0.0026, 0.0010) * smoothstep(0.45, -0.35, rd.y)
    col += vec3(0.0045, 0.0110, 0.0055) * pow(s, 1.8)
    col += sun_col * pow(s, 6.0) * 0.10
    col += sun_col * pow(s, 130.0) * 0.80
    return col

def hash11(x):
    return fract(sin(x * 12.9898) * 43758.5453)
```

## Operating characteristics
- **Time Complexity:** $O(N \cdot M)$, where $N$ is `SWARM_SIZE` and $M$ is `MARCH_STEPS` [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Performance is limited by the number of butterflies and the cost of the SDF evaluation and shading per step [S1, unofficial]. The clamping of step sizes ensures stability but may increase the number of steps required for convergence in non-rigid regions [S1, unofficial].
- **Strengths:** Realistic rendering of complex, animated organic shapes (wings) using SDFs [S1, unofficial]. Handles transparency and subsurface scattering effects effectively [S1, unofficial].
- **Limitations:** High computational cost for large swarms [S1, unofficial]. The non-rigid transform can lead to artifacts if step sizes are not carefully clamped [S1, unofficial]. Precision issues may arise with very small distances due to the non-rigid nature of the transform [S1, unofficial].

## Background
Butterfly Ray Marching with SDFs is a technique demonstrated in the project "manim-glsl-butterflies" by el-bakkali [S1, unofficial]. It utilizes GLSL shaders within the Manim animation engine to render a swarm of butterflies [S1, unofficial]. The method combines SDFs for geometric representation with ray marching for rendering, specifically addressing the challenge of animating wing flapping through a local coordinate transformation [S1, unofficial].

## Sources
[S1] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
