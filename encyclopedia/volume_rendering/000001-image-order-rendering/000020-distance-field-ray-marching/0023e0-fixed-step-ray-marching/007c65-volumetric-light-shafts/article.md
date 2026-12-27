# Volumetric Light Shafts
Also called: Godrays

## Overview
A single-pass raymarching integration technique for rendering volumetric light shafts (godrays) at full resolution with temporal accumulation [S1, unofficial]. It differs from standard fog rendering by storing compressed RGB godray color and a depth proxy (nearest depth) in the alpha channel, enabling efficient compositing and temporal stability [S1, unofficial].

## How it works
**Inputs:**
- Ray direction `rd` (normalized) [S1, unofficial].
- Sun direction `SUN_DIR` (normalized) [S1, unofficial].
- `t_end` (ray length to far plane or intersection) [S1, unofficial].
- `base` (fog base density from `fog_density_godray()`) [S1, unofficial].
- `phase_blended(mu)` function evaluating the phase function [S1, unofficial].
- `prev_steps` (previous frame's step count for temporal accumulation consistency) [S1, unofficial].
- `k` (`FOG_HEIGHT_FALLOFF` parameter) [S1, unofficial].
- Step control parameters: `GODRAY_STEPS_PER_METER`, `GODRAY_MIN_STEPS`, `GODRAY_STEPS_FAST`, `GODRAY_STEP_Q` [S1, unofficial].

**Outputs:**
- `vec3<f32>`: Accumulated godray color [S1, unofficial].
- Depth proxy (nearest depth) stored in the alpha channel [S1, unofficial].

**Data Structures:**
- No complex data structures; uses scalar variables and registers for integration state [S1, unofficial].

**Parameters:**
- `GODRAY_STEPS_PER_METER`: Density of steps per meter for the raymarch [S1, unofficial].
- `GODRAY_MIN_STEPS`: Minimum number of steps for the raymarch [S1, unofficial].
- `GODRAY_STEPS_FAST`: Maximum number of steps for the raymarch [S1, unofficial].
- `GODRAY_STEP_Q`: Quantization step size for step count to reduce shimmer [S1, unofficial].
- `FOG_HEIGHT_FALLOFF`: The $k$ parameter in the height fog model density($y$) $\sim \exp(-k \cdot y)$ [S1, unofficial].

**Formulas:**
1.  **Step Count Calculation:**
    $$ s_{raw} = \lceil t_{end} \cdot \text{GODRAY\_STEPS\_PER\_METER} \rceil $$
    $$ s_{clamped} = \text{clamp}(s_{raw}, \text{GODRAY\_MIN\_STEPS}, \text{GODRAY\_STEPS\_FAST}) $$
    $$ s_{quantized} = \left\lceil \frac{s_{clamped} + (\text{GODRAY\_STEP\_Q} - 1)}{\text{GODRAY\_STEP\_Q}} \right\rceil \cdot \text{GODRAY\_STEP\_Q} $$
    $$ \text{steps} = \min(s_{quantized}, \text{GODRAY\_STEPS\_FAST}) $$
    [S1, unofficial]

2.  **Exponential Approximation ($e^{-x}$ for $x \ge 0$):**
    $$ x = \max(x_{in}, 0.0) $$
    $$ x_2 = x^2 $$
    $$ \exp(-x) \approx \frac{1.0}{1.0 + x + 0.48 x_2} $$
    [S1, unofficial]

3.  **Power Approximations:**
    -   $x^{0.75}$:
        $$ y = \text{clamp}(x, 0.0, 1.0) $$
        $$ \text{result} = \text{mix}(y, \sqrt{y}, 0.5) $$
    -   $x^{0.55}$:
        $$ y = \text{clamp}(x, 0.0, 1.0) $$
        $$ s = \sqrt{y} $$
        $$ \text{result} = \text{mix}(s, y, 0.20) $$
    [S1, unofficial]

**Algorithm Steps:**

1.  **Validation:** If `base <= 0.0` or `t_end <= 0.0`, return `vec3<f32>(0.0)` immediately to avoid invalid integration [S1, unofficial].
2.  **Precompute Constants:**
    -   `mu = dot(rd, SUN_DIR)`
    -   `phase = phase_blended(mu)`
    -   `view_gate = 0.10 + 0.90 * smoothstep(0.0, 0.20, mu)` [S1, unofficial]
    -   Calculate `steps` using the formula above, using `prev_steps` as a base or initial estimate if available [S1, unofficial].
    -   `dt = t_end / float(steps)`
    -   `a_ts = 1.0 - exp_fast(dt * 3.0)` (Transmittance absorption factor) [S1, unofficial]
    -   `a_shaft = 1.0 - exp_fast(dt * 5.0)` (Shaft absorption factor) [S1, unofficial]
    -   `ts = 1.0` (Current transmittance)
    -   `sh = 0.0` (Shaft contribution accumulator) [S1, unofficial]
    -   `sum = vec3<f32>(0.0)` (Color accumulator) [S1, unofficial]
3.  **View-Fog Transmittance Precomputation:**
    -   Let $y_0$ be the starting height and $dy$ be the height change per step along the ray [G].
    -   If $|dy| < 10^{-4}$ (horizontal ray):
        -   `dens_const = base * exp_fast(-k * y0)` [S1, unofficial]
        -   `trans_to_sample_h = exp_fast(dens_const * dt * i)` [S1, unofficial]
        -   `trans_to_end_h = exp_fast(dens_const * dt * (1.0 - i))` [S1, unofficial]
    -   Else (non-horizontal):
        -   `inv_kdy = 1.0 / (k * dy)`
        -   `B = exp_fast(-k * y0)`
        -   `r_f = exp_fast(-k * dy * dt * i)`
        -   `r_rem = exp_fast(-k * dy * dt * (1.0 - i))`
    [S1, unofficial]
4.  **Integration Loop:**
    -   Initialize jitter phase `j_phase` (typically in $[-0.5, 0.5]$) [S1, unofficial].
    -   Loop `i` from `0` to `steps - 1`:
        -   `ti = (float(i) + 0.5 + j_phase) * dt` [S1, unofficial]
        -   Clamp `j_phase` to $[0.0, 1.0]$ after adding 0.5 to ensure valid sample location [S1, unofficial].
        -   Calculate density at `ti` using the height fog model [S1, unofficial].
        -   Update transmittance `ts` using `a_ts` and precomputed transmittance factors [G].
        -   Calculate shaft contribution using `a_shaft`, density, `phase`, and `view_gate` [G].
        -   Accumulate color: `sum += shaft_contribution * ts` [S1, unofficial]
        -   Update `ts = ts * (1.0 - a_ts)`
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def exp_fast(x_in):
    """Fast approximation of e^(-x) for x >= 0."""
    x = max(x_in, 0.0)
    x2 = x * x
    return 1.0 / (1.0 + x + 0.48 * x2)

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def mix(a, b, t):
    return a + t * (b - a)

def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def vec3(r, g, b):
    return (r, g, b)

def add_vec3(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def mul_vec3_scalar(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def render_volumetric_light_shafts(rd, sun_dir, t_end, base, phase_blended, prev_steps, k,
                                   godray_steps_per_meter, godray_min_steps, godray_steps_fast, godray_step_q):
    # Validation
    if base <= 0.0 or t_end <= 0.0:
        return vec3(0.0, 0.0, 0.0)

    # Precompute constants
    mu = dot(rd, sun_dir)
    phase = phase_blended(mu)
    view_gate = 0.10 + 0.90 * smoothstep(0.0, 0.20, mu)

    # Calculate steps
    s_raw = math.ceil(t_end * godray_steps_per_meter)
    s_clamped = clamp(s_raw, godray_min_steps, godray_steps_fast)
    s_quantized = math.ceil((s_clamped + (godray_step_q - 1)) / godray_step_q) * godray_step_q
    steps = min(s_quantized, godray_steps_fast)

    dt = t_end / float(steps)
    a_ts = 1.0 - exp_fast(dt * 3.0)
    a_shaft = 1.0 - exp_fast(dt * 5.0)
    
    ts = 1.0
    sh = 0.0
    sum_color = vec3(0.0, 0.0, 0.0)

    # View-fog transmittance precomputation
    # y0 and dy are derived from camera position and ray direction [G]
    y0 = 0.0  # Placeholder for camera height; typically passed or computed [G]
    dy = rd[1]
    
    if abs(dy) < 1e-4:
        dens_const = base * exp_fast(-k * y0)
    else:
        inv_kdy = 1.0 / (k * dy)
        B = exp_fast(-k * y0)

    # Jitter phase initialization
    j_phase = 0.0

    for i in range(steps):
        # Update jitter phase
        j_phase = clamp(j_phase + 0.5, 0.0, 1.0)
        
        ti = (float(i) + 0.5 + j_phase) * dt
        
        # Calculate density at ti using height fog model
        if abs(dy) < 1e-4:
            density = dens_const
        else:
            density = base * exp_fast(-k * (y0 + dy * ti))
        
        # Calculate shaft contribution
        shaft_contrib = phase * view_gate * (1.0 - a_shaft)
        sum_color = add_vec3(sum_color, mul_vec3_scalar(shaft_contrib, ts))
        
        # Update transmittance
        ts = ts * (1.0 - a_ts)

    return sum_color
```

**Subtopics:**
- [Ray Marching Volume Rendering with Henyey-Greenstein Scattering](2545-ray-marching-volume-rendering-with-henyey-greenstein-scatter.md): Uses Henyey-Greenstein phase function for more realistic scattering angles, whereas this method uses a blended phase function optimized for godrays.
- [Volumetric Light Shafts (URP Raymarching)](3873-volumetric-light-shafts-urp-raymarching.md): URP-specific implementation, likely with different optimization targets and integration with Unity's rendering pipeline.
- [Ray Marching with Depth Testing](18412-ray-marching-with-depth-testing.md): Uses depth testing to terminate rays early, whereas this method uses fixed steps and temporal accumulation.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of steps per ray [S1, unofficial]. $N$ is clamped between `GODRAY_MIN_STEPS` and `GODRAY_STEPS_FAST` [S1, unofficial].
- **Memory Complexity:** $O(1)$ per pixel for the integration state [S1, unofficial].
- **Performance:** Single-pass, full-resolution rendering [S1, unofficial]. Temporal accumulation helps reduce noise and shimmer, allowing for lower step counts or faster convergence [S1, unofficial].
- **Strengths:** Efficient single-pass approach, reduced shimmer via quantization and temporal accumulation, good visual quality for godrays [S1, unofficial].
- **Limitations:** Fixed step size may lead to aliasing or inefficiency in sparse volumes [G]. Approximations for exponential and power functions may introduce slight inaccuracies [S1, unofficial].
- **When to use:** When rendering volumetric light shafts (godrays) is required with temporal stability and single-pass performance [S1, unofficial].
- **When not to use:** When high-fidelity scattering with complex phase functions is needed, or when adaptive stepping is required for sparse volumes [G].

## Background
This method is a fixed-step ray marching technique designed for real-time rendering of volumetric light shafts [S1, unofficial]. It is implemented within voxel engine architectures to handle full-resolution godray compositing with temporal stability [S1, unofficial].

## Sources
[S1] aleksanderhan/voxel-engine-v0, https://github.com/aleksanderhan/voxel-engine-v0, fetched 2026-11-06 (unofficial)
