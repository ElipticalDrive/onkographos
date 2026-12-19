# Polar Modulo

Also called: Angular Modulo, Polar Tiling

## Overview
Polar Modulo repeats a 2D pattern around the origin by a fixed angle determined by the number of repetitions [S1, unofficial]. It applies modulo arithmetic to the angular coordinate to create radial symmetry [S1, unofficial].

## How it works
**Inputs:** A 2D point $p = (x, y)$ and an integer $N$ (number of repetitions) [S1, unofficial].
**Outputs:** A wrapped 2D point $p'$ and an integer sector index $c$ [S1, unofficial].

**Data Structures:**
- $p$: `vec2` (float x, float y).
- $p'$: `vec2` (float x, float y).
- $c$: `int` (sector index).
- $N$: `int` (repetitions).

**Steps:**
1. Compute the angular step size: $\theta = 2\pi / N$ [S1, unofficial].
2. Compute the raw angle and radius: $\alpha = \operatorname{atan2}(y, x)$, $\rho = \sqrt{x^2 + y^2}$ [S1, unofficial].
3. Shift the angle to center the modulo window: $\alpha_{\text{shift}} = \alpha + \theta/2$ [S1, unofficial].
4. Determine the sector index: $k = \lfloor \alpha_{\text{shift}} / \theta \rfloor$ [S1, unofficial].
5. Wrap the angle into the primary sector: $\alpha' = (\alpha_{\text{shift}} \bmod \theta) - \theta/2$ [S1, unofficial].
6. Reconstruct the point: $p' = (\cos \alpha', \sin \alpha') \cdot \rho$ [S1, unofficial].
7. Fix the sector index for symmetry: If $|k| \ge N/2$, set $k = |k|$ [S1, unofficial].
8. Return $p'$ and $k$ [S1, unofficial].

**Formulas:**
- $\theta = 2\pi / N$ [S1, unofficial].
- $\alpha = \operatorname{atan2}(y, x) + \theta/2$ [S1, unofficial].
- $\rho = |p|$ [S1, unofficial].
- $k = \lfloor \alpha / \theta \rfloor$ [S1, unofficial].
- $\alpha' = \bmod(\alpha, \theta) - \theta/2$ [S1, unofficial].
- $p' = (\cos \alpha', \sin \alpha')\rho$ [S1, unofficial].
- Fix $k$ if $|k| \ge N/2$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def polar_modulo(p: tuple[float, float], N: int) -> tuple[tuple[float, float], int]:
    angle = 2.0 * math.pi / N
    a = math.atan2(p[1], p[0]) + angle / 2.0
    r = math.hypot(p[0], p[1])
    c = math.floor(a / angle)
    # GLSL-style mod: x - y * floor(x / y), returns [0, y)
    a = a - angle * math.floor(a / angle) - angle / 2.0
    p_prime = (math.cos(a) * r, math.sin(a) * r)
    if abs(c) >= N / 2:
        c = abs(c)
    return p_prime, c
```

**Parameters:**
- $N$: Number of repetitions. Not given in the sources.

**Edge Cases:**
- **Origin:** If $p = (0,0)$, $\rho=0$ and $\alpha$ is undefined. The result is $p'=(0,0)$ regardless of angle [G].

## Subtopics

### Tentacle Wave with Phase Lag
A method to animate tentacles using polar repetition and phase offsets to create a trailing, unforced drift effect [S2, unofficial]. Each strand has a unique phase offset, and the wave arrives later further down the strand [S2, unofficial]. It is chosen when organic, non-rigid motion is required for radial patterns [S2, unofficial].

**Definition:** Extends polar repetition by adding time-dependent displacement and per-strand phase offsets [S2, unofficial].

**Steps:**
1. Place tentacles using polar repetition [S2, unofficial].
2. Assign each strand a phase offset $\phi$ derived from a hash function: $\phi = \operatorname{hash11}(\text{idx})$ [S2, unofficial].
3. Calculate wave displacement using depth-dependent amplitude and phase lag [S2, unofficial].

**Formula:**
The tentacle position is calculated as:
$$ \text{ring} = R\,(0.98 - 0.06\,d_n) + (0.05 + 0.78\,d_n^{2})\,\sin(1.55\,d - 2t + \phi) $$
where $R$ is the bell radius, $d_n$ is normalized distance along the strand, $d$ is distance, $t$ is time, and $\phi$ is the phase offset [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S2] el-bakkali/manim-glsl-jellyfish, https://github.com/el-bakkali/manim-glsl-jellyfish, fetched 2026-10-26 (unofficial)
