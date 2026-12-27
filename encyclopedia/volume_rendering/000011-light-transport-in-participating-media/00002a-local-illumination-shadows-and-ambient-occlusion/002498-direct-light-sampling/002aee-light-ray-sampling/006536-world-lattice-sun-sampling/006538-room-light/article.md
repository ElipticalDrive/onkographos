# Room Light

Also called: Single-probe bounce approximation, Spherical harmonic ambient bounce

## Overview
Room Light estimates the colour of bounced light in a room by sampling what colour light lands on surfaces around the player, then skewing the ambient lighting by that answer [S1, unofficial]. It differs from full bounce solvers or probe lattices by using a single probe per room, avoiding the cost of spatial variation machinery which produces blotches rather than light [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Player position and orientation, world geometry, sun direction, sky parameters, and the previous frame's spherical harmonic coefficients [S1, unofficial].
**Outputs:** A band-1 spherical harmonic representation of the ambient light field at the player's position, used to tint global illumination [S1, unofficial].

### Data Structures
The method maintains a `RoomLight` struct with the following fields [S1, unofficial]:
- `dirs`: An array of 512 unit vectors representing sample directions, distributed via a golden spiral.
- `rad`: An array of 512 radiance values (RGB), persistent across frames.
- `next`: An index for the circular buffer, tracking which direction to sample next.
- `sh`: An array of 4 band-1 spherical harmonic coefficients ($Y_0, Y_1, Y_2, Y_3$).
- `lit_sh`: Cached spherical harmonic coefficients derived from the sunlit world lattice.
- `tick`: A frame counter.

### Parameters
- `DIRS = 512`: Total number of sample directions [S1, unofficial].
- `PER_FRAME = 48`: Number of directions re-marched each frame [S1, unofficial].
- `REACH = 40.0`: Maximum ray length in blocks. Rays exceeding this are treated as having escaped to the sky [S1, unofficial].
- `LIT_EVERY = 4`: Frames between full sweeps of the sunlit world lattice [S1, unofficial].
- `LATTICE = 1.0`: Spacing of the world lattice of candidate surfaces in blocks [S1, unofficial].
- `RANGE = 18.0`: Maximum distance a lit surface can be from the player and still contribute [S1, unofficial].
- `FADE = 5.0`: Width of the fade-out at the `RANGE` boundary [S1, unofficial].
- `PROBE_UP = 20.0`: Vertical offset above a lattice column where the surface search begins [S1, unofficial].
- `SUN_REACH = 96.0`: Distance to cast a ray toward the sun to determine if a lattice surface is sunlit [S1, unofficial].
- `SETTLE = 0.5`: Time constant in seconds for temporal smoothing [S1, unofficial].
- `DIRECTIONAL = false`: When false, band-1 spherical harmonic terms are zeroed to remove directional bias [S1, unofficial].
- `LIT_GAIN = 8.0`: Multiplier controlling how strongly the computed room lit colour tints the ambient lighting [S1, unofficial].

### Algorithm Steps

1.  **Initialize Directions**:
    Generate `DIRS` unit vectors using a golden spiral distribution [S1, unofficial]:
    $$
    y_i = 1.0 - 2.0 \cdot \frac{i + 0.5}{\text{DIRS}}
    $$
    $$
    r_i = \sqrt{\max(0.0, 1.0 - y_i^2)}
    $$
    $$
    t_i = \pi \cdot (3.0 - \sqrt{5.0}) \cdot i
    $$
    $$
    \text{dirs}[i] = (r_i \cos(t_i), y_i, r_i \sin(t_i))
    $$
    where $i \in [0, \text{DIRS}-1]$.

2.  **Per-Frame Sampling**:
    Loop `PER_FRAME` times. In each iteration:
    - Pick index `i = next`.
    - Advance `next = (next + 1) % DIRS`.
    - Call `sample_dir(world, eye, dirs[i], sky_params, face)` to get radiance `r` for that direction [S1, unofficial].
    - Store `r` in `rad[i]`.

3.  **Rebuild Spherical Harmonics**:
    Compute new SH coefficients from the full `dirs` and `rad` arrays [S1, unofficial]:
    $$
    \text{sh}[0] = \sum_{i=0}^{\text{DIRS}-1} \text{rad}[i] \cdot 0.282095
    $$
    $$
    \text{sh}[1] = \sum_{i=0}^{\text{DIRS}-1} \text{rad}[i] \cdot (0.488603 \cdot \text{dirs}[i].y)
    $$
    $$
    \text{sh}[2] = \sum_{i=0}^{\text{DIRS}-1} \text{rad}[i] \cdot (0.488603 \cdot \text{dirs}[i].z)
    $$
    $$
    \text{sh}[3] = \sum_{i=0}^{\text{DIRS}-1} \text{rad}[i] \cdot (0.488603 \cdot \text{dirs}[i].x)
    $$

4.  **Apply Monte-Carlo Sphere Weight**:
    Multiply all `sh` coefficients by the sphere weight $w = \frac{4.0 \cdot \pi}{\text{DIRS}}$ [S1, unofficial].

5.  **Integrate Sunlit Lattice (Periodic)**:
    If `tick % LIT_EVERY == 0`:
    - Compute `lit_sh` from the sunlit world lattice and add it to `sh` [S1, unofficial].
    - Cache `lit_sh` for reuse in subsequent frames until the next sweep.

6.  **Cosine Convolution**:
    Apply cosine convolution for diffuse lighting by multiplying band-1 terms (`sh[1..]`) by $\frac{2.0}{3.0}$. Band-0 (`sh[0]`) remains unchanged [S1, unofficial].

7.  **Remove Directional Bias (Optional)**:
    If `DIRECTIONAL` is false, zero out `sh[1..]` to prevent visible brightening when crossing sunbeams or walking past light sources [S1, unofficial].

8.  **Temporal Smoothing**:
    Smooth the result to prevent flashing [S1, unofficial]:
    $$
    k = 1.0 - \exp\left(-\frac{\Delta t}{\text{SETTLE}}\right)
    $$
    $$
    \text{sh} = \text{sh} + (\text{new\_sh} - \text{sh}) \cdot k
    $$

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar): return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar): return self.__mul__(scalar)

class RoomLight:
    def __init__(self):
        self.DIRS = 512
        self.PER_FRAME = 48
        self.REACH = 40.0
        self.LIT_EVERY = 4
        self.LATTICE = 1.0
        self.RANGE = 18.0
        self.FADE = 5.0
        self.PROBE_UP = 20.0
        self.SUN_REACH = 96.0
        self.SETTLE = 0.5
        self.DIRECTIONAL = False
        self.LIT_GAIN = 8.0

        self.dirs = [self._golden_spiral_dir(i) for i in range(self.DIRS)]
        self.rad = [Vec3(0.0, 0.0, 0.0) for _ in range(self.DIRS)]
        self.next_idx = 0
        self.sh = [Vec3(0.0, 0.0, 0.0) for _ in range(4)]
        self.lit_sh = [Vec3(0.0, 0.0, 0.0) for _ in range(4)]
        self.tick = 0

    def _golden_spiral_dir(self, i):
        y = 1.0 - 2.0 * (i + 0.5) / self.DIRS
        r = math.sqrt(max(0.0, 1.0 - y * y))
        t = math.pi * (3.0 - math.sqrt(5.0)) * i
        return Vec3(r * math.cos(t), y, r * math.sin(t))

    def sample_dir(self, world, eye, direction, sky_params, face):
        # Sources do not provide the ray march implementation [G]
        pass

    def update(self, world, eye, dt, sky_params, face):
        # 1. Per-Frame Sampling
        for _ in range(self.PER_FRAME):
            i = self.next_idx
            self.rad[i] = self.sample_dir(world, eye, self.dirs[i], sky_params, face)
            self.next_idx = (self.next_idx + 1) % self.DIRS

        # 2. Rebuild SH
        new_sh = [Vec3(0.0, 0.0, 0.0) for _ in range(4)]
        for i in range(self.DIRS):
            r = self.rad[i]
            d = self.dirs[i]
            new_sh[0] = new_sh[0] + r * 0.282095
            new_sh[1] = new_sh[1] + r * (0.488603 * d.y)
            new_sh[2] = new_sh[2] + r * (0.488603 * d.z)
            new_sh[3] = new_sh[3] + r * (0.488603 * d.x)

        # 3. Monte-Carlo Sphere Weight
        w = 4.0 * math.pi / self.DIRS
        for j in range(4):
            new_sh[j] = new_sh[j] * w

        # 4. Integrate Sunlit Lattice (Periodic)
        if self.tick % self.LIT_EVERY == 0:
            # Sources do not provide the lattice sweep implementation [G]
            self.lit_sh = self._compute_lattice_sh(world, eye)

        # Add lattice contribution
        for j in range(4):
            new_sh[j] = new_sh[j] + self.lit_sh[j]

        # 5. Cosine Convolution
        for j in range(1, 4):
            new_sh[j] = new_sh[j] * (2.0 / 3.0)

        # 6. Remove Directional Bias
        if not self.DIRECTIONAL:
            for j in range(1, 4):
                new_sh[j] = Vec3(0.0, 0.0, 0.0)

        # 7. Temporal Smoothing
        k = 1.0 - math.exp(-dt / self.SETTLE)
        for j in range(4):
            self.sh[j] = self.sh[j] + (new_sh[j] - self.sh[j]) * k

        self.tick += 1

    def _compute_lattice_sh(self, world, eye):
        # Sources do not provide the lattice sweep implementation [G]
        return [Vec3(0.0, 0.0, 0.0) for _ in range(4)]
```

### Edge Cases and Pitfalls
- **Sparkling/Flashing**: Using a moving sample set causes frame-to-frame disagreement (sparkles). A fixed set causes bias but holds still. Temporal smoothing prevents walls from flashing as the player walks [S1, unofficial].
- **Directional Bias**: Without zeroing band-1 terms when `DIRECTIONAL` is false, the lighting may visibly brighten when the player crosses sunbeams [S1, unofficial].

## Operating characteristics
The method maintains a constant per-frame cost by limiting active samples to `PER_FRAME`, with the remaining samples retaining the previous frame's answer [S1, unofficial]. The lattice update occurs every `LIT_EVERY` frames [S1, unofficial]. Strengths include low cost and stable lighting without spatial variation machinery [S1, unofficial]. Limitations include the single-probe constraint and potential directional bias if not handled [S1, unofficial].

## Background
Originated in the Wildforge voxel game engine, implemented in Rust [S1, unofficial].

## Sources
[S1] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
