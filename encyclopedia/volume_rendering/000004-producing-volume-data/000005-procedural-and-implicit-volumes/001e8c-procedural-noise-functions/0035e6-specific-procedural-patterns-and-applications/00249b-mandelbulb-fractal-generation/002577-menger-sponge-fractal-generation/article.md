# Menger Sponge Fractal Generation

Also called: Fractal sponge voxelization, Menger Sponge Fractal, Menger sponge procedural generation, SDF Menger Sponge

## Overview
Generates a 3D voxel grid or Signed Distance Field (SDF) representing a Menger sponge by iteratively removing subcubes where two or more coordinates fall into the middle third of their respective axes [S1, S2, S3, unofficial]. It differs from its parent [Mandelbulb Fractal Generation](3327-mandelbulb-fractal-generation.md) by using discrete coordinate modulo arithmetic and box intersections rather than continuous polar power transformations [S1, S2, S3, unofficial].

## How it works
**Inputs:**
- `p`: 3D point in space (`vec3`) [S2, unofficial].
- `pos`: 3D voxel position (`vec3`) [S1, unofficial].
- `width`: Initial grid or box dimension (default 1.0) [S1, S2, unofficial].
- `ITERATIONS`: Integer number of fractal iterations (typically 3) [S2, unofficial].

**Outputs:**
- For SDF raymarching: A signed distance value [S2, unofficial].
- For voxelization: A boolean flag `filled` indicating if the voxel is part of the sponge, or a colored leaf with alpha `0xff` and RGB scaled by position if filled, otherwise an empty leaf [S1, unofficial].

**Data Structures:**
- `s`: Scale factor, initialized to `1.0` [S2, unofficial].
- `d`: Distance accumulator, initialized to `sdBox(p, vec3(1.0))` [S2, unofficial].
- `filled`: Boolean, initialized to `true` [S1, unofficial].
- `div`: Division step, initialized to `width / 3.0` [S1, unofficial].

**Steps:**
1. **Initialize**: Set `s = 1.0` and `d = sdBox(p, vec3(1.0))` [S2, unofficial]. Set `filled = true` [S1, unofficial].
2. **Iterate**: Loop `m` from `0` to `ITERATIONS - 1`:
   a. **Modulo Wrap**: Calculate `a = mod(p * s, 2.0) - 1.0` [S2, unofficial].
   b. **Update Scale**: `s *= 3.0` [S2, unofficial].
   c. **Calculate Remainder**: Calculate `r = abs(1.0 - 3.0 * abs(a))` [S2, unofficial].
   d. **Check Removal Condition (Voxelization Path)**: For the current iteration scale `div`, check if:
      $$ \left( \lfloor \frac{pos_x}{div} \rfloor \bmod 3 = 1 \right) \lor \left( \lfloor \frac{pos_y}{div} \rfloor \bmod 3 = 1 \right) \lor \left( \lfloor \frac{pos_z}{div} \rfloor \bmod 3 = 1 \right) $$
      If the sum of boolean results exceeds 1, set `filled = false` and break [S1, unofficial].
   e. **Calculate Distance Contribution (SDF Path)**: Calculate corner distances `da = max(r.x, r.y)`, `db = max(r.y, r.z)`, `dc = max(r.z, r.x)` [S2, unofficial]. Calculate `c = (min(da, min(db, dc)) - 1.0) / s` [S2, unofficial]. Update distance `d = max(d, c)` [S2, unofficial].
3. **Finalize**:
   - **Voxelization**: If `filled` is `true`, return a colored leaf (RGB scaled by position, alpha 0xff). Otherwise, return an empty leaf [S1, unofficial].
   - **SDF**: Return `d` [S2, unofficial].

**Pseudocode (SDF Variant):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_menger_sponge(p, iterations=3):
    """
    Computes the Signed Distance Function for a Menger Sponge.
    """
    def sd_box(q, b):
        q_abs = abs(q) - b
        return length(max(q_abs, 0.0)) + min(max(q_abs.x, max(q_abs.y, q_abs.z)), 0.0)

    d = sd_box(p, vec3(1.0))
    s = 1.0

    for _ in range(iterations):
        a = (p * s) % 2.0 - 1.0  # GLSL mod(a, b) = a - b * floor(a/b)
        s *= 3.0
        r = abs(1.0 - 3.0 * abs(a))
        da = max(r.x, r.y)
        db = max(r.y, r.z)
        dc = max(r.z, r.x)
        c = (min(da, min(db, dc)) - 1.0) / s
        d = max(d, c)

    return d
```

**Pseudocode (Voxelization Variant):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_menger_sponge(pos, width, iterations=3):
    """
    Determines if a voxel at 'pos' is part of the Menger Sponge.
    Returns True if filled, False if removed.
    """
    filled = True
    div = width / 3.0

    for _ in range(iterations):
        x_mid = (math.floor(pos.x / div) % 3) == 1
        y_mid = (math.floor(pos.y / div) % 3) == 1
        z_mid = (math.floor(pos.z / div) % 3) == 1

        if (x_mid + y_mid + z_mid) > 1:
            filled = False
            break

        div /= 3.0

    return filled
```

**Parameters:**
- `ITERATIONS`: Number of recursive divisions. Typical value: 3 [S2, unofficial].
- `reduced_palette`: Boolean flag mentioned in sources but unused in logic [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision**: Not given in the sources. [S1, S2, S3, unofficial]
- **Boundaries**: Not given in the sources. [S1, S2, S3, unofficial]
- **Degenerate Input**: Not given in the sources. [S1, S2, S3, unofficial]

## Subtopics

### Menger Fractal Construction
A variant that generates the fractal by iteratively intersecting a box SDF with an infinite cross SDF using `max` operations [S3, unofficial]. It relies on the union of three infinite boxes along the X, Y, and Z axes (using `min` of box SDFs) to create the cross structure [S3, unofficial]. This method is used in raymarching for smooth rendering, whereas the voxelization method is used for discrete volume data [S3, unofficial]. It sets itself apart by using continuous SDF operations rather than discrete coordinate checks [S3, unofficial]. Choose this when rendering with raymarching; choose voxelization for sparse voxel octrees or grid-based storage [S3, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [S1, S2, S3, unofficial]
- **Memory Complexity**: Not given in the sources. [S1, S2, S3, unofficial]
- **Measured Performance**: Not given in the sources. [S1, S2, S3, unofficial]
- **Strengths**: Not given in the sources. [S1, S2, S3, unofficial]
- **Limitations**: Not given in the sources. [S1, S2, S3, unofficial]
- **When to use**: Not given in the sources. [S1, S2, S3, unofficial]

## Background
The procedural generation methods described here are modern implementations for computer graphics, popularized by raymarching communities [S2, S3, unofficial]. The SDF approach is notably featured in Inigo Quilez's articles on raymarching [S3, unofficial]. Not given in the sources for historical origin or specific year. [S1, S2, S3, unofficial]

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
[S3] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
