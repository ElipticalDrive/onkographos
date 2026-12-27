# Sine-based procedural voxel generation

Also called: Trigonometric voxel pattern

## Overview
Sine-based procedural voxel generation determines voxel occupancy and material properties by evaluating trigonometric functions against discrete spatial coordinates [S1, unofficial].

## How it works
**Inputs:**
- `pos`: A 3D coordinate vector $(pos_x, pos_y, pos_z)$ representing the voxel position [S1, unofficial].
- `width`: An integer defining the periodicity or scale of the pattern [S1, unofficial].

**Outputs:**
- A voxel state: either an "empty leaf" (void) or a "filled leaf" with associated RGB color and alpha value [S1, unofficial].

**Data Structures:**
- Each filled voxel entry stores:
  - `r`, `g`, `b`: 8-bit unsigned integers representing color channels [S1, unofficial].
  - `a`: 8-bit unsigned integer representing alpha [S1, unofficial].

**Steps:**
1. Compute `mod = width / 8` [S1, unofficial].
2. Normalize coordinates: `xx = (pos.x % mod) * 2 / mod - 1`, `yy = (pos.y % mod) * 2 / mod - 1`, `zz = (pos.z % mod) * 2 / mod - 1` [S1, unofficial].
3. Compute radius: `radius = (sin((pos.x / mod + pos.y / mod + pos.z / mod) / 5) + 1) * 0.3` [S1, unofficial].
4. Evaluate occupancy: If `xx^2 + yy^2 + zz^2 > radius` or `sin((pos.x * 16 + pos.y * 20 + pos.z * 30) / width) < 0`, return an empty leaf [S1, unofficial].
5. Compute color: `r = (pos.x / mod) * 0x20`, `g = (pos.y / mod) * 0x20`, `b = (pos.z / mod) * 0x20`, `a = 255` [S1, unofficial].
6. Return the filled leaf [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sine_based_voxel_generation(pos_x: int, pos_y: int, pos_z: int, width: int):
    mod = width / 8
    xx = (pos_x % mod) * 2 / mod - 1
    yy = (pos_y % mod) * 2 / mod - 1
    zz = (pos_z % mod) * 2 / mod - 1
    radius = (math.sin((pos_x / mod + pos_y / mod + pos_z / mod) / 5) + 1) * 0.3
    if (xx**2 + yy**2 + zz**2 > radius) or math.sin((pos_x * 16 + pos_y * 20 + pos_z * 30) / width) < 0:
        return None
    r = (pos_x / mod) * 0x20
    g = (pos_y / mod) * 0x20
    b = (pos_z / mod) * 0x20
    a = 255
    return {'r': r, 'g': g, 'b': b, 'a': a}
```

**Parameters:**
- `width`: Pattern scale [S1, unofficial].
- `0x20`: Constant `uint8_t` value (32) used to scale the RGB channels [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Displacement Noise
Harmonic trigonometric displacement noise adds organic or porous textures to volumes [S2, unofficial]. It computes a scalar displacement using the product of sines along each axis [S2, unofficial].
**Definition:**
$$d(x, y, z) = amp \cdot \sin(freq \cdot x) \cdot \sin(freq \cdot y) \cdot \sin(freq \cdot z)$$
[S2, unofficial].
**Code:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```rust
pub fn displacement_noise(p: Vec3, freq: f32, amp: f32) -> f32 {
    amp * (freq * p.x).sin() * (freq * p.y).sin() * (freq * p.z).sin()
}
```
[S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel, as the method performs a fixed number of arithmetic and trigonometric operations [G].
- **Memory Complexity:** $O(1)$ auxiliary space, requiring no large data structures [G].

## Background
Origin: Not given in the sources.

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
