# Turbulence

Also called: Turbulent Noise

## Overview
Turbulence is a noise basis function that creates the visual impression of Brownian motion or turbulent flow by summing absolute values of noise at decreasing frequencies [S2, book]. It differs from standard Fractal Brownian Motion (FBM) by applying the absolute value operator to each octave, which introduces discontinuities in the gradient and reflects the underlying noise vectors [S2, book].

## How it works
**Inputs and Outputs**
- Input: A 3D position vector $\mathbf{p}$ ($\mathbb{R}^3$) [G].
- Output: A scalar value representing the accumulated turbulent noise magnitude [S1, unofficial].

**Data Structures**
The method requires a base noise function $\mathcal{N}$ that returns a signed scalar value [G].

**Algorithm Steps**
1. Initialize `sum = 0.0`, `freq = 1.0`, and `amp = 1.0` [S1, unofficial].
2. Loop `i` from 0 to 3 (inclusive):
   a. Evaluate the base noise function at the scaled position: `n = \mathcal{N}(\mathbf{p} \cdot \text{freq})` [S1, unofficial].
   b. Take the absolute value of the noise result: `|n|` [S1, unofficial].
   c. Add the weighted absolute noise to the sum: `sum += |n| \cdot \text{amp}` [S1, unofficial].
   d. Update frequency: `freq *= lacunarity` [S1, unofficial].
   e. Update amplitude: `amp *= gain` [S1, unofficial].
3. Return `sum` [S1, unofficial].

**Formula**
The mathematical definition for the documented implementation is:
$$ T(\mathbf{p}) = \sum_{i=0}^{3} | \mathcal{N}( \mathbf{p} \cdot \lambda^i ) | \cdot g^i $$
Where:
- $\mathbf{p}$ is the input position [G].
- $\mathcal{N}$ is the base noise function returning a signed scalar [G].
- $\lambda$ is the lacunarity (typically 2.0) [S1, unofficial].
- $g$ is the gain (typically 0.5) [S1, unofficial].
- The summation runs exactly 4 times ($i=0$ to $3$) [S1, unofficial].

**Parameters**
- `octives`: Integer constant, hardcoded to 4. Defines the exact number of noise octaves to accumulate [S1, unofficial].
- `lacunarity`: Float constant, typically 2.0. Frequency multiplier applied each octave [S1, unofficial].
- `gain`: Float constant, typically 0.5. Amplitude multiplier applied each octave [S1, unofficial].

**Edge Cases and Pitfalls**
- **Discontinuities**: The use of `abs()` creates sharp corners in the noise field where the original noise crosses zero, which is intentional for the "turbulent" look [S2, book].
- **Range**: The output range is not bounded to $[0, 1]$ or $[-1, 1]$ like the base noise, and grows with the number of octaves [G].
- **Precision**: Accumulating many octaves with high lacunarity can lead to precision loss in the lower bits if fixed-point arithmetic is used; floating-point is recommended [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def turbulence(pos, octives=4, lacunarity=2.0, gain=0.5):
    sum_val = 0.0
    freq = 1.0
    amp = 1.0
    for i in range(octives):
        noise_val = mnoise(pos * freq)
        sum_val += abs(noise_val) * amp
        freq *= lacunarity
        amp *= gain
    return sum_val

def mnoise(p):
    """Standard 3D gradient noise implementation."""
    import math
    def hash3d(x, y, z):
        h = x * 374761393 + y * 668265263 + z * 1274126177
        h = (h & 0x7fffffff) / 2147483647.0
        return h
    def grad3d(hash_val, x, y, z):
        h = int(hash_val * 15.0)
        u = x if h < 8 else y
        v = y if h < 4 else (x if h == 12 or h == 14 else z)
        return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)
    x, y, z = p
    xi, yi, zi = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    xf, yf, zf = x - xi, y - yi, z - zi
    u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)
    w = zf * zf * zf * (zf * (zf * 6.0 - 15.0) + 10.0)
    n000 = grad3d(hash3d(xi, yi, zi), xf, yf, zf)
    n100 = grad3d(hash3d(xi+1, yi, zi), xf-1, yf, zf)
    n010 = grad3d(hash3d(xi, yi+1, zi), xf, yf-1, zf)
    n110 = grad3d(hash3d(xi+1, yi+1, zi), xf-1, yf-1, zf)
    n001 = grad3d(hash3d(xi, yi, zi+1), xf, yf, zf-1)
    n101 = grad3d(hash3d(xi+1, yi, zi+1), xf-1, yf, zf-1)
    n011 = grad3d(hash3d(xi, yi+1, zi+1), xf, yf-1, zf-1)
    n111 = grad3d(hash3d(xi+1, yi+1, zi+1), xf-1, yf-1, zf-1)
    nx00 = n000 + u * (n100 - n000)
    nx10 = n010 + u * (n110 - n010)
    nx01 = n001 + u * (n101 - n001)
    nx11 = n011 + u * (n111 - n011)
    nxy0 = nx00 + v * (nx10 - nx00)
    nxy1 = nx01 + v * (nx11 - nx01)
    return nxy0 + w * (nxy1 - nxy0)
```

## Operating characteristics
- **Time Complexity**: $O(1)$ constant time for the documented 4-octave implementation, as the loop bound is hardcoded to 4 [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space [G].
- **Performance**: The cost is dominated by the base noise function evaluation [G].
- **Strengths**: Creates visually distinct, fragmented textures that mimic turbulent fluids or rough surfaces [S2, book]. Simple to implement [G].
- **Limitations**: The discontinuities from `abs()` can look unnatural if not tuned correctly [S2, book]. It lacks the smoothness of standard FBM [G].
- **When to use**: When simulating solid textures with a "carved" appearance, or when the visual style requires sharp transitions in noise gradients [S2, book].
- **When not to use**: When smooth, continuous variation is required (use standard FBM instead) [G].

## Background
The turbulence basis function was introduced in the context of solid texturing for volume rendering [S2, book]. It is described in the book *Volume Visualization and Volume Graphics* [S2, book], where it is noted for giving the impression of Brownian motion. The specific implementation using `mnoise` (a modified noise function) is found in the *VolumetricFire* project [S1, unofficial]. The technique relies on the self-similar $1/f$ pattern introduced by summing noise at decreasing frequencies, with the absolute value function reflecting the gradient vectors to create discontinuities [S2, book].

## Sources
[S1] yomotsu/VolumetricFire, https://github.com/yomotsu/VolumetricFire, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
