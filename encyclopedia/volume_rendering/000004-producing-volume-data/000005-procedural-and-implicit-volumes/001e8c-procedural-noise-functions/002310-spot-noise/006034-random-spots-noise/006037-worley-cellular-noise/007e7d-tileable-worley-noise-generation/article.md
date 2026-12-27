# Tileable Worley Noise Generation
Also called: Tileable Volume Noise, Worley Noise 3D, Worley Noise Volume Generation

## Overview
A technique to fill a 3D texture with Worley noise to serve as a shape eroder for volumetric clouds [S1, unofficial]. It differs from standard Worley Cellular Noise by ensuring periodic boundary conditions through modular arithmetic on cell indices, and from Periodic Cellular Structure Replication by computing the noise values directly in a compute shader for a fixed 32³ resolution rather than replicating a smaller tile [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Voxel coordinates `pixel` (integer 3D vector) [S1, unofficial].
- Output: A 3D texture `outVolTex` of size 32x32x32 with format `rgba8` at binding point 0 [S1, unofficial].

**Data Structures:**
- `outVolTex`: `image3D` buffer storing `rgba8` values [S1, unofficial].
- Internal variables: `vec3` for coordinates, `float` for distances and noise values, `int` for indices [S1, unofficial].

**Hash Function:**
The pseudo-random value for an integer grid point $n$ is generated using a sine-based hash [S1, unofficial]:
$$ hash(n) = \text{fract}(\sin(n + 1.951) \times 43758.5453123) $$
where $\text{fract}(x) = x - \lfloor x \rfloor$ [S1, unofficial].

**Trilinear Interpolation Noise:**
The scalar noise function $noise(x)$ for a 3D point $x$ uses trilinear interpolation of hash values at the 8 corners of the unit cube containing $x$ [S1, unofficial]:
1. Compute integer part $p = \lfloor x \rfloor$ and fractional part $f = x - p$ [S1, unofficial].
2. Smooth the fractional part: $f = f \cdot (3.0 - 2.0 \cdot f)$ [S1, unofficial].
3. Compute base index $n = p_x + 57.0 \cdot p_y + 113.0 \cdot p_z$ [S1, unofficial].
4. Interpolate:
$$ noise(x) = \text{mix}\left( \text{mix}\left( \text{mix}(h_0, h_1, f_x), \text{mix}(h_{57}, h_{58}, f_x), f_y \right), \text{mix}\left( \text{mix}(h_{113}, h_{114}, f_x), \text{mix}(h_{170}, h_{171}, f_x), f_y \right), f_z \right) $$
where $h_i = hash(n + i)$ [S1, unofficial].

**Tileable Worley Distance:**
For a point $p$ and cell count $C$, the squared distance to the nearest feature point is computed [S1, unofficial]:
1. Scale point: $p_{cell} = p \times C$ [S1, unofficial].
2. Initialize distance $d = 1.0 \times 10^{10}$ [S1, unofficial].
3. Iterate over neighbor offsets $xo, yo, zo \in \{-1, 0, 1\}$ [S1, unofficial]:
   - Calculate tile coordinate: $tp = \lfloor p_{cell} \rfloor + vec3(xo, yo, zo)$ [S1, unofficial].
   - Calculate vector to nearest feature point: $tp = p_{cell} - tp - vec3(noise(\text{mod}(tp, C)))$ [S1, unofficial].
   - Update distance: $d = \min(d, \text{dot}(tp, tp))$ [S1, unofficial].
4. Clamp final distance: $d = \max(0.0, \min(d, 1.0))$ [S1, unofficial].

**Stacked Noise Generation (FBM):**
For each voxel, 4 octaves of Worley noise are computed with base cell count 2.0 and multipliers 1.0, 2.0, 4.0, 8.0 [S1, unofficial]. The results are inverted ($1.0 - \text{noise}$) and combined into three FBM channels [S1, unofficial]:
- $W_0 = 1.0 - \text{cells}(p, 2.0)$
- $W_1 = 1.0 - \text{cells}(p, 4.0)$
- $W_2 = 1.0 - \text{cells}(p, 8.0)$
- $W_3 = 1.0 - \text{cells}(p, 16.0)$

The output channels are [S1, unofficial]:
- R: $\text{clamp}(W_0 \cdot 0.625 + W_1 \cdot 0.25 + W_2 \cdot 0.125, 0.0, 1.0)$
- G: $\text{clamp}(W_1 \cdot 0.625 + W_2 \cdot 0.25 + W_3 \cdot 0.125, 0.0, 1.0)$
- B: $\text{clamp}(W_2 \cdot 0.75 + W_3 \cdot 0.25, 0.0, 1.0)$
- A: $1.0$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __mod__(self, s): return Vec3(math.fmod(self.x, s), math.fmod(self.y, s), math.fmod(self.z, s))
    def floor(self): return Vec3(math.floor(self.x), math.floor(self.y), math.floor(self.z))
    def fract(self): return Vec3(self.x - math.floor(self.x), self.y - math.floor(self.y), self.z - math.floor(self.z))
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def mix(self, o, t): return Vec3(self.x + (o.x-self.x)*t, self.y + (o.y-self.y)*t, self.z + (o.z-self.z)*t)

def hash(n: int) -> float:
    return math.modf(math.sin(n + 1.951) * 43758.5453123)[0]

def noise(x: Vec3) -> float:
    p = x.floor()
    f = x.fract()
    f = f * (Vec3(3.0, 3.0, 3.0) - Vec3(2.0, 2.0, 2.0) * f)
    n = p.x + p.y * 57.0 + p.z * 113.0
    h = [hash(int(n + i)) for i in [0, 1, 57, 58, 113, 114, 170, 171]]
    m0 = Vec3(h[0], h[0], h[0]).mix(Vec3(h[1], h[1], h[1]), f.x).mix(Vec3(h[2], h[2], h[2]).mix(Vec3(h[3], h[3], h[3]), f.x), f.y)
    m1 = Vec3(h[4], h[4], h[4]).mix(Vec3(h[5], h[5], h[5]), f.x).mix(Vec3(h[6], h[6], h[6]).mix(Vec3(h[7], h[7], h[7]), f.x), f.y)
    return m0.mix(m1, f.z).x

def cells(p: Vec3, cellCount: float) -> float:
    pCell = p * cellCount
    d = 1.0e10
    for xo in [-1, 0, 1]:
        for yo in [-1, 0, 1]:
            for zo in [-1, 0, 1]:
                tp = pCell.floor() + Vec3(xo, yo, zo)
                nv = noise(tp % cellCount)
                tp = pCell - tp - Vec3(nv, nv, nv)
                d = min(d, tp.dot(tp))
    return max(0.0, min(d, 1.0))

def stackable3DNoise(pixel: tuple) -> tuple:
    coord = Vec3(pixel[0]/32.0, pixel[1]/32.0, pixel[2]/32.0)
    base = 2.0
    w0 = 1.0 - cells(coord, base*1.0)
    w1 = 1.0 - cells(coord, base*2.0)
    w2 = 1.0 - cells(coord, base*4.0)
    w3 = 1.0 - cells(coord, base*8.0)
    r = max(0.0, min(w0*0.625 + w1*0.25 + w2*0.125, 1.0))
    g = max(0.0, min(w1*0.625 + w2*0.25 + w3*0.125, 1.0))
    b = max(0.0, min(w2*0.75 + w3*0.25, 1.0))
    return (r, g, b, 1.0)

def main(outVolTex: list, pixel: tuple):
    outVolTex[pixel] = stackable3DNoise(pixel)
```

**Parameters:**
- Volume resolution: 32x32x32 [S1, unofficial].
- Base cell count: 2.0 [S1, unofficial].
- Octave multipliers: 1.0, 2.0, 4.0, 8.0 [S1, unofficial].
- FBM weights: [0.625, 0.25, 0.125] for first two channels, [0.75, 0.25] for third [S1, unofficial].

**Edge Cases and Pitfalls:**
- The highest octave (multiplier 8.0, absolute cell count 16.0) is noted to be dominated by sampling frequency rather than shape, yet the implementation includes it in the second and third FBM channels [S1, unofficial].

## Operating characteristics
- Time complexity: $O(1)$ per voxel, with a constant factor of $3^3=27$ hash lookups and interpolations per Worley octave, and 4 octaves per voxel [S1, unofficial].
- Memory complexity: $32^3 \times 4$ bytes = 128 KB for the output texture [S1, unofficial].
- Measured performance: Not given in the sources.
- Scaling: Fixed to 32³ resolution [S1, unofficial].
- Strengths: Tileable, fast procedural generation, suitable for volumetric cloud erosion [S1, unofficial].
- Limitations: Fixed resolution, limited frequency range due to sampling artifacts at high octaves [S1, unofficial].
- When to use: Volumetric cloud shape erosion [S1, unofficial].
- When not: When resolutions other than 32³ or non-fixed tile sizes are required [S1, unofficial].

## Background
Origin: Based on techniques described in a GitHub repository [S1, unofficial].
History: Implemented as a compute shader step for volumetric rendering pipelines [S1, unofficial].
Usage: Volumetric cloud rendering [S1, unofficial].

## Sources
[S1] OfenPower/RealtimeVolumetricCloudRenderer, https://github.com/OfenPower/RealtimeVolumetricCloudRenderer, fetched 2026-10-31 (unofficial)
