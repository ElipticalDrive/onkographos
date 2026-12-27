# Ridged Multifractal

Also called: Ridged FBM, Ridged Noise, ridgedmf

## Overview
Ridged Multifractal is a fractal noise technique that generates sharp, ridge-like structures by applying a non-linear transformation to the absolute value of base noise, combined with inter-octave feedback [S1, unofficial]. Unlike standard FBM which produces soft, cloud-like volumes, Ridged Multifractal creates high-contrast linear features suitable for terrain ridges or lightning [S2]. It builds on Fractal Brownian Motion (FBM) by replacing linear summation with a ridge-specific kernel and a multiplicative feedback loop [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: 3D coordinate $p$, number of octaves, initial frequency, lacunarity $L$, gain $G$, ridge offset $O$, and a base noise function returning values in $[-1, 1]$ or $[0, 1]$ [S1, unofficial].
- Output: Scalar field value representing the ridged structure intensity [S1, unofficial].

**Data Structures**
- Standard floating-point accumulators for `sum`, `freq`, `amp`, and `prev` [S1, unofficial].

**Parameters**
- $O$ (Offset): Constant added to the absolute noise value before squaring, controlling ridge sharpness, typically $1.0$ [S1, unofficial].
- $L$ (Lacunarity): Frequency scaling per octave, typically $2.0$ [S2].
- $G$ (Gain): Amplitude scaling per octave, typically $0.5$ [S1, unofficial].
- Octaves: Number of summation layers. Typical value not given in the sources.

**Algorithm Steps**
1. Initialize `sum = 0`, `freq = Frequency`, `amp = 0.5`, `prev = 1.0` [S1, unofficial].
2. Loop for $i$ from $0$ to $\text{octaves}-1$:
   a. Compute base noise: $h = \text{noise}(p \times \text{freq})$ [S1, unofficial].
   b. Apply ridge transformation: $h_{\text{abs}} = |h|$, $h_{\text{ridge}} = (O - h_{\text{abs}})^2$ [S1, unofficial].
   c. Apply feedback and accumulate: $\text{sum} \leftarrow \text{sum} + h_{\text{ridge}} \times \text{amp} \times \text{prev}$ [S1, unofficial].
   d. Update feedback: $\text{prev} \leftarrow h_{\text{ridge}}$ [S1, unofficial].
   e. Update frequency: $\text{freq} \leftarrow \text{freq} \times L$ [S1, unofficial].
   f. Update amplitude: $\text{amp} \leftarrow \text{amp} \times G$ [S1, unofficial].
3. Return `sum` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ridged_multifractal(p, octaves, frequency, lacunarity, gain, offset, noise_func):
    sum_val = 0.0
    freq = frequency
    amp = 0.5
    prev = 1.0
    
    for _ in range(octaves):
        h = noise_func(p * freq)
        h_abs = abs(h)
        h_ridge = (offset - h_abs) ** 2
        sum_val += h_ridge * amp * prev
        prev = h_ridge
        freq *= lacunarity
        amp *= gain
        
    return sum_val
```

**Edge Cases and Pitfalls**
- When using the output for coloring, divide by $\max(\text{value}, 0.05)$ to prevent division by zero [S2].
- Apply a power curve to the color output to adjust contrast and brightness [S2].
- An alternative implementation normalizes the noise to $[0, 1]$ before the ridge transformation: $\text{abs}((\text{noise}(p) - 0.5) \times 2.0) / z$, accumulating over a fixed loop without feedback [S2].

## Operating characteristics
Time complexity scales linearly with the number of octaves. Memory complexity is $O(1)$ auxiliary space. Measured performance on specific hardware or resolutions is not given in the sources. Strengths include generating sharp, linear features for terrain and lightning; limitations include unsuitability for soft volumetric features like clouds [S2].

## Background
Origin, author, date, and specific paper are not given in the sources. It is widely used for terrain ridges and lightning effects [S2]. The technique relies on the absolute value of noise to create V-shaped ridges at zero crossings, distinguishing it from standard FBM which produces soft, isotropic noise [S2].

## Sources
[S1] Scrawk/Marching-Cubes-On-The-GPU, https://github.com/Scrawk/Marching-Cubes-On-The-GPU, fetched 2026-10-26 (unofficial)
[S2] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
