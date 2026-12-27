# Hybrid Cloud Noise Generation


## Overview
Hybrid Cloud Noise Generation creates volumetric cloud structures by combining multiple noise primitives or procedural techniques to simulate the complex, multi-scale appearance of real-world clouds [S1, unofficial]. It differs from single-function methods by allowing distinct visual characteristics—such as puffy bases and wispy tops—to be generated simultaneously through layered or masked evaluation [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: 3D position $(X, Y, Z)$, number of octaves/frequencies $n$, and configuration parameters for each noise component (e.g., roughness, absolute value toggle) [S1, unofficial][S2, unofficial].
- **Outputs**: A scalar density value $T$ representing the cloud volume [S2, unofficial].

### Data Structures
- For the Gardner variant, arrays `FX`, `FY`, `C`, `PX`, `PY` of size $n$ store frequency, amplitude, and phase offset values [S2, unofficial].

### Steps (General Hybrid Approach)
1. **Define Components**: Identify the noise types to combine (e.g., sparse-convolution, Perlin) [S1, unofficial].
2. **Configure Masks**: Use noise mask features to isolate specific regions or features (e.g., puffy vs. wispy) [S1, unofficial].
3. **Evaluate**: Compute the value for each component at the query point [S1, unofficial].
4. **Combine**: Use the noise mask feature of the cloud noise node to blend the results into a hybrid cloud base [S1, unofficial].

### Steps (Gardner Noise Specific Implementation)
1. **Initialize Arrays**: Create arrays `FX`, `FY`, `C`, `PX`, `PY` of size $n$ [S2, unofficial].
2. **Set Base Values**: $FX[0] = 2$, $FY[0] = 2$, $C[0] = 3$, $T_0 = 1$ [S2, unofficial].
3. **Calculate Frequencies and Amplitudes**: Loop $i$ from 1 to $n-1$: $FX[i] = 2 \cdot FX[i-1]$, $FY[i] = 2 \cdot FX[i-1]$, $C[i] = 0.707 \cdot C[i-1]$ [S2, unofficial].
4. **Calculate Phase Offsets**: For each $i$ from 1 to $n-1$: $PX[i] = \frac{\pi}{2} \sin(0.5 \cdot FY[i] \cdot Y) + \pi \sin(FX[i] \cdot Z / 2)$, $PY[i] = \frac{\pi}{2} \sin(0.5 \cdot FX[i] \cdot X) + \pi \sin(FX[i] \cdot Z / 2)$ [S2, unofficial].
5. **Calculate Sums**: $sum1 = \sum_{i=1}^{n-1} C[i] \cdot \sin(FX[i] \cdot X + PX[i] + T_0)$, $sum2 = \sum_{i=0}^{n-1} C[i] \cdot \sin(FY[i] \cdot Y + PY[i] + T_0)$ [S2, unofficial].
6. **Compute Final Value**: $T = \frac{sum1 \cdot sum2 + 3}{10}$ [S2, unofficial].
7. **Clamp**: If $T < 0.2$, set $T = 0$. If $T > 1$, set $T = 1$ [S2, unofficial].

### Parameters
- $n$: Number of octaves/frequencies. Typical value is 7 [S2, unofficial].

### Edge Cases and Pitfalls
- The Gardner implementation uses specific clamping thresholds (0.2 and 1.0) which significantly affect the cloud density distribution [S2, unofficial].
- Phase offsets $PX[i]$ and $PY[i]$ depend on two coordinates each ($Y,Z$ and $X,Z$ respectively), not all three [S2, unofficial].
- Not given in the sources for other precision or boundary pitfalls.

### Pseudocode (Gardner Noise)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gardner_noise(x, y, z, n=7):
    # Initialize arrays
    fx = [0.0] * n
    fy = [0.0] * n
    c = [0.0] * n
    px = [0.0] * n
    py = [0.0] * n

    # Set base values
    fx[0] = 2.0
    fy[0] = 2.0
    c[0] = 3.0
    t0 = 1.0

    # Calculate frequencies and amplitudes
    for i in range(1, n):
        fx[i] = 2.0 * fx[i-1]
        fy[i] = 2.0 * fx[i-1]
        c[i] = 0.707 * c[i-1]

    # Calculate phase offsets
    for i in range(1, n):
        px[i] = (math.pi / 2.0) * math.sin(0.5 * fy[i] * y) + math.pi * math.sin(fx[i] * z / 2.0)
        py[i] = (math.pi / 2.0) * math.sin(0.5 * fx[i] * x) + math.pi * math.sin(fx[i] * z / 2.0)

    # Calculate sum1
    sum1 = 0.0
    for i in range(1, n):
        sum1 += c[i] * math.sin(fx[i] * x + px[i] + t0)

    # Calculate sum2
    sum2 = 0.0
    for i in range(0, n):
        sum2 += c[i] * math.sin(fy[i] * y + py[i] + t0)

    # Compute final value
    t = (sum1 * sum2 + 3.0) / 10.0

    # Clamp
    if t < 0.2:
        t = 0.0
    if t > 1.0:
        t = 1.0

    return t
```

## Subtopics

### [Worley-Perlin Hybrid Noise Texture Generation](25138-worley-perlin-hybrid-noise-texture-generation.md)
Generates a 3D noise texture by combining Worley (cellular) noise and Perlin noise, followed by contrast adjustment and thresholding to create sharp edges. It differs from pure cellular or pure fractal noise methods by introducing a blending parameter to control the contribution of the Perlin component, allowing for tunable cloud-like structures with distinct boundaries.

### Gardner Noise
A procedural noise function for cloud simulation, based on Geoffrey Y. Gardner's 'Visual Simulation of Clouds', using layered sine waves with specific frequency and amplitude scaling [S2, unofficial]. It uses a deterministic phase offset calculation based on two spatial coordinates each and a specific clamping range to define cloud density [S2, unofficial].

## Operating characteristics
- Time and memory complexity are not given in the sources.
- Measured performance, scaling, strengths, limitations, and usage recommendations are not given in the sources.

## Background
The concept of hybrid cloud noise generation is demonstrated in practical workflows using Houdini and Arnold, where sparse-convolution and Perlin-like noises are combined with masks to create realistic cloudscapes [S1, unofficial]. Gardner Noise originates from Geoffrey Y. Gardner's work on visual simulation of clouds, utilizing layered sine waves [S2, unofficial].

## Sources
[S1] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
[S2] roblesch/ray-marching, https://github.com/roblesch/ray-marching, fetched 2026-10-31 (unofficial)
