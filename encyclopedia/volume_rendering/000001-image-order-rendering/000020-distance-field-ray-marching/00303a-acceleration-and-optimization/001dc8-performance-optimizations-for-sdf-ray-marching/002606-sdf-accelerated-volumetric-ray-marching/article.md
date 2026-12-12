# SDF-Accelerated Volumetric Ray Marching

Also called: Bipolar ray marcher, Distance fields (SDF), SDF-accelerated volumetric rendering, Signed Distance Field (SDF) Ray Marching for Volumetrics

## Overview
SDF-Accelerated Volumetric Ray Marching is a technique that accelerates volumetric rendering by using a precomputed Signed Distance Field (SDF) to skip large empty spaces and determine safe step sizes [S1, unofficial][S2]. It solves the problem of wasting GPU cycles calculating zero-value samples in sparse volumes, which previously led to 'soft, undefined volumes' or 'horrible banding/noisy output' if sample counts were low [S1, unofficial]. Unlike uniform sampling, this method spends samples only where clouds exist, avoiding expensive calculations for empty space [S1, unofficial]. It sets itself apart from standard ray marching by using the SDF value to dictate step size outside the volume (large leaps) and a fixed small step size inside (detailed sampling), a hybrid approach often referred to as the "bipolar ray marcher" [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin (`rayStart`), ray direction (`rayDir`), SDF texture lookup function (`MapVolume`), fixed inner step size (`_StepSize`), maximum steps (`RAY_MAX_STEPS`) [S1, unofficial].
*   **Outputs:** Final color and opacity (`float4`), where RGB is accumulated scattering and A is transmittance [S1, unofficial].

**Data Structures:**
*   **SDF Texture:** A signed, half-precision floating point 3D texture [S1, unofficial].
    *   **Resolution:** 128x32x128 [S1, unofficial].
    *   **Sampling:** Non-uniform, stretched by a factor of 6 horizontally to cover a larger area [S1, unofficial].
    *   **Tiling:** Horizontal tiling for infinite extension [S1, unofficial].
    *   **Value:** Distance to the shell of the cloud volume [S1, unofficial].
    *   **Sign:** Negative if inside the volume, positive if outside [S1, unofficial].

**Parameters:**
*   `_StepSize`: Fixed step size used for ray marching when inside the cloud volume. Type: float (uniform) [S1, unofficial].
*   `RAY_MAX_STEPS`: Maximum number of ray march steps allowed per ray [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize scattering/transmission accumulator `intScattTrans` to `float4(0, 0, 0, 1)`. Initialize distance along ray `t` to 0 [S1, unofficial].
2.  **Loop:** Iterate `u` from 0 to `RAY_MAX_STEPS` [S1, unofficial].
3.  **Position:** Calculate current ray position: `rayPos = rayStart + rayDir * t` [S1, unofficial].
4.  **SDF Evaluation:** Sample the SDF texture at `rayPos` to get `sdf`. Function: `float sdf = MapVolume(rayPos)` [S1, unofficial].
5.  **Inside Volume Check:** If `sdf < 0` (inside volume):
    *   Calculate extinction using `DensityFunction(sdf) = max(-sdf, 0)` [S1, unofficial].
    *   Calculate transmittance: `transmittance = exp(-extinction * _StepSize)` [S1, unofficial].
    *   Get luminance for the current ray position: `luminance = Luminance(rayPos)` [S1, unofficial].
    *   Integrate scattering: `integScatt = luminance - luminance * transmittance` [S1, unofficial].
    *   Update accumulator: `intScattTrans.rgb += integScatt * intScattTrans.a` [S1, unofficial].
    *   Update alpha: `intScattTrans.a *= transmittance` [S1, unofficial].
    *   **Opaque Check:** If `intScattTrans.a < 0.003`, set `intScattTrans.a = 0.0` and break loop [S1, unofficial].
6.  **March Forward:** Update `t`. If inside volume (`sdf < 0`), step by `_StepSize`. If outside (`sdf >= 0`), step by `max(sdf, _StepSize)` [S1, unofficial]. This ensures the ray jumps directly to the next potential intersection without missing opaque regions [S2].
7.  **Return:** Return `float4(intScattTrans.rgb, 1-intScattTrans.a)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def Raymarch(rayStart: list, rayDir: list, MapVolume, _StepSize: float, RAY_MAX_STEPS: int) -> list:
    # Scattering in RGB, transmission in A
    intScattTrans = [0.0, 0.0, 0.0, 1.0]
    t = 0.0
    
    for u in range(RAY_MAX_STEPS):
        # Current ray position
        rayPos = [rayStart[i] + rayDir[i] * t for i in range(3)]
        
        # Evaluate our signed distance field at the current ray position
        sdf = MapVolume(rayPos)
        
        # Only evaluate the cloud color if we're inside the volume
        if sdf < 0:
            # Density function: max(-sdf, 0)
            extinction = max(-sdf, 0.0)
            # Transmittance calculation
            transmittance = math.exp(-extinction * _StepSize)
            
            # Get the luminance for the current ray position
            # [G] Luminance is a standard volume color/density sampler at rayPos
            luminance = Luminance(rayPos)
            
            # Integrate scattering: luminance * (1 - transmittance)
            integScatt = [luminance[i] * (1.0 - transmittance) for i in range(3)]
            intScattTrans[0] += integScatt[0] * intScattTrans[3]
            intScattTrans[1] += integScatt[1] * intScattTrans[3]
            intScattTrans[2] += integScatt[2] * intScattTrans[3]
            intScattTrans[3] *= transmittance
            
            # Opaque check
            if intScattTrans[3] < 0.003:
                intScattTrans[3] = 0.0
                break
        
        # March forward; step size depends on if we're inside the volume or not
        if sdf < 0:
            t += _StepSize
        else:
            t += max(sdf, _StepSize)
            
    return [intScattTrans[0], intScattTrans[1], intScattTrans[2], 1.0 - intScattTrans[3]]

def Luminance(pos: list) -> list:
    # [G] Standard volume color/density lookup at pos
    return [1.0, 1.0, 1.0]
```

## Subtopics

### [SDF-Accelerated Volumetric Cloud Rendering](3700-sdf-accelerated-volumetric-cloud-rendering.md)
A technique to accelerate real-time volumetric cloud rendering by using a Signed Distance Field (SDF) to skip empty space and determine step sizes, allowing for high sample counts without performance loss. It solves the problem of wasting GPU cycles calculating zero-value samples in sparse cloud volumes, which previously led to 'soft, undefined volumes' or 'horrible banding/noisy output' if sample counts were low. Unlike uniform sampling, this method spends samples only where clouds exist, avoiding expensive calculations for empty space. It is used in the UHawk VR engine for real-time volumetric cloud rendering in VR to avoid banding/noise and improve performance by skipping empty space.

### SDF-Accelerated Volumetric Ray Marching with Winding Number Boundary Check
An acceleration technique for checking if a non-linear ray has departed a heterogeneous refractive medium, replacing expensive per-step mesh intersection tests [S3]. It uses fast winding numbers (Barill et al. [2018]) for inside-outside tests after several ray tracing steps, determined by the Signed Distance Function (SDF) [S3]. It precomputes SDF of volumes on a sparse uniform grid and interpolates using cubic splines [S3]. It uses SDF to determine when to switch from fast-winding-number tests to exact binary search intersections near the boundary [S3]. To ensure no bias, exact intersections are found using binary search when the ray is near the boundary [S3]. Use of SDFs resulted in a rendering speedup of around 30% [S3].

## Operating characteristics
*   **Time Complexity:** The SDF allows skipping empty space, reducing the number of samples required compared to uniform sampling [S2]. Adaptively sampled distance fields (ADFs) achieve rendering speedups of up to 20 times compared to uniform sampling in complex scenes [S2]. The winding number variant achieves a speedup of around 30% [S3].
*   **Memory Complexity:** Requires storage for the SDF texture [S2]. A typical resolution is 128x32x128 half-precision floats [S1, unofficial].
*   **Measured Performance:** Recalculating the SDF texture is expensive (approx 200ms on GTX1070 for a 3-pass compute shader) [S1, unofficial].
*   **Scaling:** Performance scales with the sparsity of the volume; more empty space yields greater speedups [S2].
*   **Strengths:** Avoids expensive calculations for empty space [S1, unofficial]. Maintains accuracy while accelerating traversal in volumes with isolated structures [S2].
*   **Limitations:** Recalculating the SDF is expensive, limiting the system to static cloud volumes unless movement is achieved by scrolling the volume texture rather than regenerating the SDF [S1, unofficial].
*   **When to use:** Real-time volumetric rendering where empty space skipping is critical, such as cloud rendering [S1, unofficial].
*   **When not to use:** Dynamic volumes that require frequent SDF regeneration [S1, unofficial].

## Background
The technique is based on the concept of using Signed Distance Fields for empty space skipping, originally adapted from implicit surface rendering (sphere tracing) [S2][S1, unofficial]. The specific "bipolar ray marcher" implementation for volumetric clouds was developed for the UHawk VR engine [S1, unofficial]. The use of SDFs for refractive media boundary checks builds on work by Barill et al. [2018] and Bálint and Valasek [2018] [S3].

## Sources
[S1] Rendering volumetric clouds using signed distance fields, https://blog.uhawkvr.com/rendering/rendering-volumetric-clouds-using-signed-distance-fields/, fetched 2026-10-26 (unofficial)
[S2] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S3] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
