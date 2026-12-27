# Volumetric Ray Marching with Noise

Also called: Noise Volume Rendering

## Overview
A real-time volumetric rendering technique that samples a 3D noise texture along a ray passing through a spherical cloud volume to compute opacity and color [S1, unofficial].

## How it works
**Inputs:**
- `fragPos`: Fragment position in world space.
- `viewRay`: Normalized view direction vector.
- `center`: Center of the spherical cloud volume.
- `radius`: Radius of the spherical cloud volume.
- `fNoiseSizeAdjust`: Scaling factor to convert world space to local texture space.
- `numOctaves`: Number of octaves for the noise function.
- `noiseOpacity`: Scaling factor for accumulated opacity.
- `minNoiseSteps`: Minimum number of steps.
- `maxNoiseSteps`: Maximum number of steps.
- `minNoiseColor`: Base color for the noise volume.
- `noiseColorScale`: Scaling factor for the noise color contribution.
- `stepSize`: Step size in texture space.
- `fragTex`: 2D fragment texture coordinate for alpha falloff.

**Outputs:**
- `color`: Final RGBA color of the fragment.

**Data Structures:**
- `noise3D(pos, octaves)`: Standard 3D procedural noise function returning a `vec4` where `.xyz` represents the noise vector and `.a` represents the noise magnitude/alpha [G].
- `saturate(x)`: Clamps `x` to `[0, 1]` [G].
- `normalize(v)`: Normalizes vector `v` [G].
- `dot(a, b)`: Dot product of vectors `a` and `b` [G].
- `length(v)`: Euclidean length of vector `v` [G].
- `clamp(x, mn, mx)`: Clamps `x` to `[mn, mx]` [G].
- `sqrt(x)`: Square root of `x` [G].

**Steps:**
1. Intersect ray `fragPos + t * viewRay` with sphere `(center, radius)` to obtain `tnear` and `tfar` [S1, unofficial]. Discard the fragment if no intersection exists [S1, unofficial].
2. Compute world-space bounds using `worldNear = fragPos + viewRay * tnear` and `worldFar = fragPos + viewRay * tfar` [S1, unofficial].
3. Convert to local texture space via `localTexNear = worldNear * fNoiseSizeAdjust` and `localTexFar = worldFar * fNoiseSizeAdjust` [S1, unofficial].
4. Calculate step count as `iSteps = length(localTexFar - localTexNear) / stepSize` [S1, unofficial]. Clamp `iSteps` to the range `[minNoiseSteps, maxNoiseSteps]` [S1, unofficial].
5. Initialize the marcher with `currentTex = localTexNear` [S1, unofficial], `unitTex = localTexNear` [G], `localTexDelta = (localTexFar - localTexNear) / (iSteps - 1)` [S1, unofficial], `opacityAdjust = noiseOpacity / (iSteps - 1)` [S1, unofficial], `lightAdjust = 1.0 / (iSteps - 1)` [S1, unofficial], `runningOpacity = 0` [S1, unofficial], and `runningLight = 0` [S1, unofficial].
6. Iterate `iSteps` times: sample `noiseCell = noise3D(currentTex, numOctaves)` [S1, unofficial]. Adjust the noise vector with `noiseCell.xyz += normalize(unitTex)` [S1, unofficial]. Accumulate opacity via `runningOpacity += noiseCell.a * (1.0 - dot(unitTex, unitTex))` [S1, unofficial]. Accumulate light via `runningLight += saturate(dot(noiseCell.xyz, vec3(0, 1, 0)) * 0.5 + 0.5)` [S1, unofficial]. Advance positions with `currentTex += localTexDelta` [S1, unofficial] and `unitTex += localTexDelta` [S1, unofficial].
7. Compute the base color as `col = minNoiseColor + (noiseColorScale * runningLight * lightAdjust)` [S1, unofficial]. Compute alpha using `alpha = 1 - length(fragTex - vec2(0.5)) * 2` [S1, unofficial]. Clamp the accumulated opacity with `runningOpacity = saturate(runningOpacity * opacityAdjust)` [S1, unofficial]. Return the final color as `color = vec4(vec3(col), runningOpacity * alpha)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_sphere_intersect(origin, direction, center, radius):
    oc = origin - center
    a = dot(direction, direction)
    half_b = dot(oc, direction)
    c = dot(oc, oc) - radius * radius
    disc = half_b * half_b - a * c
    if disc < 0:
        return None, None
    sqrt_disc = sqrt(max(0.0, disc))
    t1 = (-half_b - sqrt_disc) / a
    t2 = (-half_b + sqrt_disc) / a
    if t1 < 0: t1 = t2
    if t1 < 0: return None, None
    return t1, t2

def noise3D(pos, octaves):
    # Standard 3D procedural noise evaluation [G]
    return vec4(0.0, 0.0, 0.0, 0.0) # Placeholder for actual noise implementation [G]

def ray_march_noise(fragPos, viewRay, center, radius, fNoiseSizeAdjust, numOctaves,
                    noiseOpacity, minNoiseSteps, maxNoiseSteps, minNoiseColor,
                    noiseColorScale, stepSize, fragTex):
    tnear, tfar = ray_sphere_intersect(fragPos, viewRay, center, radius)
    if tnear is None: return vec4(0.0, 0.0, 0.0, 0.0) # Discard if no intersection [S1, unofficial]

    worldNear = fragPos + viewRay * tnear
    worldFar = fragPos + viewRay * tfar

    localTexNear = worldNear * fNoiseSizeAdjust
    localTexFar = worldFar * fNoiseSizeAdjust

    iSteps = length(localTexFar - localTexNear) / stepSize
    iSteps = int(clamp(iSteps, minNoiseSteps, maxNoiseSteps))
    if iSteps < 2: iSteps = 2 # Guard against division by zero [G]

    currentTex = localTexNear
    unitTex = localTexNear # Initialized from standard practice [G]
    localTexDelta = (localTexFar - localTexNear) / (iSteps - 1)
    opacityAdjust = noiseOpacity / (iSteps - 1)
    lightAdjust = 1.0 / (iSteps - 1)
    runningOpacity = 0.0
    runningLight = 0.0

    for _ in range(iSteps):
        noiseCell = noise3D(currentTex, numOctaves)
        noiseCell.xyz += normalize(unitTex)
        runningOpacity += noiseCell.a * (1.0 - dot(unitTex, unitTex))
        runningLight += saturate(dot(noiseCell.xyz, vec3(0, 1, 0)) * 0.5 + 0.5)
        currentTex += localTexDelta
        unitTex += localTexDelta

    col = minNoiseColor + (noiseColorScale * runningLight * lightAdjust)
    alpha = 1.0 - length(fragTex - vec2(0.5)) * 2.0 # fragTex assumed to be fragment UV [G]
    runningOpacity = saturate(runningOpacity * opacityAdjust)
    return vec4(vec3(col), runningOpacity * alpha)
```

**Parameters:**
- `noiseOpacity`: Scaling factor for accumulated opacity [S1, unofficial].
- `minNoiseSteps`: Minimum number of steps [S1, unofficial].
- `maxNoiseSteps`: Maximum number of steps [S1, unofficial].
- `minNoiseColor`: Base color for the noise volume [S1, unofficial].
- `noiseColorScale`: Scaling factor for the noise color contribution [S1, unofficial].
- Typical values: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- Division by zero in `localTexDelta` and adjustments if `iSteps` is 1. The clamping of `minNoiseSteps` should ensure `iSteps >= 2`, or a guard is required [G].
- `dot(unitTex, unitTex)` in opacity accumulation grows quadratically as `unitTex` marches, potentially making the term `(1.0 - dot(unitTex, unitTex))` negative and reducing opacity contributions [S1, unofficial].
- `fragTex` in the alpha calculation is not defined in the source steps. It is assumed to be a 2D texture coordinate or screen-space projection [G].

## Operating characteristics
Not given in the sources.

## Background
This method is part of a procedural cloud rendering pipeline, specifically utilizing noise-based density modulation [S1, unofficial].

## Sources
[S1] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
