# Entry Align


## Overview
Entry Align is a sample placement strategy for fixed-step volume raycasting that shifts the first sample point half a step away from the volume entry boundary to align with the Riemann sum midpoint estimate [S1, unofficial]. Unlike its sibling [Eye Align](849-eye-align.md), which aligns samples relative to the eye position, Entry Align aligns the sampling grid relative to the volume geometry, eliminating the boundary estimation error at the entry point [S1, unofficial].

## How it works
**Inputs:**
- `entryPoint`: The 3D position where the ray enters the volume, in texture coordinates [S1, unofficial].
- `exitPoint`: The 3D position where the ray exits the volume, in texture coordinates [S1, unofficial].
- `dim`: The dimensions of the volume texture (width, height, depth) [S1, unofficial].
- `samplingRate`: The number of samples per voxel unit (samples per unit length in voxel space) [S1, unofficial].

**Outputs:**
- `tStart`: The starting parameter for the first sample along the ray, in texture coordinates [S1, unofficial].
- `tIncr`: The step increment between consecutive samples, in texture coordinates [S1, unofficial].
- `tEnd`: The total length of the ray in texture coordinates [S1, unofficial].

**Data Structures:**
- `ray`: A 3D vector representing the direction and length of the ray in texture space [S1, unofficial].
- `samples`: A scalar representing the total number of samples to be taken [S1, unofficial].

**Steps:**
1. Calculate the ray vector in texture coordinates:
   $$ \text{ray} = \text{exitPoint} - \text{entryPoint} $$ [S1, unofficial]
2. Calculate the total number of samples required based on the ray length in voxel units and the sampling rate:
   $$ \text{samples} = \|\text{ray} \times \text{dim}\| \times \text{samplingRate} $$ [S1, unofficial]
   The multiplication `ray * dim` scales the texture coordinate ray to voxel indices [G]. The function `length()` computes the Euclidean norm of the scaled vector [G].
3. Calculate the total length of the ray in texture coordinates:
   $$ t_{\text{End}} = \|\text{ray}\| $$ [S1, unofficial]
4. Calculate the step increment (distance between samples in texture parameter space):
   $$ t_{\text{Incr}} = \frac{t_{\text{End}}}{\text{samples}} $$ [S1, unofficial]
5. Set the start parameter to half a step from the entry point:
   $$ t_{\text{Start}} = 0.5 \times t_{\text{Incr}} $$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def entry_align(entry_point, exit_point, dim, sampling_rate):
    # 1. Calculate ray vector in texture coordinates
    ray = [exit_point[i] - entry_point[i] for i in range(3)]
    
    # 2. Calculate total number of samples
    # ray * dim scales texture coordinates to voxel indices [G]
    scaled_ray = [ray[i] * dim[i] for i in range(3)]
    samples = math.sqrt(sum(x**2 for x in scaled_ray)) * sampling_rate
    
    # 3. Calculate total ray length in texture coordinates
    t_end = math.sqrt(sum(x**2 for x in ray))
    
    # 4. Calculate step increment
    t_incr = t_end / samples
    
    # 5. Set start parameter to half a step from entry
    t_start = 0.5 * t_incr
    
    return t_start, t_incr, t_end
```
Note: The outputs `tStart`, `tIncr`, and `tEnd` are in texture coordinates. If marching the ray in world space with a unit direction vector `d`, divide the returned `t` values by `length(d)` to convert to world units [G].

**Parameters:**
- `samplingRate`: Determines the density of samples. Typical values depend on the desired visual quality and performance constraints [G].

**Edge Cases and Pitfalls:**
- **Back Boundary Error:** While Entry Align corrects the estimation error at the entry point, the last sample may still under- or overestimate the contribution at the exit boundary, depending on how close the final sample is to the back side of the volume [S1, unofficial]. This occurs because the step size is fixed based on the entry alignment, and the exit point is not necessarily aligned with a sample midpoint [G].

## Subtopics

### [Entry Exit Align](856-entry-exit-align.md)
A variant that aligns both the first and last samples to minimize boundary artifacts at entry and exit by adjusting the step size per ray. Recommended as best practice for zero performance impact and minimal errors.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Eliminates the boundary estimation error at the entry point, which is a common artifact in naive fixed-step raycasting [S1, unofficial].
- **Limitations:** Does not correct the boundary error at the exit point [S1, unofficial]. The fixed step size may lead to suboptimal sampling density if the ray length varies significantly across pixels, though the step size is calculated per ray [G].
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
Entry Align was introduced to address Riemann sum midpoint estimation errors where samples over- or underestimate contributions at boundaries [S1, unofficial]. It shifts samples half a step to align with the entry point, similar to techniques described in "Real-Time Volume Graphics" by Engel et al. [S1, unofficial].

## Sources
[S1] Volume Raycasting Sampling Revisited, https://osf.io/download/u9qnz/, fetched 2026-10-29 (unofficial)
