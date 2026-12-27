# Shadow Ray Marching

Also called: Cloud Shadow Volume Traversal, Sunlight, Volumetric Shadow Ray Marching

## Overview
Shadow Ray Marching computes shadow attenuation by traversing a ray from a shading point towards a light source, sampling density along the path, and applying the Beer-Lambert law to determine illumination [S2, unofficial]. It differs from [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md) by explicitly traversing the volume to compute optical depth rather than relying on precomputed samples or slices [S2, unofficial]. Not given in the sources.

## How it works
**Inputs:**
*   `currentPosition`: Current 3D position in the volume [S2, unofficial].
*   `lightPosition`: 3D position of the light source [S2, unofficial].
*   `cameraPosition`: 3D position of the camera [S2, unofficial].
*   `fragmentNormal`: Normal used for visibility checks [S2, unofficial].
*   `cubeMin`, `cubeMax`: Bounding box of the volume [S2, unofficial].
*   `shadow_samples`: Number of samples per unit length for traversal [S2, unofficial].
*   `maxDensity`: Maximum density value used in attenuation calculation [S2, unofficial].
*   `DensityAtSamplePoint(p)`: Function returning density at point `p` [S2, unofficial].

**Outputs:**
*   `vec4(lightComingThrough, lightComingThrough, lightComingThrough, 1.0)` representing the shadow attenuation factor [S2, unofficial].

**Data Structures:**
*   `IntersectionWithCube(p, ray, cubeMin, cubeMax)`: Helper function returning the entry/exit point on the volume cube boundary, or `(-10000.0, -10000.0, -10000.0)` if no intersection exists [S2, unofficial].

**Steps:**

1.  **Direction Calculation:**
    Compute the ray direction towards the light:
    $$ \text{viewRay} = \text{normalize}(\text{lightPosition} - \text{currentPosition}) $$

2.  **Visibility Check:**
    If the dot product of the vector from the camera to the position and the fragment normal is positive, the point faces away from the camera or is invalid for shadowing. Return full illumination [S2, unofficial]:
    $$ \text{if } \text{dot}(\text{normalize}(\text{currentPosition} - \text{cameraPosition}), \text{fragmentNormal}) > 0.0 \implies \text{return } \text{vec4}(1.0, 1.0, 1.0, 1.0) $$

3.  **Intersection Entry:**
    Compute the entry point of the ray into the volume cube:
    $$ \text{inPoint} = \text{IntersectionWithCube}(\text{currentPosition}, \text{viewRay}, \text{cubeMin}, \text{cubeMax}) $$
    If `inPoint[0] == -10000.0`, return full illumination [S2, unofficial].

4.  **Light Occlusion Check:**
    If the distance from the current position to the entry point exceeds the distance to the light source, the intersection lies behind the light. Return full illumination [S2, unofficial]:
    $$ \text{if } \text{length}(\text{inPoint} - \text{currentPosition}) > \text{length}(\text{lightPosition} - \text{currentPosition}) \implies \text{return } \text{vec4}(1.0, 1.0, 1.0, 1.0) $$

5.  **Intersection Exit:**
    Compute the exit point of the ray from the volume cube, starting from `inPoint`:
    $$ \text{outPoint} = \text{IntersectionWithCube}(\text{inPoint}, \text{viewRay}, \text{cubeMin}, \text{cubeMax}) $$
    If `outPoint[0] == -10000.0` and `outPoint != inPoint`, return full illumination [S2, unofficial].

6.  **Segment Length Validation:**
    Calculate the length of the intersection segment:
    $$ \text{lengthofIntersection} = \text{length}(\text{outPoint} - \text{inPoint}) $$
    If `lengthofIntersection < 1.0`, return full illumination [S2, unofficial].

7.  **Sample Count Calculation:**
    Determine the number of samples to take along the segment:
    $$ \text{numSamples} = \text{shadow\_samples} \times \text{lengthofIntersection} $$
    Calculate the normalization denominator based on cube dimensions and sample density:
    $$ \text{max\_maxDensity} = (\text{length}(\text{cubeMax} - \text{cubeMin}) \times \text{shadow\_samples}) - 1 $$

8.  **Density Integration:**
    Initialize `totalDensity = 0.0`. Loop $i$ from $1$ to $\lfloor \text{numSamples} \rfloor - 1$:
    $$ \text{offset} = \frac{i}{\text{numSamples}} $$
    $$ \text{samplePoint} = (1 - \text{offset}) \times \text{inPoint} + \text{offset} \times \text{outPoint} $$
    $$ \text{sampleDensity} = \text{DensityAtSamplePoint}(\text{samplePoint}) $$
    $$ \text{totalDensity} += \text{sampleDensity} $$

9.  **Attenuation Calculation:**
    Apply the Beer-Lambert law with normalized density:
    $$ \text{lightComingThrough} = \exp\left(-0.5 \times \frac{\text{totalDensity}}{\text{max\_maxDensity}} \times \text{maxDensity}\right) $$

10. **Result:**
    Return the computed attenuation as a `vec4` with alpha $1.0$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shadow_ray_marching(currentPosition, lightPosition, cameraPosition, fragmentNormal, 
                        cubeMin, cubeMax, shadow_samples, maxDensity, 
                        DensityAtSamplePoint):
    # Step 1: Direction
    viewRay = normalize(lightPosition - currentPosition)
    
    # Step 2: Visibility Check
    if dot(normalize(currentPosition - cameraPosition), fragmentNormal) > 0.0:
        return (1.0, 1.0, 1.0, 1.0)
    
    # Step 3: Intersection Entry
    inPoint = intersection_with_cube(currentPosition, viewRay, cubeMin, cubeMax)
    if inPoint[0] == -10000.0:
        return (1.0, 1.0, 1.0, 1.0)
    
    # Step 4: Light Occlusion Check
    if length(inPoint - currentPosition) > length(lightPosition - currentPosition):
        return (1.0, 1.0, 1.0, 1.0)
    
    # Step 5: Intersection Exit
    outPoint = intersection_with_cube(inPoint, viewRay, cubeMin, cubeMax)
    if outPoint[0] == -10000.0 and outPoint != inPoint:
        return (1.0, 1.0, 1.0, 1.0)
    
    # Step 6: Segment Length Validation
    lengthofIntersection = length(outPoint - inPoint)
    if lengthofIntersection < 1.0:
        return (1.0, 1.0, 1.0, 1.0)
    
    # Step 7: Sample Count
    numSamples = shadow_samples * lengthofIntersection
    max_maxDensity = (length(cubeMax - cubeMin) * shadow_samples) - 1
    
    # Guard against division by zero [G]
    if numSamples == 0:
        return (1.0, 1.0, 1.0, 1.0)
    if max_maxDensity == 0:
        max_maxDensity = 1.0
        
    # Step 8: Density Integration
    totalDensity = 0.0
    num_samples_int = int(numSamples)
    for i in range(1, num_samples_int):
        offset = i / numSamples
        samplePoint = (1.0 - offset) * inPoint + offset * outPoint
        sampleDensity = DensityAtSamplePoint(samplePoint)
        totalDensity += sampleDensity
        
    # Step 9: Attenuation
    lightComingThrough = math.exp(-0.5 * (totalDensity / max_maxDensity) * maxDensity)
    
    # Step 10: Result
    return (lightComingThrough, lightComingThrough, lightComingThrough, 1.0)

def intersection_with_cube(origin, ray, cubeMin, cubeMax):
    """
    Computes the intersection of a ray with an axis-aligned bounding box.
    Returns the entry point or (-10000.0, -10000.0, -10000.0) if no intersection. [G]
    """
    tmin = -1e30
    tmax = 1e30
    
    for axis in range(3):
        if abs(ray[axis]) < 1e-8:
            if origin[axis] < cubeMin[axis] or origin[axis] > cubeMax[axis]:
                return (-10000.0, -10000.0, -10000.0)
        else:
            t1 = (cubeMin[axis] - origin[axis]) / ray[axis]
            t2 = (cubeMax[axis] - origin[axis]) / ray[axis]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            
    if tmax < tmin:
        return (-10000.0, -10000.0, -10000.0)
        
    return (origin[0] + ray[0] * tmin, origin[1] + ray[1] * tmin, origin[2] + ray[2] * tmin)

# Standard vector operations
def vec3(x, y, z): return (x, y, z)
def vec4(x, y, z, w): return (x, y, z, w)
def normalize(v):
    l = math.sqrt(sum(c*c for c in v))
    return tuple(c/l for c in v) if l > 0 else v
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def length(v): return math.sqrt(sum(c*c for c in v))
```

**Parameters:**
*   `shadow_samples`: Number of samples per unit length. Typical values not given in the sources.
*   `maxDensity`: Maximum density value used in attenuation calculation. Typical values not given in the sources.

**Edge Cases:**
*   **No Intersection:** Handled by returning full illumination if the ray does not intersect the volume cube [S2, unofficial].
*   **Light Behind Intersection:** If the intersection point is further from the camera than the light source, return full illumination [S2, unofficial].
*   **Short Segments:** If the intersection length is less than 1.0, return full illumination to avoid numerical instability [S2, unofficial].
*   **Precision:** The use of `-10000.0` as a sentinel value for "no intersection" assumes coordinates are within a reasonable range [G]. Implementers should ensure this sentinel does not conflict with valid coordinate values [G].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples, which is proportional to the length of the intersection segment and the `shadow_samples` parameter [S2, unofficial].
*   **Memory Complexity:** Constant, requiring only a few scalar variables for accumulation [G].
*   **Strengths:** Not given in the sources. [G]
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
Shadow Ray Marching originates from real-time volumetric rendering implementations for clouds and participating media [S1, unofficial][S2, unofficial]. History and development details are not given in the sources. [G] Usage contexts beyond real-time cloud rendering are not given in the sources. [G]

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] lighterbird/Rendering-of-Volumetric-Clouds, https://github.com/lighterbird/Rendering-of-Volumetric-Clouds, fetched 2026-10-31 (unofficial)
