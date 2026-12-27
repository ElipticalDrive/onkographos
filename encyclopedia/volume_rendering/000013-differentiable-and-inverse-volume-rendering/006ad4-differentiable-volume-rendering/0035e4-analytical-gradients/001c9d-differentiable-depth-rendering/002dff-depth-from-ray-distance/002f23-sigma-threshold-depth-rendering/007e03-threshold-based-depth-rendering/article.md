# Threshold-based Depth Rendering
## Overview
Threshold-based Depth Rendering computes a depth value for a ray by accumulating extinction along the ray until a predefined threshold is reached, generating depth buffers for volume rendering [S1, unofficial]. It differs from standard alpha-compositing depth methods by stopping the ray march based on an accumulated opacity/extinction metric rather than the final pixel color or a fixed geometric intersection, allowing for depth estimation in semi-transparent volumes [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin ($v_{RayFrom}$), ray target/direction endpoint ($v_{RayTo}$), volume bounding cube, step size parameter ($uStepSize$), offset parameter ($uOffset$), extinction coefficient multiplier ($uExtinction$), and accumulation threshold ($uThreshold$) [S1, unofficial].
*   **Outputs:** Depth value ($oDepth$). A value of $-1.0$ indicates the ray did not intersect the volume or failed to reach the threshold [S1, unofficial].

**Data Structures:**
*   **Ray Segment:** Defined by entry point `from` and exit point `to` within the volume bounding box [S1, unofficial].
*   **Accumulator:** A scalar float tracking the accumulated extinction/opacity [S1, unofficial].
*   **Normalized Time ($t$):** A scalar float in $[0, 1]$ representing progress along the ray segment [S1, unofficial].

**Parameters:**
*   $uStepSize$: Normalized step size for ray marching (range $[0.0, 1.0]$ relative to ray length) [S1, unofficial].
*   $uOffset$: Initial offset in step units to start sampling from [S1, unofficial].
*   $uExtinction$: Extinction coefficient multiplier applied to the accumulated alpha [S1, unofficial].
*   $uThreshold$: The accumulator value at which the ray is considered to have hit the volume [S1, unofficial].

**Algorithm Steps:**
1.  **Calculate Ray Direction:** Compute the vector from origin to target:
    $$ \vec{rayDirection} = v_{RayTo} - v_{RayFrom} $$ [S1, unofficial]
2.  **Intersect with Bounding Box:** Determine the entry and exit bounds of the ray segment inside the volume bounding cube. Let $tbounds$ be a 2D vector where $tbounds.x$ is the entry parameter and $tbounds.y$ is the exit parameter.
    $$ tbounds = \max(\text{intersectCube}(v_{RayFrom}, \vec{rayDirection}), 0.0) $$ [S1, unofficial]
    *Note: If $tbounds.x \ge tbounds.y$, the ray does not intersect the volume. Output $-1.0$ and terminate [S1, unofficial].*
3.  **Compute Segment Endpoints:** Calculate the physical start (`from`) and end (`to`) points of the ray segment inside the volume using linear interpolation:
    $$ from = \text{mix}(v_{RayFrom}, v_{RayTo}, tbounds.x) $$ [S1, unofficial]
    $$ to = \text{mix}(v_{RayFrom}, v_{RayTo}, tbounds.y) $$ [S1, unofficial]
4.  **Calculate Step Length:** Compute the physical length of one marching step:
    $$ rayStepLength = \text{distance}(from, to) \times uStepSize $$ [S1, unofficial]
5.  **Initialize Loop:**
    *   Set normalized time $t = uStepSize \times uOffset$. [S1, unofficial]
    *   Set accumulator $acc = 0.0$. [S1, unofficial]
6.  **Ray Marching Loop:** Iterate while $t < 1.0$ and $acc < uThreshold$:
    *   Sample the volume at the current position:
        $$ pos = \text{mix}(from, to, t) $$ [S1, unofficial]
        $$ colorSample = \text{sampleVolume}(pos) $$ [S1, unofficial]
    *   Update the accumulator using the transmittance-weighted extinction:
        $$ acc = acc + (1.0 - acc) \times colorSample.a \times rayStepLength \times uExtinction $$ [S1, unofficial]
    *   Increment time:
        $$ t = t + uStepSize $$ [S1, unofficial]
7.  **Determine Output:**
    *   If the loop terminated because $acc < uThreshold$ (i.e., $t \ge 1.0$), the ray exited the volume without hitting the threshold. Output $oDepth = -1.0$ [S1, unofficial].
    *   Otherwise, the threshold was reached. Output the depth as the normalized position along the ray:
        $$ oDepth = \text{mix}(tbounds.x, tbounds.y, t) $$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def threshold_based_depth_rendering(vRayFrom, vRayTo, uStepSize, uOffset, uExtinction, uThreshold):
    # 1. Calculate Ray Direction
    rayDirection = [vRayTo[i] - vRayFrom[i] for i in range(3)]
    
    # 2. Intersect with Bounding Box (Standard slab method for unit cube [0,1]^3) [G]
    def intersect_cube(origin, direction):
        tmin = (0.0 - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
        tmax = (1.0 - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
        if tmin > tmax: tmin, tmax = tmax, tmin
        for i in range(1, 3):
            t1 = (0.0 - origin[i]) / direction[i] if direction[i] != 0 else float('-inf')
            t2 = (1.0 - origin[i]) / direction[i] if direction[i] != 0 else float('inf')
            if t1 > t2: t1, t2 = t2, t1
            if t1 > tmin: tmin = t1
            if t2 < tmax: tmax = t2
        return (tmin, tmax)

    t_min, t_max = intersect_cube(vRayFrom, rayDirection)
    tbounds_x = max(t_min, 0.0)
    tbounds_y = max(t_max, 0.0)
    
    # Pitfall: No intersection
    if tbounds_x >= tbounds_y:
        return -1.0
    
    # 3. Compute Segment Endpoints
    from_point = [vRayFrom[i] + (vRayTo[i] - vRayFrom[i]) * tbounds_x for i in range(3)]
    to_point = [vRayFrom[i] + (vRayTo[i] - vRayFrom[i]) * tbounds_y for i in range(3)]
    
    # 4. Calculate Step Length
    rayStepLength = sum((from_point[i] - to_point[i])**2 for i in range(3))**0.5 * uStepSize
    
    # 5. Initialize Loop
    t = uStepSize * uOffset
    accumulator = 0.0
    
    # 6. Ray Marching Loop
    while t < 1.0 and accumulator < uThreshold:
        # Sample volume at current normalized position (Standard trilinear texture lookup) [G]
        pos = [from_point[i] + (to_point[i] - from_point[i]) * t for i in range(3)]
        colorSample_a = sample_volume(pos)
        
        # Update accumulator
        accumulator = accumulator + (1.0 - accumulator) * colorSample_a * rayStepLength * uExtinction
        
        # Increment time
        t = t + uStepSize
        
    # 7. Determine Output
    if accumulator < uThreshold:
        return -1.0
    else:
        return tbounds_x + (tbounds_y - tbounds_x) * t

def sample_volume(pos):
    # Placeholder for volume texture lookup returning alpha value [G]
    return 0.5
```
## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps required to reach the threshold or exit the volume. The number of steps is determined by $1/uStepSize$ [S1, unofficial].
*   **Memory Complexity:** Constant $O(1)$ auxiliary memory, excluding the volume texture lookup [G].
*   **Strengths:** Provides a depth estimate that accounts for volume density/transparency, useful for generating depth buffers consistent with volumetric appearance [S1, unofficial].
*   **Limitations:** The depth value depends on the arbitrary choice of $uThreshold$ and $uExtinction$. It does not represent a geometric surface but rather a density-weighted depth. If the volume is too transparent, the ray may exit without hitting the threshold, resulting in no depth [S1, unofficial].
*   **When to use:** When a depth buffer is needed for semi-transparent volumes in volume rendering contexts [S1, unofficial].
*   **When not to use:** When precise geometric surface depth is required, or when the volume is highly opaque and standard alpha-compositing depth is sufficient [G].
## Background
The method is described in [S1, unofficial]. It is used to generate depth buffers that are consistent with the volumetric appearance of the scene [S1, unofficial].
## Sources
[S1] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
