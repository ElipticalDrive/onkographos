# Function-based Volume Ray Casting


## Overview
Function-based Volume Ray Casting is a direct volume rendering technique where the density or probability field is defined by a continuous mathematical function that takes 3D coordinates and returns a scalar value between 0 and 1, rather than being sampled from a 3D texture or voxel grid [S1, unofficial][S2, unofficial]. This method eliminates the need for 3D texture storage and allows for the direct evaluation of continuous data without converting it to 2D or 3D textures [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A camera ray defined by origin and direction, a continuous scalar function $f: \mathbb{R}^3 \rightarrow [0, 1]$ representing density or probability, and a distance step $\Delta$ along the ray [S1, unofficial][S2, unofficial].
*   **Output:** The accumulated color for the pixel [S1, unofficial][S2, unofficial].

**Data Structures:**
No volumetric data structures (e.g., voxel grids, octrees) are required, as the method skips particle positions and uses the function directly to avoid converting 3D data to 2D or 3D textures [S1, unofficial][S2, unofficial]. The only state maintained per ray is the accumulated color [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Ray Definition:** Define the camera ray $r(t) = \mathbf{o} + t\mathbf{d}$ and intersect it with the volume bounding box to find the entry $t_{near}$ and exit $t_{far}$ parameters [G].
2.  **Discretization:** Divide the ray segment $[t_{near}, t_{far}]$ into steps of size $\Delta t$ [G].
3.  **Evaluation Loop:** For each distance step $\Delta t$ along the ray:
    a. Calculate the 3D coordinates at the current distance from the camera origin [S1, unofficial][S2, unofficial].
    b. Evaluate the probability (density) at those coordinates using the input function [S1, unofficial][S2, unofficial].
    c. Add the calculated probability to the ray's accumulated color [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def function_based_volume_ray_casting(ray_origin, ray_direction, volume_function, t_near, t_far, step_size):
    """
    Renders a volume defined by a continuous function f(p).
    
    Args:
        ray_origin: 3D vector (o)
        ray_direction: 3D vector (d), assumed normalized
        volume_function: Callable f(p) -> float in [0, 1]
        t_near: float, entry parameter
        t_far: float, exit parameter
        step_size: float, distance delta along the ray
        
    Returns:
        accumulated_color: 3D vector
    """
    acc_color = (0.0, 0.0, 0.0)
    current_t = t_near
    while current_t < t_far:
        # Calculate coordinates at distance delta from camera
        p = ray_origin + ray_direction * current_t
        # Evaluate probability at those coordinates using the function
        probability = volume_function(p)
        # Add the probability to the ray's accumulated color
        acc_color = (acc_color[0] + probability, acc_color[1] + probability, acc_color[2] + probability)
        current_t += step_size
    return acc_color
```

**Parameters:**
*   `step_size`: The distance delta $\Delta$ along the ray. Not given in the sources.
*   `volume_function`: The specific mathematical definition. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Function Domain:** The function must be defined for all coordinates within the ray path. Not given in the sources.
*   **Precision:** Floating-point precision in coordinate calculation may affect evaluation accuracy. Not given in the sources.
*   **Performance:** Computational cost depends on the complexity of the mathematical function evaluated per sample. Not given in the sources.

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of steps. Not given in the sources.
*   **Memory Complexity:** $O(1)$ auxiliary memory, as no 3D texture storage is required [S1, unofficial][S2, unofficial].
*   **Strengths:** Eliminates the need for 3D texture storage and allows direct evaluation of continuous data [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires evaluating a mathematical function for each sample along the ray [S1, unofficial][S2, unofficial].
*   **When to use:** When the volume data is naturally defined by a mathematical formula taking 3D coordinates [S1, unofficial][S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
This technique is a direct application of ray casting principles to procedural or analytic volumes. It was discussed in the context of implementing volume ray tracing without 3D textures [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume ray tracing using three.js without textures, https://stackoverflow.com/questions/45826315/volume-ray-tracing-using-three-js-without-textures, fetched 2026-10-26 (unofficial)
[S2] 1 Volume ray tracing using three.js without textures, https://stackoverflow.com/questions/45826315/volume-ray-tracing-using-three-js-without-textures?rq=4, fetched 2026-10-27 (unofficial)
