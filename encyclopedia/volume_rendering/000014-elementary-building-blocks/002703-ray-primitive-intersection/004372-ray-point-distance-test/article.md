# Ray-Point Distance Test

Also called: Point Cloud Raycasting, Point Ray Intersection Testing, Point-Ray Distance Test for Selection Highlighting, PointProjection

## Overview
The Ray-Point Distance Test is a fragment shader technique that tests whether a viewing ray passes within a specified radius of up to 10 pre-selected 3D points, outputting a binary highlight color to indicate selection proximity [S1, unofficial]. It differs from general ray-primitive intersection methods by operating on a discrete, small constant number of points rather than continuous geometric primitives, and by explicitly using the ray segment endpoints to compute perpendicular distance [S1, unofficial]. It builds on [Elementary building blocks](768-elementary-building-blocks.md) [G].

## How it works
**Inputs and Outputs**
*   **Vertex Inputs**: `v_gridPosition` (vec3, normalized [0,1] grid coordinates) and `v_screenCoord` (vec2) [S1, unofficial].
*   **Uniforms**:
    *   `u_TexCoordToRayEndPoint`: sampler2D, texture mapping screen coordinates to ray endpoint positions [S1, unofficial].
    *   `u_SelectedPoints[10]`: Array of up to 10 world-space vec3 coordinates representing selected points [S1, unofficial].
    *   `u_SelectedPointsRadius_M`: Float threshold in world units defining the maximum perpendicular distance for a "hit" [S1, unofficial].
*   **Output**: `outColor` (vec4), where red `(1.0, 0.0, 0.0, 1.0)` indicates a hit and green `(0.0, 1.0, 0.0, 1.0)` indicates no hit [S1, unofficial].

**Data Structures**
The method relies on standard GLSL vector types for all geometric data [S1, unofficial]. The selected points are stored in a fixed-size array of 10 vec3s [S1, unofficial]. The ray is defined by two vec3 positions: the origin derived from vertex input and the endpoint sampled from a texture [S1, unofficial].

**Steps**
1.  **Ray Endpoint Sampling**: Sample the ray endpoint position from the `u_TexCoordToRayEndPoint` texture using the vertex screen coordinate `v_screenCoord` [S1, unofficial].
2.  **Ray Definition**: Compute the ray origin as `v_gridPosition` [S1, unofficial]. Compute the ray direction as `normalize(backface - v_gridPosition)`, where `backface` is the sampled endpoint [S1, unofficial].
3.  **Distance Calculation**: For each of the 10 selected points in `u_SelectedPoints`, compute the perpendicular distance from the point to the ray line defined by the origin and endpoint [S1, unofficial].
4.  **Hit Test**: If the computed distance for any point is less than or equal to `u_SelectedPointsRadius_M`, set a hit flag to true [S1, unofficial].
5.  **Hardcoded Check**: Additionally, evaluate the distance against a hardcoded point at `vec3(0.5)` unconditionally [S1, unofficial].
6.  **Output**: Output `vec4(1.0, 0.0, 0.0, 1.0)` if the hit flag is true, otherwise output `vec4(0.0, 1.0, 0.0, 1.0)` [S1, unofficial].
    *   *Note*: Some implementations filter by near/far clipping planes by computing the closest point on the ray to the point, then checking if the distance from the ray origin to this closest point falls within the `near` and `far` bounds [S2, unofficial].

**Formula**
The perpendicular distance $d$ from a point $\mathbf{x}_0$ to the line defined by $\mathbf{x}_1$ (ray origin) and $\mathbf{x}_2$ (ray endpoint) is calculated as [S1, unofficial]:

$$
d = \frac{\| (\mathbf{x}_0 - \mathbf{x}_1) \times (\mathbf{x}_0 - \mathbf{x}_2) \|}{\| \mathbf{x}_2 - \mathbf{x}_1 \|}
$$

Where:
*   $\mathbf{x}_0$ is the selected point coordinate [S1, unofficial].
*   $\mathbf{x}_1$ is the ray origin [S1, unofficial].
*   $\mathbf{x}_2$ is the ray endpoint [S1, unofficial].
*   $\times$ denotes the cross product [S1, unofficial].
*   $\| \cdot \|$ denotes the Euclidean norm (length) [S1, unofficial].

**Parameters**
*   `u_SelectedPointsRadius_M`: The radius threshold. Typical values are not specified, but it is a world-unit float [S1, unofficial].
*   `u_SelectedPoints[10]`: Fixed array of 10 points. The implementation assumes exactly 10 points are processed, even if fewer are logically selected [S1, unofficial].
*   `threshold`: The maximum squared distance from the ray to a point for it to be considered an intersection. Default is 0 if undefined [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Loop Unrolling**: The loop over the 10 selected points is manually unrolled into explicit logical OR checks rather than using a dynamic for-loop, likely to avoid GLSL loop unrolling limits or dynamic indexing restrictions [S1, unofficial].
*   **Hardcoded Point**: The check against `vec3(0.5)` is executed unconditionally, regardless of the number of selected points or the radius threshold [S1, unofficial].
*   **Ray Segment vs. Line**: The source labels the formula as distance to the line segment, but the implementation uses the cross-product formula which computes distance to the infinite line passing through $\mathbf{x}_1$ and $\mathbf{x}_2$ [S1, unofficial]. For strict segment distance, clamping the projection parameter is required, but the source does not implement this [G].
*   **Zero-Length Ray**: If the ray origin and endpoint coincide, the denominator becomes zero, causing division by zero [G]. The implementation must guard against this case [G].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])

def length(v):
    return math.sqrt(dot(v, v))

def ray_point_distance_test(v_gridPosition, v_screenCoord, u_TexCoordToRayEndPoint, u_SelectedPoints, u_SelectedPointsRadius_M):
    # Step 1: Sample ray endpoint
    backface = u_TexCoordToRayEndPoint[v_screenCoord]

    # Step 2: Define ray
    ray_origin = v_gridPosition
    ray_endpoint = backface
    ray_dir = sub(ray_endpoint, ray_origin)
    len_ray_dir = length(ray_dir)

    hit = False

    # Step 3 & 4: Check distance for each selected point
    # Manually unrolled into 10 explicit checks as per source implementation [S1, unofficial]
    for i in range(10):
        point = u_SelectedPoints[i]
        x0 = point
        x1 = ray_origin
        x2 = ray_endpoint

        # Guard against zero-length ray [G]
        if len_ray_dir == 0:
            dist = length(sub(x0, x1))
        else:
            dist = length(cross(sub(x0, x1), sub(x0, x2))) / len_ray_dir

        if dist <= u_SelectedPointsRadius_M:
            hit = True
            break

    # Step 5: Hardcoded check against vec3(0.5)
    hardcoded_point = (0.5, 0.5, 0.5)
    x0 = hardcoded_point
    if len_ray_dir == 0:
        dist_hardcoded = length(sub(x0, x1))
    else:
        dist_hardcoded = length(cross(sub(x0, x1), sub(x0, x2))) / len_ray_dir

    if dist_hardcoded <= u_SelectedPointsRadius_M:
        hit = True

    # Step 6: Output color
    if hit:
        return (1.0, 0.0, 0.0, 1.0)
    else:
        return (0.0, 1.0, 0.0, 1.0)
```

## Operating characteristics
*   **Time Complexity**: $O(1)$ per fragment, as the number of selected points is fixed at 10 [S1, unofficial].
*   **Memory Complexity**: $O(1)$ additional memory per fragment, as no dynamic data structures are allocated [S1, unofficial].
*   **Strengths**: Fixed iteration count of 10 points allows predictable execution time and avoids dynamic loop overhead in GLSL [S1, unofficial].
*   **Limitations**: The hardcoded point check executes unconditionally regardless of selection state; the distance formula computes distance to an infinite line rather than a segment [S1, unofficial].
*   **When to Use**: Interactive selection highlighting for a small, known set of points in a volume rendering application [S1, unofficial].

## Background
This method is designed as a fragment shader technique for selection highlighting, leveraging the parallel execution model of GPUs to test multiple points against rays generated per pixel [S1, unofficial]. It builds on the shared principles of geometric ray definitions and parallel execution [G].

## Sources
[S1] yngve-sk/Volume-Rendering-WebGL, https://github.com/yngve-sk/Volume-Rendering-WebGL, fetched 2026-10-27 (unofficial)
[S2] sparse-octree module, https://github.com/vanruesc/sparse-octree, fetched 2026-10-27 (unofficial)
