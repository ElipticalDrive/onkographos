# Ray-driven splatting with summed area footprint tables

Also called: Pyramid integral with summed area table, Ray-driven splatting with SAT

## Overview
This method handles perspective projection in ray-driven splatting by maintaining a constant sampling rate in voxel space, preventing small distant features from being missed due to diverging rays [S1]. Unlike standard raycasting, which point-samples voxel space with small interpolation kernels, this technique uses wider interpolation kernels and continuous ray-sampling to ensure all objects contribute to the image [S1]. It sets itself apart from sibling splatting methods by explicitly modeling the perspective pyramid of each pixel and using Summed Area Tables (SAT) to compute the exact footprint of the voxel basis functions within that pyramid, effectively implementing a 0th-degree lowpass filter [S1].

## How it works
Inputs and outputs are not explicitly listed in the sources, but the method takes volume data, camera parameters, and pixel definitions, and outputs accumulated color and opacity for the pixel [G].

**Data Structures:**
*   **Summed Area Footprint Table (SAT):** A precomputed table where each entry stores the integral of the voxel basis function over a rectangular region [G].
*   **Footprint Polygon:** The intersection of the pixel viewing pyramid and the voxel basis function support in space [S1].

**Steps:**
1.  **Define the Pixel Viewing Pyramid:** The pyramid is bounded by four planes [S1]. Each plane is bounded by one pixel edge on the image plane and the two viewing rays emanating from the pixel vertices on either side of that edge [S1].
2.  **Compute Plane Equations:** For each plane, take the cross product of one of the pixel vertex rays and the pixel edge vector to obtain the plane equation [S1].
3.  **Check Viewing Direction:** Compute the angle between the ray pyramid center ray and the major viewing axis [S1]. Flip the viewing direction as soon as this angle exceeds 45 degrees to minimize the deviation from 90 degrees in plane normals [S1].
4.  **Intersect Planes with Footprint:** Intersect each of the four plane pairs with the footprint polygon in space to yield an index point into the footprint table [S1]. Intersecting each of the four plane pairs with the footprint table yields four table indexes [S1].
5.  **Compute Weight:** Retrieve the SAT values for the four areas and compute the weight using the inclusion-exclusion principle:
    $$ \text{weight} = \frac{SAT[S_1] - SAT[S_2] - SAT[S_3] + SAT[S_4]}{\text{Area}(S_1) - \text{Area}(S_2) - \text{Area}(S_3) + \text{Area}(S_4)} $$
    where $SAT[S_i]$ is the value from the summed area table for area $S_i$, and $\text{Area}(S_i)$ is the geometric area of that segment [S1].
6.  **Accumulate:** Use the computed weight to accumulate the voxel's contribution to the pixel's color and opacity [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def cross(v1, v2):
    return (v1[1]*v2[2] - v1[2]*v2[1],
            v1[2]*v2[0] - v1[0]*v2[2],
            v1[0]*v2[1] - v1[1]*v2[0])

def normalize(v):
    l = math.sqrt(dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l)

def ray_driven_splatting_sat(pixel_corners, eye_pos, sat_table, major_axis):
    # 1. Define the pixel viewing pyramid bounded by four planes [S1]
    rays = []
    for p in pixel_corners:
        dir_vec = (p[0]-eye_pos[0], p[1]-eye_pos[1], p[2]-eye_pos[2])
        rays.append(normalize(dir_vec))

    # 2. Compute plane equations by taking the cross product of one pixel vertex ray and the pixel edge vector [S1]
    planes = []
    for i in range(4):
        p1 = pixel_corners[i]
        p2 = pixel_corners[(i + 1) % 4]
        edge = (p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2])
        n = cross(edge, rays[i])
        planes.append((n, p1))

    # 3. Check viewing direction: flip if angle between center ray and major viewing axis exceeds 45 degrees [S1]
    center_ray = normalize((rays[0][0]+rays[1][0]+rays[2][0]+rays[3][0],
                            rays[0][1]+rays[1][1]+rays[2][1]+rays[3][1],
                            rays[0][2]+rays[1][2]+rays[2][2]+rays[3][2]))
    cos_theta = max(-1.0, min(1.0, dot(center_ray, normalize(major_axis))))
    if math.acos(cos_theta) > math.radians(45):
        # Flip viewing direction to minimize deviation from 90 degrees in plane normals [S1]
        pass # Implementation-specific camera flip logic [G]

    # 4. Intersect each of the four plane pairs with the footprint polygon in space to yield four table indexes [S1]
    # The exact intersection algorithm is not provided in the sources [Comment]
    indexes = [0, 0, 0, 0]

    # 5. Compute weight using the SAT formula [S1]
    S1_val = sat_table[indexes[0]]
    S2_val = sat_table[indexes[1]]
    S3_val = sat_table[indexes[2]]
    S4_val = sat_table[indexes[3]]

    # Geometric areas of the segments are required but exact calculation method not provided in sources [Comment]
    A1, A2, A3, A4 = 1.0, 1.0, 1.0, 1.0

    numerator = S1_val - S2_val - S3_val + S4_val
    denominator = A1 - A2 - A3 + A4

    if denominator == 0:
        return 0.0
    return numerator / denominator
```

**Edge Cases and Pitfalls:**
*   **Non-orthogonal Normals:** For most pyramid orientations, one or more plane pairs have non-orthogonal normals [S1]. This causes the intersection with the footprint table to fail as two perpendicular lines, violating the SAT index condition [S1].
*   **Aliasing:** Despite the method, aliasing effects persist due to the progressively coarser sampling rate as rays diverge [S1]. Objects may still be missed or appear very faintly, causing flicker in animation or incorrect X-ray projections [S1].
*   **Voxel-Driven Approximation:** If used in voxel-driven splatting, a pixel maps to a non-rectangular four-sided polygon in the footprint table, which must be approximated by a rectangle, introducing additional errors [S1].

## Operating characteristics
Not given in the sources. The method requires tracing the pyramid and intersecting it with the footprint, which is more expensive than simple point-sampling raycasting but allows for larger kernels [S1]. The SAT lookup is $O(1)$ after the intersection calculation [G]. Strengths include detecting small objects that would be missed by raycasting and providing continuous ray-sampling [S1]. Limitations include slight inaccuracies due to non-orthogonal plane intersections and persistent aliasing [S1]. When to use it is not explicitly stated, but it is appropriate when perspective correctness and detection of small distant features are critical [G].

## Background
This technique was introduced to address the limitations of traditional raycasting in perspective volume rendering [S1]. Traditional raycasting uses small interpolation kernels and point-samples voxel space, making it prone to missing small distant objects [S1]. The method draws inspiration from anti-aliasing techniques in texture mapping, specifically summed area tables [S1]. It is equivalent to voxel-driven splatting in terms of image output [S1].

## Sources
[S1] Fast perspective volume rendering with splatting by utilizing a ray-driven approach, https://doi.org/10.5555/244979.245004, fetched 2026-11-01
