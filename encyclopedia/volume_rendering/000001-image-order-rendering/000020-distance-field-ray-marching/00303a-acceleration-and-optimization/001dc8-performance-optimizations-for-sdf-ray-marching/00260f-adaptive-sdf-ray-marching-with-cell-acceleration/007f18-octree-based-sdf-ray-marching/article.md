# Octree-based SDF Ray Marching

Also called: Octree SDF Rendering, SdfBox Fragment Shader

## Overview
Octree-based SDF Ray Marching is a compute-shader-driven rendering technique that visualizes Signed Distance Fields (SDFs) stored in an octree structure, including shadowing [S1, unofficial]. It navigates the octree to locate the leaf node containing the current ray position, interpolates the SDF value within that leaf, and steps along the ray by the distance field value until it hits the surface [S1, unofficial]. It sets itself apart from sibling methods by using a hierarchical octree traversal to skip empty space and adaptive step sizing based on the interpolated distance, rather than uniform grid sampling or fixed-step iterative casting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin (camera position), ray direction (derived from screen coordinates and camera heading), octree data buffer, and scene parameters (light direction, margin, limit) [S1, unofficial].
*   **Output:** Pixel color (with shadowing) and iteration count [S1, unofficial].

**Data Structures:**
The octree is stored in a structured buffer [S1, unofficial]. Each node (`Oct`) has the following layout [S1, unofficial]:
*   `int parent`: Index of the parent node.
*   `float3 lower`: Lower bound of the bounding box.
*   `float3 higher`: Higher bound of the bounding box.
*   `int empty`: Flag indicating if the node is empty.
*   `int4 childrenL`: Lower 32-bit parts of child node indices.
*   `int4 childrenH`: Upper 32-bit parts of child node indices.
*   `float4 vertsL`: First four SDF values (corners) of the box.
*   `float4 vertsH`: Last four SDF values (corners) of the box.
The `vertsL` and `vertsH` store 8 scalar SDF values packed into two `float4`s, corresponding to the 8 corners of the bounding box defined by `lower` and `higher` [S1, unofficial].

Scene parameters are stored in a constant buffer (`cbuffer B`) [S1, unofficial]:
*   `float3x3 heading`: Camera orientation matrix.
*   `float3 position`: Camera origin.
*   `float margin`: Threshold for surface hit and gradient step size.
*   `float2 screen_size`: Resolution of the output image.
*   `uint buffer_size`: Total number of octree nodes.
*   `float limit`: Squared distance limit from the origin.
*   `float3 light`: Light direction vector.

**Algorithm Steps:**

1.  **Ray Initialization:**
    Calculate the ray direction from screen coordinates [S1, unofficial]. Let $screen$ be the pixel coordinates. The direction $dir$ is computed as:
    $$ dir = \text{normalize}\left( \text{mul}\left( \begin{bmatrix} \frac{screen.x}{screen\_size.x} - 0.5 \\ \frac{screen.y}{screen\_size.y} - 0.5 \\ 0.5 \end{bmatrix}, heading \right) \right) $$
    The ray origin $pos$ is set to `inf.position` [S1, unofficial].

2.  **Initial Leaf Search:**
    Call `find(pos, data[0])` to locate the octree node containing the ray origin, starting at the root (index 0) [S1, unofficial].

3.  **Ray Marching Loop:**
    Iterate up to 100 times. The loop continues while:
    *   $pos.x^2 + pos.y^2 + pos.z^2 < inf.limit$ (ray is within bounds) [S1, unofficial].
    *   $|prox| > inf.margin$ (distance to surface is greater than margin) [S1, unofficial].

    Inside the loop:
    a.  **Update Current Node:** Call `find(pos, current)` to ensure the current node still contains the ray position [S1, unofficial]. If the previous step jumped across boundaries, the node may have changed to a sibling or parent [S1, unofficial].
    b.  **Interpolate SDF:** Calculate $prox = current.interpol(pos)$ [S1, unofficial]. This uses trilinear interpolation of the 8 corner values stored in `vertsL` and `vertsH` within the box defined by `lower` and `higher` [S1, unofficial].
    c.  **Surface Hit Check:** If $prox \le inf.margin$, the ray has hit the surface [S1, unofficial].
        i.  Calculate the gradient using finite differences with step size $inf.margin$:
            $$ grad = \begin{bmatrix} interpol(pos + (margin, 0, 0)) - interpol(pos) \\ interpol(pos + (0, margin, 0)) - interpol(pos) \\ interpol(pos + (0, 0, margin)) - interpol(pos) \end{bmatrix} $$
        ii. Compute the normal from the gradient.
        iii. Generate a grey color based on the angle between the normal and the light direction (or view direction $float3(0,0,1)$) [S1, unofficial].
    d.  **Step Forward:** If not hit, advance position:
        $$ pos = pos + dir \times prox \times (1 + inf.margin) $$
        The step size is the SDF value multiplied by a factor of $(1 + margin)$ to ensure progress and avoid stalling [S1, unofficial].

4.  **Fallback:**
    If the loop terminates without hitting the surface, return a default blue color: $input.Color + float4(0.1, 0.2, 0.4, 1)$ [S1, unofficial].

5.  **Shadow Ray Marching:**
    If a surface hit is detected:
    a.  Compute the light direction.
    b.  Check for shadow: If the angle between the light direction and the surface normal is negative, the point is in shadow [S1, unofficial].
    c.  Perform shadow ray marching: March up to 40 steps towards the light, checking for intersections with the SDF surface ($prox > dist$) or boundary conditions [S1, unofficial].
    d.  If an intersection is found during shadow marching, calculate attenuation based on distance squared and light strength, then set the output color [S1, unofficial].

6.  **Out of Bounds:**
    If the ray origin is outside the limit ($dot(pos, pos) > inf.limit$), set the output to a blue color and the iteration count [S1, unofficial].

7.  **No Hit:**
    If the loop completes without hitting an object, set the output to a default blue color: $input.Color + float4(0.1, 0.2, 0.4, 1)$ [S1, unofficial].

**Octree Traversal (`find` function):**
The `find` function locates the leaf node containing a position [S1, unofficial]:
1.  Start with `index = 0`, `c = data[0]`.
2.  Walk up parents while `!c.inside(pos) && c.parent >= 0`:
    $$ index = c.parent; c = data[index] $$
3.  While `index < inf.buffer_size` and `iterations < 12`:
    a.  Get `c = data[index]`.
    b.  If `c.childrenL.x < 0`, return `c` (leaf) [S1, unofficial].
    c.  Calculate `direction = pos - (c.lower + c.higher) / 2` [S1, unofficial].
    d.  Determine child index `p`:
        $$ p = 1 \text{ if } direction.x > 0 $$
        $$ p += 2 \text{ if } direction.y > 0 $$
        $$ p += 4 \text{ if } direction.z > 0 $$
    e.  Map `p` to child index using switch on `childrenL`/`childrenH` components [S1, unofficial].
    f.  Increment `iterations` [S1, unofficial].

**Trilinear Interpolation (`interpol` function):**
Given `pos`, `lower`, `higher`, and corner values `vertsL` and `vertsH` [S1, unofficial]:
1.  Calculate normalized position:
    $$ d = \frac{pos - lower}{higher - lower} $$
2.  Interpolate along X:
    $$ cOO = \text{lerp}(vertsL.x, vertsL.y, d.x) $$
    $$ cOI = \text{lerp}(vertsL.z, vertsL.w, d.x) $$
    $$ cIO = \text{lerp}(vertsH.x, vertsH.y, d.x) $$
    $$ cII = \text{lerp}(vertsH.z, vertsH.w, d.x) $$
3.  Interpolate along Y:
    $$ cO = \text{lerp}(cOO, cOI, d.y) $$
    $$ cI = \text{lerp}(cIO, cII, d.y) $$
4.  Interpolate along Z:
    $$ return \text{lerp}(cO, cI, d.z) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lerp(a, b, t):
    return a + (b - a) * t

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length)

def is_inside(pos, node):
    return (node['lower'][0] <= pos[0] <= node['higher'][0] and
            node['lower'][1] <= pos[1] <= node['higher'][1] and
            node['lower'][2] <= pos[2] <= node['higher'][2])

def get_child_index(node, p):
    # Map p to child index using switch on childrenL/childrenH components
    if p == 0: return node['childrenL'][0] | (node['childrenH'][0] << 16)
    if p == 1: return node['childrenL'][0] | (node['childrenH'][0] << 16)
    if p == 2: return node['childrenL'][1] | (node['childrenH'][1] << 16)
    if p == 3: return node['childrenL'][1] | (node['childrenH'][1] << 16)
    if p == 4: return node['childrenL'][2] | (node['childrenH'][2] << 16)
    if p == 5: return node['childrenL'][2] | (node['childrenH'][2] << 16)
    if p == 6: return node['childrenL'][3] | (node['childrenH'][3] << 16)
    if p == 7: return node['childrenL'][3] | (node['childrenH'][3] << 16)

def find(pos, data, buffer_size):
    index = 0
    c = data[0]
    # Walk up parents
    while not is_inside(pos, c) and c['parent'] >= 0:
        index = c['parent']
        c = data[index]
    # Walk down to leaf
    iterations = 0
    while index < buffer_size and iterations < 12:
        c = data[index]
        if c['childrenL'][0] < 0:
            return c
        direction = (pos[0] - (c['lower'][0] + c['higher'][0]) / 2.0,
                     pos[1] - (c['lower'][1] + c['higher'][1]) / 2.0,
                     pos[2] - (c['lower'][2] + c['higher'][2]) / 2.0)
        p = 0
        if direction[0] > 0: p += 1
        if direction[1] > 0: p += 2
        if direction[2] > 0: p += 4
        index = get_child_index(c, p)
        iterations += 1
    return data[0]

def interpol(pos, lower, higher, vertsL, vertsH):
    d = ((pos[0] - lower[0]) / (higher[0] - lower[0]),
         (pos[1] - lower[1]) / (higher[1] - lower[1]),
         (pos[2] - lower[2]) / (higher[2] - lower[2]))
    cOO = lerp(vertsL[0], vertsL[1], d[0])
    cOI = lerp(vertsL[2], vertsL[3], d[0])
    cIO = lerp(vertsH[0], vertsH[1], d[0])
    cII = lerp(vertsH[2], vertsH[3], d[0])
    cO = lerp(cOO, cOI, d[1])
    cI = lerp(cIO, cII, d[1])
    return lerp(cO, cI, d[2])

def octree_sdf_ray_march(screen, screen_size, heading, position, margin, limit, buffer_size, light, data):
    dir = normalize((screen[0]/screen_size[0] - 0.5, screen[1]/screen_size[1] - 0.5, 0.5))
    # Apply heading matrix (mul(float3, float3x3) in HLSL)
    dir = (dir[0]*heading[0][0] + dir[1]*heading[1][0] + dir[2]*heading[2][0],
           dir[0]*heading[0][1] + dir[1]*heading[1][1] + dir[2]*heading[2][1],
           dir[0]*heading[0][2] + dir[1]*heading[1][2] + dir[2]*heading[2][2])
    pos = position
    current = find(pos, data, buffer_size)

    for i in range(100):
        prox = interpol(pos, current['lower'], current['higher'], current['vertsL'], current['vertsH'])
        if dot(pos, pos) >= limit or abs(prox) <= margin:
            break
        current = find(pos, data, buffer_size)
        prox = interpol(pos, current['lower'], current['higher'], current['vertsL'], current['vertsH'])
        if prox <= margin:
            incX = (pos[0] + margin, pos[1], pos[2])
            incY = (pos[0], pos[1] + margin, pos[2])
            incZ = (pos[0], pos[1], pos[2] + margin)
            grad = (interpol(incX, current['lower'], current['higher'], current['vertsL'], current['vertsH']) - prox,
                    interpol(incY, current['lower'], current['higher'], current['vertsL'], current['vertsH']) - prox,
                    interpol(incZ, current['lower'], current['higher'], current['vertsL'], current['vertsH']) - prox)
            normal = normalize(grad)
            color = (0.5 + 0.5 * dot(normal, light), 0.5 + 0.5 * dot(normal, light), 0.5 + 0.5 * dot(normal, light), 1.0)
            return color, i
        pos = (pos[0] + dir[0] * prox * (1 + margin),
               pos[1] + dir[1] * prox * (1 + margin),
               pos[2] + dir[2] * prox * (1 + margin))

    # Shadow ray marching
    dist = 0.0
    for s in range(40):
        prox = interpol(pos, current['lower'], current['higher'], current['vertsL'], current['vertsH'])
        if prox > dist:
            break
        dist += prox
        pos = (pos[0] + light[0] * dist, pos[1] + light[1] * dist, pos[2] + light[2] * dist)
    return (0.1, 0.2, 0.4, 1), 100
```

**Parameters:**
*   `groupSize`: The thread group dimension size, set to 12 [S1, unofficial].
*   `textureWidth`: The width of the SDF texture, set to 8192 [S1, unofficial].
*   `inf.margin`: The threshold for considering a surface hit and the step size for gradient calculation. Typical value not specified, but used as a small epsilon [S1, unofficial].
*   `inf.limit`: The squared distance limit from the origin. The ray marching stops if $pos.x^2 + pos.y^2 + pos.z^2 \ge inf.limit$ [S1, unofficial].
*   `inf.buffer_size`: The total number of octree nodes in the data buffer. Used to bound the traversal loop [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The `find` function has a hard limit of 12 iterations for downward traversal [S1, unofficial]. If the octree depth exceeds 12, it may fail to find the correct leaf and return `data[0]` (root) [S1, unofficial].
*   Precision issues may arise if the margin is too small relative to the SDF values, causing the ray to stall or miss the surface [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the depth of the octree and the number of steps to hit the surface [S1, unofficial]. Each step involves an octree traversal ($O(depth)$) and interpolation ($O(1)$) [S1, unofficial]. The maximum iterations are capped at 100 for ray marching and 40 for shadow marching [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of octree nodes [S1, unofficial]. Each node stores a fixed amount of data (parent, bounds, children indices, 8 SDF values) [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Scales with the resolution of the output image and the complexity of the SDF scene [S1, unofficial].
*   **Strengths:** Efficiently skips empty space using the octree structure [S1, unofficial]. Adaptive step sizing allows for faster convergence to the surface [S1, unofficial].
*   **Limitations:** Limited by the maximum octree depth (12 iterations in `find`) [S1, unofficial]. Precision issues with small margins [S1, unofficial].
*   **When to use:** When rendering complex SDF scenes with large empty spaces where uniform grid sampling would be inefficient [S1, unofficial].
*   **When not to use:** When the octree depth exceeds the traversal limit or when high precision is required for very small features [S1, unofficial].

## Background
Octree-based SDF Ray Marching is implemented in the SdfBox project, which uses a compute shader to perform ray marching through an octree-based SDF to render a distance field visualization, including shadowing [S1, unofficial]. The method was developed by tau-dev and is available on GitHub [S1, unofficial].

## Sources
[S1] tau-dev/SdfBox, https://github.com/tau-dev/SdfBox, fetched 2026-11-06 (unofficial)
