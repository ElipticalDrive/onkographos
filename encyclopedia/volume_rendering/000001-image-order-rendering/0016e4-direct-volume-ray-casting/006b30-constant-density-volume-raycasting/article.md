# Constant Density Volume Raycasting

Also called: Cube Raycaster (Constant Density)

## Overview
Constant Density Volume Raycasting is a simplified direct volume rendering method that assumes a uniform density field (value 1) within a defined spatial extent, rendering it as a solid object with additive color accumulation [S1, unofficial]. It differs from standard direct volume ray casting by replacing scalar volume lookup and transfer functions with a binary inside/outside test and a fixed color contribution, using saturation-based early termination rather than opacity-based alpha compositing [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: Camera position $\mathbf{o}$, ray direction $\mathbf{d}$, ray segment bounds $[t_{near}, t_{far}]$ (or sphere intersection parameters), and a spatial extent definition (e.g., bounding box or sphere) [S1, unofficial].
- **Output**: Final pixel color $\mathbf{C}_{out}$ (RGB) [S1, unofficial].

**Data Structures**
- **Ray**: Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- **State**: Accumulated color $\mathbf{C}_{acc} = (0, 0, 0)$, boolean flag `isSaturated` [S1, unofficial].
- **Parameters**: `stepSize` (distance between samples), `saturationThreshold` (default $1.0$) [S1, unofficial].

**Steps**
1.  **Initialization**: Set $\mathbf{C}_{acc} = (0, 0, 0)$ and `isSaturated` = false [S1, unofficial]. Determine the starting parameter $t_{start}$ for the ray [S1, unofficial]. If the camera is inside the volume (e.g., a sphere) and the intersection logic yields $t_1 > 0$ but $t_0 \le 0$, set $t_{start} = 0$ to avoid starting inside the geometry incorrectly [S1, unofficial]. Otherwise, use the standard entry point $t_{near}$ [G].
2.  **Raymarching Loop**: Iterate while $t < t_{far}$ and `!isSaturated` [S1, unofficial]:
    a.  Update current position: $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S1, unofficial].
    b.  Increment $t \leftarrow t + \text{stepSize}$ [S1, unofficial].
    c.  **Inside Test**: Check if $\mathbf{p}$ is inside the defined extent [S1, unofficial].
    d.  **Color Contribution**: If inside, compute color contribution $\mathbf{c}$ [S1, unofficial]. The density function returns $1$ [S1, unofficial]. The color function maps this to a fixed color, typically white $\mathbf{c} = (0.01, 0.01, 0.01)$ [S1, unofficial]. If outside, $\mathbf{c} = (0, 0, 0)$ [S1, unofficial].
    e.  **Accumulation**: Add to accumulator: $\mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + \mathbf{c}$ [S1, unofficial].
    f.  **Saturation Check**: If any channel of $\mathbf{C}_{acc}$ exceeds `saturationThreshold` ($1.0$), set `isSaturated` = true [S1, unofficial].
3.  **Termination**: If `isSaturated` becomes true, break the loop [S1, unofficial].
4.  **Output**: Return $\mathbf{C}_{acc}$ [S1, unofficial]. Note that normalization is typically not applied in this variant [S1, unofficial].

**Formulas**
- Ray position update: $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S1, unofficial].
- Saturation condition: $\text{isSaturated} \leftarrow (\mathbf{C}_{acc}.r > 1.0 \lor \mathbf{C}_{acc}.g > 1.0 \lor \mathbf{C}_{acc}.b > 1.0)$ [S1, unofficial].

**Parameters**
- `saturationThreshold`: Float, default $1.0$. The value at which raymarching terminates [S1, unofficial].
- `stepSize`: Distance between samples. Not explicitly defined in sources, but required for implementation [G].
- `extent_center` / `extent_radius`: Defines the spatial extent (e.g., sphere) for the inside test [G].

**Edge Cases and Pitfalls**
- **Camera Inside Volume**: If the camera is inside the volume (e.g., a sphere) and the intersection logic yields $t_0 \le 0$ and $t_1 > 0$, the raymarch must start at $t=0$ rather than $t_0$ to avoid incorrect geometry handling [S1, unofficial].
- **No Alpha Compositing**: Unlike standard volume rendering, this method does not compute opacity $\alpha$ or use front-to-back alpha blending. It uses simple additive color accumulation, which can lead to over-brightening if not clamped or terminated via saturation [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def constant_density_raycast(cam_pos, ray_dir, t_near, t_far, step_size, extent_center, extent_radius):
    """
    Renders a constant density volume using additive accumulation and saturation termination.
    """
    final_color = [0.0, 0.0, 0.0]
    is_saturated = False
    t_current = t_near

    # Handle camera inside volume edge case [S1, unofficial]
    if t_current < 0.0:
        t_current = 0.0

    while t_current < t_far and not is_saturated:
        # Update current position [S1, unofficial]
        location = [
            cam_pos[0] + t_current * ray_dir[0],
            cam_pos[1] + t_current * ray_dir[1],
            cam_pos[2] + t_current * ray_dir[2]
        ]
        # Increment t [S1, unofficial]
        t_current += step_size

        # Inside Test: check if location is inside the defined extent [G]
        dx = location[0] - extent_center[0]
        dy = location[1] - extent_center[1]
        dz = location[2] - extent_center[2]
        if dx*dx + dy*dy + dz*dz <= extent_radius*extent_radius:
            # Constant density function returns 1 [S1, unofficial]
            density = 1.0
            # Color function: density > 0 yields white with small step contribution [S1, unofficial]
            color_step = [0.01, 0.01, 0.01]

            # Additive accumulation [S1, unofficial]
            final_color[0] += color_step[0]
            final_color[1] += color_step[1]
            final_color[2] += color_step[2]

            # Saturation check [S1, unofficial]
            if (final_color[0] > 1.0 or
                final_color[1] > 1.0 or
                final_color[2] > 1.0):
                is_saturated = True

    return final_color
```

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of steps along the ray [G]. Early termination via saturation can reduce the average number of steps significantly for opaque objects [S1, unofficial].
- **Memory Complexity**: $O(1)$ per ray, as no volume texture or transfer function data is stored/accessed [G].
- **Strengths**: Extremely fast due to lack of texture lookups, interpolation, and complex transfer functions [G]. Ideal for simple geometric primitives or debugging [G].
- **Limitations**: Cannot represent internal structure, varying material properties, or transparency gradients [G]. Visual output is limited to solid-colored shapes with additive brightness [S1, unofficial].
- **When to use**: Simple geometric visualization, performance-critical applications where only the presence of matter matters, or as a baseline for testing ray traversal logic [G].
- **When not to use**: Scientific visualization requiring data-driven color mapping, translucent materials, or detailed internal structure [G].

## Background
This method is implemented in the `CubeRaycaster` class within the open-source project `VolumetricRayCasting-GL` by Balázs Banto [S1, unofficial]. It serves as a simplified variant of direct volume raycasting, stripping away the scalar field sampling and transfer function stages to focus on basic ray-extent intersection and color accumulation [S1, unofficial].

## Sources
[S1] balazsbanto/VolumetricRayCasting-GL, https://github.com/balazsbanto/VolumetricRayCasting-GL, fetched 2026-10-26 (unofficial)
