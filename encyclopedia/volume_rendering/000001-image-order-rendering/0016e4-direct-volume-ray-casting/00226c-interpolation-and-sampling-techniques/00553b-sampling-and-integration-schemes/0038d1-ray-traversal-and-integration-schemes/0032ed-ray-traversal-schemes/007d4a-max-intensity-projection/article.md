# Max Intensity Projection

Also called: MIP, Max Projection, Ray Casting onto fullscreen quad, Ray Casting onto surface of cube, Single-Pass Ray Casting with Max Intensity Projection

## Overview
Max Intensity Projection (MIP) is a single-pass volume rendering technique that casts rays from a camera through a 3D texture, sampling the scalar field (red channel) and outputting the maximum value encountered along the ray, mapped to a 2D color map [S1, unofficial]. It differs from standard alpha blending volume rendering by discarding all intermediate opacity and color accumulation, retaining only the highest scalar value per ray [S1, unofficial]. It supports both surface-of-cube and fullscreen quad rendering targets [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D texture `tex` containing scalar values (typically in the red channel), a 2D color map `colorMap`, camera matrices `iV` (view) and `iP` (projection), an axis-aligned bounding box (AABB) defined by `aabb[0]` and `aabb[1]`, and a uniform `depthSampleCount`.
*   **Output:** A 2D color value for each pixel.

**Data Structures:**
*   **Ray Struct:**
    ```glsl
    struct Ray {
        vec3 origin;
        vec3 direction;
        vec3 inv_direction;
        int sign[3];
    };
    ```
    *   `inv_direction`: Component-wise reciprocal of `direction` ($1.0 / \text{direction}$).
    *   `sign[i]`: $1$ if `inv_direction[i] < 0.0`, else $0$.

**Parameters:**
*   `depthSampleCount`: Uniform integer controlling base sample density. Typical usage: multiplied by ray length to determine total samples [S1, unofficial].
*   `zScale`: Uniform float scaling the Z-dimension of the AABB bounds. Default AABB is $[-1, 1]$ in X/Y and $[-zScale, zScale]$ in Z [S1, unofficial].

**Steps:**
1.  **Create Camera Ray:**
    *   Origin: $\text{origin} = (iV \cdot \text{vec4}(0,0,0,1)).xyz$ [S1, unofficial].
    *   Direction: Derived from UV coordinates $(u, v)$. Compute $\text{dir}_{raw} = (iP \cdot \text{vec4}(u, v, 0, 1)).xyz$, transform by $iV$, and normalize [S1, unofficial].
    *   Construct `Ray` struct using `makeRay(origin, direction)` [S1, unofficial].

2.  **Ray-AABB Intersection:**
    *   Define AABB bounds. If not provided, default to $[-1, 1]$ in X/Y and $[-zScale, zScale]$ in Z [S1, unofficial].
    *   Compute intersection parameters $t_{min}$ and $t_{max}$ using the slab method [S1, unofficial].
    *   If $t_{min} > t_{max}$, discard the pixel [S1, unofficial].

3.  **Compute Sample Parameters:**
    *   Calculate entry and exit points in world space:
        $$ \text{start} = \text{origin} + t_{min} \cdot \text{direction} $$
        $$ \text{end} = \text{origin} + t_{max} \cdot \text{direction} $$
    *   Convert to texture coordinates $[0, 1]$:
        $$ \text{start}_{tex} = \frac{\text{start} - \text{aabb}[0]}{\text{aabb}[1] - \text{aabb}[0]} $$
        $$ \text{end}_{tex} = \frac{\text{end} - \text{aabb}[0]}{\text{aabb}[1] - \text{aabb}[0]} $$
    *   Calculate ray length within the volume: $len = \|\text{end} - \text{start}\|$ [S1, unofficial].
    *   Determine sample count: $N = \lfloor \text{depthSampleCount} \cdot len \rfloor$ [S1, unofficial].
    *   Calculate increment vector: $\text{increment} = \frac{\text{end} - \text{start}}{N}$, then normalized [S1, unofficial].

4.  **Ray Traversal and Max Intensity Projection:**
    *   Initialize `max_intensity = 0.0` and `pos = start_{tex}` [S1, unofficial].
    *   Loop for $count = 0$ to $N-1$:
        *   Sample texture: $val = \text{texture}(\text{tex}, \text{pos}).r$ [S1, unofficial].
        *   Update maximum: $\text{max\_intensity} = \max(\text{max\_intensity}, val)$ [S1, unofficial].
        *   **Early Termination:** If $\text{max\_intensity} \ge 0.99$, break loop. This assumes the scalar field is normalized to $[0, 1]$ and $0.99$ is sufficiently opaque [S1, unofficial].
        *   Advance position: $\text{pos} = \text{start}_{tex} + \frac{count}{N} (\text{end}_{tex} - \text{start}_{tex})$ [S1, unofficial].

5.  **Color Mapping:**
    *   Map the final maximum intensity to color: $\text{color} = \text{texture}(\text{colorMap}, \text{vec2}(\text{max\_intensity}, 0.0))$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def max_intensity_projection(origin, direction, aabb_min, aabb_max, depth_sample_count, color_map_sampler, volume_sampler):
    # 1. Create Ray
    inv_direction = vec3(1.0) / direction
    sign = [1 if inv_direction[i] < 0.0 else 0 for i in range(3)]
    ray = Ray(origin, direction, inv_direction, sign)
    
    # 2. Intersect AABB (Slab method)
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < aabb_min[i] or origin[i] > aabb_max[i]:
                return None # Parallel ray outside volume
        else:
            t1 = (aabb_min[i] - origin[i]) / direction[i]
            t2 = (aabb_max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
            
    if t_min > t_max:
        return None # Discard
    
    # 3. Compute Sample Parameters
    start_world = origin + t_min * direction
    end_world = origin + t_max * direction
    
    # Convert to texture coordinates [0, 1]
    range_vec = aabb_max - aabb_min
    start_tex = (start_world - aabb_min) / range_vec
    end_tex = (end_world - aabb_min) / range_vec
    
    length = distance(end_world, start_world)
    sample_count = int(depth_sample_count * length)
    
    if sample_count == 0:
        return vec4(0.0)
        
    # Increment calculated per evidence, then normalized
    increment = (end_world - start_world) / sample_count
    increment = normalize(increment)
    
    # 4. Ray Traversal
    max_intensity = 0.0
    pos = start_tex
    
    for count in range(sample_count):
        # Step using linear interpolation to stay within [0,1] texture space
        t = float(count) / float(sample_count)
        pos = mix(start_tex, end_tex, t)
        
        # Sample scalar field (red channel)
        val = volume_sampler(pos).r
        
        # Update max
        if val > max_intensity:
            max_intensity = val
            
        # Early termination
        if max_intensity >= 0.99:
            break
            
    # 5. Color Mapping
    color = color_map_sampler(vec2(max_intensity, 0.0))
    return color
```

**Edge Cases and Pitfalls:**
*   **Precision:** Ray direction normalization and inverse direction calculation must handle near-zero components carefully to avoid division by zero [S1, unofficial].
*   **Boundaries:** The AABB intersection must correctly handle rays that do not intersect the volume [S1, unofficial].
*   **Normalization:** The early termination threshold of $0.99$ assumes the input scalar field is normalized to $[0, 1]$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray. $N$ scales with ray length and `depthSampleCount` [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per pixel, plus storage for the 3D texture and color map [S1, unofficial].
*   **Strengths:** Simple, fast, single-pass implementation. Effective for highlighting high-intensity structures (e.g., bones in CT scans) [S1, unofficial].
*   **Limitations:** Discards depth and opacity information. Low-intensity structures may be occluded by high-intensity ones along the same ray [S1, unofficial].
*   **When to use:** When the goal is to visualize the highest density or intensity structures in a volume, such as in medical imaging for bone visualization [S1, unofficial].

## Background
Max Intensity Projection is a standard technique in volume rendering, particularly in medical imaging. It is often implemented as a single-pass shader on the GPU for real-time performance [S1, unofficial]. The method is inspired by earlier ray casting implementations, such as those found in Java-based volume rendering libraries [S1, unofficial].

## Sources
[S1] mahdilamb/VolumeRendering, https://github.com/mahdilamb/VolumeRendering, fetched 2026-11-02 (unofficial)
