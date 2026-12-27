# Adaptive Image Supersampling
Also called: Adaptive image sampling optimization, adaptive sampling with synchronization

## Overview
Adaptive Image Supersampling is an acceleration method that exploits pixel-space coherency by casting rays from a sparse subset of screen pixels and interpolating values for empty pixels, while selectively increasing ray density in regions of high image gradient or depth variance [S2, unofficial][S1]. It differs from its parent, Adaptive Sparse Ray Sampling, by explicitly defining the mechanism for handling the "empty" pixels between the sparse grid (interpolation) and the specific criterion for refinement (image gradient/depth discontinuity) rather than just general complexity [S2, unofficial][S1].

## How it works
**Inputs and Outputs:**
- Input: A volume dataset, a camera configuration, and a sparse ray grid (e.g., every other pixel) [S2, unofficial].
- Output: A rendered image with adaptive resolution [S2, unofficial][S1].

**Data Structures:**
- `ImageBuffer`: A 2D array of color/depth values corresponding to screen pixels.
- `RayGrid`: A boolean mask or coordinate list indicating which pixels have been explicitly ray-cast.

**Steps:**
1. **Sparse Ray Casting:** Cast rays only from a subset of screen pixels. A common pattern is a regular grid, such as every other pixel in both dimensions [S2, unofficial].
2. **Interpolation:** For pixels not explicitly cast ("empty pixels"), assign values by interpolating from the nearest cast pixels. This step assumes pixel-space coherency, meaning adjacent pixels with similar values can be approximated without explicit ray casting [S2, unofficial].
3. **Gradient Analysis:** Compute the local image gradient (or depth variance) for the interpolated image. Regions with significant gradients indicate edges or depth discontinuities [S1][S2, unofficial].
4. **Adaptive Refinement:** In areas where the image gradient exceeds a threshold, cast additional rays to resolve ambiguities. This effectively performs supersampling only where necessary [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Camera:
    def __init__(self, width, height, step_size=0.5):
        self.width = width
        self.height = height
        self.step_size = step_size
    def generate_ray(self, x, y):
        # Returns a ray with origin and normalized direction for pixel (x,y)
        return {'origin': (0.0, 0.0, 0.0), 'direction': (x/self.width, y/self.height, -1.0)}

class Volume:
    def __init__(self, bounds, sample_fn):
        self.bounds = bounds # (min_x, max_x, min_y, max_y, min_z, max_z)
        self.sample_fn = sample_fn
    def is_inside(self, x, y, z):
        return self.bounds[0] <= x <= self.bounds[1] and \
               self.bounds[2] <= y <= self.bounds[3] and \
               self.bounds[4] <= z <= self.bounds[5]
    def sample(self, x, y, z):
        return self.sample_fn(x, y, z)
    def color_at(self, density):
        return (density, density, density) # Placeholder for actual color mapping

def adaptive_image_supersampling(volume, camera, threshold):
    W, H = camera.width, camera.height
    image_buffer = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    sparse_stride = 2
    sparse_pixels = [(x, y) for x in range(0, W, sparse_stride) for y in range(0, H, sparse_stride)]

    # Step 1: Cast rays from a sparse subset
    for x, y in sparse_pixels:
        ray = camera.generate_ray(x, y)
        image_buffer[y][x] = cast_ray(volume, ray, camera.step_size)

    # Step 2: Interpolate empty pixels
    for y in range(H):
        for x in range(W):
            if (x, y) not in sparse_pixels:
                image_buffer[y][x] = interpolate_nearest(image_buffer, sparse_pixels, x, y)

    # Step 3 & 4: Analyze gradient and refine
    gradients = compute_image_gradients(image_buffer, W, H)
    for y in range(H):
        for x in range(W):
            if gradients[y][x] > threshold:
                additional_colors = []
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        ray = camera.generate_ray(x + dx, y + dy)
                        additional_colors.append(cast_ray(volume, ray, camera.step_size))
                image_buffer[y][x] = average_colors(additional_colors)

    return image_buffer

def cast_ray(volume, ray, step):
    color = (0.0, 0.0, 0.0)
    transmittance = 1.0
    t = 0.0
    while t < 100.0 and transmittance > 0.01: # 100.0 is a standard far-plane bound [G]
        x = ray['origin'][0] + ray['direction'][0] * t
        y = ray['origin'][1] + ray['direction'][1] * t
        z = ray['origin'][2] + ray['direction'][2] * t
        if volume.is_inside(x, y, z):
            density = volume.sample(x, y, z)
            alpha = 1.0 - math.exp(-density * step)
            c = volume.color_at(density)
            color = tuple(color[i] + transmittance * c[i] * alpha for i in range(3))
            transmittance *= (1.0 - alpha)
        t += step
    return color

def interpolate_nearest(buffer, sparse, x, y):
    best_dist = float('inf')
    best_val = (0.0, 0.0, 0.0)
    for sx, sy in sparse:
        dist = (x - sx)**2 + (y - sy)**2
        if dist < best_dist:
            best_dist = dist
            best_val = buffer[sy][sx]
    return best_val

def compute_image_gradients(buffer, W, H):
    grads = [[0.0 for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            gx = abs(buffer[y][x][0] - buffer[y][x-1][0]) if x > 0 else 0.0
            gy = abs(buffer[y][x][0] - buffer[y-1][x][0]) if y > 0 else 0.0
            grads[y][x] = math.sqrt(gx**2 + gy**2)
    return grads

def average_colors(colors):
    if not colors: return (0.0, 0.0, 0.0)
    return tuple(sum(c[i] for c in colors) / len(colors) for i in range(3))
```

**Parameters:**
- `stride`: The spacing of the initial sparse grid. Typical value: 2 (every other pixel) [S2, unofficial].
- `threshold`: The gradient magnitude above which additional rays are cast. Not given in the sources.

**Edge Cases:**
- **Uniform Regions:** If the volume is homogeneous, interpolation suffices, and no additional rays are cast, maximizing efficiency [S1][S2, unofficial].
- **Boundary Conditions:** Rays starting outside the volume bounds or directions with zero components must be handled by the camera/ray generation step to prevent out-of-bounds sampling [G].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is reduced compared to full supersampling because rays are only cast for a subset of pixels initially. The complexity depends on the fraction of pixels requiring refinement [S2, unofficial].
- Memory complexity is dominated by the image buffer and the sparse ray grid [G].

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Exploits pixel-space coherency to skip empty space and uniform regions, providing significant speedup without affecting image quality in smooth areas [S2, unofficial].
- **Limitations:** Relies on the assumption of coherency; may fail in highly textured or noisy volumes where interpolation is inaccurate [S2, unofficial].

**When to Use:**
- Use when the volume has large homogeneous regions or smooth gradients [S2, unofficial].
- Use when computational resources are limited and a trade-off between quality and speed is acceptable [S2, unofficial].

**When Not to Use:**
- Avoid for volumes with high-frequency noise or complex, non-coherent structures where interpolation is inaccurate [S2, unofficial].

## Background
Adaptive image supersampling was originally developed for traditional ray-tracing and later adapted to volume rendering [S2, unofficial]. It extends the concept of supersampling, which casts multiple rays per pixel to approximate integrals, by varying the number of rays based on local depth variance or image gradient [S1]. This approach balances quality and efficiency by allocating more samples to regions with significant depth discontinuities (edges) and fewer in uniform areas [S1].

## Sources
[S1] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
