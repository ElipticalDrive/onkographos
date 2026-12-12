# Adaptive Sparse Ray Sampling


## Overview
Adaptive Sparse Ray Sampling is an acceleration method that exploits coherence in volumetric projections by casting a sparse grid of rays with a density of less than one ray per pixel, then adaptively increasing ray density in regions of high image complexity [S1, unofficial].

## How it works
**Inputs:** 3D volume dataset and camera parameters [S1, unofficial].
**Outputs:** Final rendered image at display resolution [S1, unofficial].

**Data Structures:**
*   **Sample Array:** A nonuniform array storing color values corresponding to specific ray origins [S1, unofficial].

**Steps:**
1.  **Initial Sparse Casting:** Cast a sparse grid of rays through the volume, with a density of less than one ray per pixel [S1, unofficial].
2.  **Complexity Measurement:** Measure local image complexity $M$ using color differences between adjacent sample points in image space [S1, unofficial].
3.  **Recursive Subdivision:** If $M$ exceeds a threshold, recursively subdivide the image space in that region to increase the number of rays cast in complex areas [S1, unofficial].
4.  **Interpolation and Resampling:** Form the final image from the resulting nonuniform array of sample colors by interpolating values for empty pixels and resampling to the display resolution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sparse_ray_sampling(volume, camera, resolution, threshold, grid_step):
    # Step 1: Cast initial sparse grid (< 1 ray per pixel)
    samples = []
    for y in range(0, resolution.height, grid_step):
        for x in range(0, resolution.width, grid_step):
            ray = camera.get_ray(x, y)
            color = volume_march(ray, volume)
            samples.append({'x': x, 'y': y, 'color': color})

    # Step 2 & 3: Recursive subdivision based on color difference
    def subdivide(region_samples, x_min, x_max, y_min, y_max):
        if len(region_samples) < 2:
            return region_samples
        # Measure complexity: max color difference between adjacent samples
        max_diff = 0.0
        for i in range(len(region_samples) - 1):
            c1 = region_samples[i]['color']
            c2 = region_samples[i+1]['color']
            diff = sum((a - b)**2 for a, b in zip(c1, c2))
            if diff > max_diff:
                max_diff = diff
        if max_diff <= threshold:
            return region_samples
        # Subdivide: split region and cast ray at midpoint
        mid_x = (x_min + x_max) / 2
        mid_y = (y_min + y_max) / 2
        ray = camera.get_ray(mid_x, mid_y)
        color = volume_march(ray, volume)
        new_sample = {'x': mid_x, 'y': mid_y, 'color': color}
        region_samples.append(new_sample)
        # Recurse on sub-regions
        left = subdivide(region_samples, x_min, mid_x, y_min, y_max)
        right = subdivide(region_samples, mid_x, x_max, y_min, y_max)
        return left + right

    samples = subdivide(samples, 0, resolution.width, 0, resolution.height)

    # Step 4: Interpolation and resampling to display resolution
    image = [[0.0, 0.0, 0.0] for _ in range(resolution.height)]
    for y in range(resolution.height):
        for x in range(resolution.width):
            color = interpolate_color(samples, x, y)
            image[y][x] = color
    return image

def volume_march(ray, volume):
    # Standard volume integration along ray [G]
    t, alpha, color = 0.0, 0.0, [0.0, 0.0, 0.0]
    while t < ray.length and alpha < 1.0:
        density = volume.sample(ray.origin + ray.direction * t)
        alpha += density * ray.step_size
        color += ray.attenuation * density * ray.step_size
        t += ray.step_size
    return color

def interpolate_color(samples, x, y):
    # Bilinear interpolation from nearest samples [G]
    best_dist = float('inf')
    best_color = [0.0, 0.0, 0.0]
    for s in samples:
        dist = (s['x'] - x)**2 + (s['y'] - y)**2
        if dist < best_dist:
            best_dist = dist
            best_color = s['color']
    return best_color
```

**Parameters:**
*   **Threshold:** The color difference threshold for subdivision. Not given in the sources.
*   **Initial Grid Step:** The spacing of the initial sparse grid. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Interpolation Artifacts:** Sparse sampling combined with interpolation may introduce visible artifacts if the initial grid is too coarse or if high-frequency details are present [G].

## Subtopics

### [Adaptive Image Supersampling](14508-adaptive-image-supersampling.md)
Adaptive Image Supersampling is an acceleration method that exploits pixel-space coherency by casting rays from a sparse subset of screen pixels and interpolating values for empty pixels, while selectively increasing ray density in regions of high image gradient or depth variance. It differs from its parent, Adaptive Sparse Ray Sampling, by explicitly defining the mechanism for handling the "empty" pixels between the sparse grid (interpolation) and the specific criterion for refinement (image gradient/depth discontinuity) rather than just general complexity.

## Operating characteristics
*   **Time Complexity:** Savings of more than two orders of magnitude over brute-force rendering methods were obtained for many datasets [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Crude images can be obtained in a few seconds, with gradually better images at intervals of a few seconds each, culminating in high-quality images in less than a minute [S1, unofficial].
*   **Strengths:** Exploits coherence in projections, particularly for data acquired from sensing devices where the acquisition process introduces considerable blurring [S1, unofficial].
*   **Limitations:** Relies on the assumption of coherence in projections [S1, unofficial].
*   **When to Use:** When rendering volumetric data with significant spatial coherence, such as medical imaging data [S1, unofficial].
*   **When Not to Use:** When the data lacks coherence [S1, unofficial].

## Background
Adaptive Sparse Ray Sampling was introduced in the context of interactive visualization of 3D medical data [S1, unofficial]. It builds on classical ray tracing methods for distributing rays nonuniformly, such as recursive subdivision of image space (Whitted 1980) and stochastic sampling (Lee 1985, Dippe 1985, Cook 1986, Kajiya 1986) [S1, unofficial]. The method extends Whitted's approach to allow sampling densities of less than one ray per pixel [S1, unofficial].

## Sources
[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
