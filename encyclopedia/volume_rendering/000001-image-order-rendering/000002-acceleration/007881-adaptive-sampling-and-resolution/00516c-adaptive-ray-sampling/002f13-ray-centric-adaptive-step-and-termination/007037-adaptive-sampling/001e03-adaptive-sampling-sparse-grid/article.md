# Adaptive Sampling (Sparse Grid)
Also called: Sparse Grid Adaptive Sampling
## Overview
Adaptive Sampling (Sparse Grid) is a rendering optimization that exploits coherence in projections by casting a sparse grid of rays (less than one per pixel) and adaptively increasing the number of rays in regions of high image complexity [S1, unofficial]. It generates a sequence of successively more refined images by iteratively adding samples and resampling [S1, unofficial].
## How it works
**Inputs:** Volumetric dataset, display resolution, initial sparse grid density [G].
**Outputs:** Final rendered image; sequence of intermediate refined images [G].
**Data Structures:** Non-uniform array of sample colors storing ray intersection results [S1, unofficial].
**Steps:**
1. **Initial Sparse Casting:** Cast a sparse grid of rays through the volume, with a density of less than one ray per pixel [S1, unofficial].
2. **Interpolation:** Form an initial image from the resulting non-uniform array of sample colors by interpolating and resampling to the display resolution [S1, unofficial].
3. **Complexity Analysis:** Identify regions of high image complexity in the interpolated image [S1, unofficial].
4. **Adaptive Refinement:** Cast additional rays in the identified high-complexity regions and add the resulting colors to the sample array [S1, unofficial].
5. **Resampling:** Repeat the interpolation and resampling steps to generate a sequence of successively more refined images [S1, unofficial].
**Formulas:**
*Ray parameterization:* $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the ray origin at the camera plane, $\mathbf{d}$ is the normalized direction vector, and $t$ is the distance along the ray [G].
*Interpolation:* $I(x,y) = \frac{\sum_{i} w_i c_i}{\sum_{i} w_i}$, where $c_i$ are sample colors, $w_i = \frac{1}{\sqrt{(x-x_i)^2 + (y-y_i)^2} + \epsilon}$ are spatial weights, and $I(x,y)$ is the interpolated pixel value [G].
*Complexity metric:* $C(x,y) = \sqrt{(\frac{\partial I}{\partial x})^2 + (\frac{\partial I}{\partial y})^2}$, where $C(x,y)$ is the gradient magnitude used to flag high-complexity regions [G].
**Parameters:**
* `initial_density`: Ratio of rays to pixels. Must be $< 1$ [S1, unofficial].
* `max_iterations`: Controls the number of refinement cycles [G].
**Edge Cases:**
* **Small Polygons:** If integrated with adaptive supersampling in a hybrid ray tracer, missing small polygons occurs if the initial sampling rate is too low [S1, unofficial].
* **Blurring/Coherence:** The method is particularly effective for data acquired from sensing devices where the acquisition process induces considerable blurring, as coherence is higher [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sparse_grid_render(volume, display_res, initial_density, max_iterations):
    sample_array = []  # Stores (x, y, color) tuples
    image = [None] * (display_res[0] * display_res[1])
    sampled_set = set()
    
    # Step 1: Cast a sparse grid of rays (less than one per pixel)
    step = max(1, int(1.0 / initial_density))
    for y in range(0, display_res[1], step):
        for x in range(0, display_res[0], step):
            color = cast_ray(volume, x, y)
            sample_array.append((x, y, color))
            sampled_set.add((x, y))
    
    # Step 2: Form image from non-uniform array by interpolation and resampling
    image = resample_to_display(sample_array, display_res)
    
    # Steps 3-5: Iteratively refine
    for _ in range(max_iterations):
        # Step 3: Identify high-complexity regions in the interpolated image
        complex_regions = find_high_complexity_regions(image, display_res)
        
        # Step 4: Cast additional rays in complex regions and add to sample array
        for y, x in complex_regions:
            if (x, y) not in sampled_set:
                color = cast_ray(volume, x, y)
                sample_array.append((x, y, color))
                sampled_set.add((x, y))
        
        # Step 5: Repeat interpolation and resampling
        image = resample_to_display(sample_array, display_res)
                
    return image

def cast_ray(volume, x, y):
    # Cast ray through volume along pixel coordinates (x, y)
    # Returns accumulated radiance [G]
    o = (x, y, 0.0)
    d = (0.0, 0.0, 1.0)
    t = 0.0
    radiance = [0.0, 0.0, 0.0]
    while t < volume.depth:
        idx = (int(o[0] + t * d[0]), int(o[1] + t * d[1]), int(o[2] + t * d[2]))
        sample = volume.data[idx] if 0 <= idx[0] < volume.w and 0 <= idx[1] < volume.h and 0 <= idx[2] < volume.d else [0.0, 0.0, 0.0]
        radiance = [radiance[i] + sample[i] * 0.1 for i in range(3)]
        t += 0.1
    return radiance

def resample_to_display(samples, res):
    # Interpolate non-uniform sample colors to full display resolution
    # Fills grid using inverse-distance weighting [G]
    image = [None] * (res[0] * res[1])
    for y in range(res[1]):
        for x in range(res[0]):
            val = [0.0, 0.0, 0.0]
            weight_sum = 0.0
            for sx, sy, sc in samples:
                dist = ((x - sx)**2 + (y - sy)**2)**0.5
                if dist < 1.5:
                    w = 1.0 / (dist + 1e-6)
                    for i in range(3):
                        val[i] += sc[i] * w
                    weight_sum += w
            if weight_sum > 0:
                for i in range(3):
                    val[i] /= weight_sum
            image[y * res[0] + x] = val
    return image

def find_high_complexity_regions(image, res):
    # Identify regions with high frequency or sharp edges
    # Returns list of (x, y) coordinates requiring refinement [G]
    regions = []
    for y in range(1, res[1]-1):
        for x in range(1, res[0]-1):
            if image[y * res[0] + x] is None: continue
            dx = abs(image[y * res[0] + x + 1][0] - image[y * res[0] + x - 1][0])
            dy = abs(image[(y + 1) * res[0] + x][0] - image[(y - 1) * res[0] + x][0])
            if dx + dy > 0.1:
                regions.append((y, x))
    return regions
```
## Subtopics

### [Adaptive Point Insertion Strategy](3719-adaptive-point-insertion-strategy.md)
Optimizes point distribution in signed distance field reconstruction by prioritizing topologically critical regions. It sets itself apart from uniform sampling by using quality-driven criteria to strategically add points, directly correlating reconstruction quality with the proportion of adaptively inserted samples. Choose it when topological preservation is critical under a constrained sampling budget.

## Operating characteristics
**Time Complexity:** Grows linearly with image size, logarithmically with ray length, and linearly with depth complexity [S1, unofficial]. Adaptive termination reduces dependence on depth complexity, becoming nearly linear with image size for opaque environments [S1, unofficial].
**Memory Complexity:** Scales linearly with the number of samples stored in the array [G].
**Performance:** Achieves savings of more than two orders of magnitude over brute-force methods [S1, unofficial]. Generates crude images in a few seconds, with high-quality images in less than a minute [S1, unofficial].
**Strengths:** Exploits coherence in projections, particularly effective for data from sensing devices with acquisition-induced blurring [S1, unofficial]. Supports progressive refinement [S1, unofficial].
**Limitations:** Risk of missing small polygons if the initial sampling rate is too low, especially in hybrid ray tracers with adaptive supersampling [S1, unofficial].
## Background
Introduced by Levoy in 1988 as an optimization exploiting coherence in projections [S1, unofficial]. The method was developed to optimize ray tracing by leveraging coherence in projections, particularly for data from sensing devices [S1, unofficial]. It is well-suited for scan-conversion methods where polygons are filtered prior to ray tracing [S1, unofficial].
## Sources
[S1] DTIC ADA208085: Rendering Mixtures of Geometric and Volumetric Data, https://archive.org/details/DTIC_ADA208085, fetched 2026-10-26 (unofficial)
