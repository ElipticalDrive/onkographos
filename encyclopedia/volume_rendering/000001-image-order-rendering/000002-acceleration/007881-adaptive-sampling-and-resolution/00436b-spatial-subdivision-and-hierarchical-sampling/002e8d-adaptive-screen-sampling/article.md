# Adaptive Screen Sampling

Also called: Adaptive Subdivision of Screen Space, Gradient-based Adaptive Sampling, Screen-Space Adaptive Refinement

## Overview
Adaptive screen sampling is a dynamic sampling technique that reduces the average number of rays cast per pixel by evaluating color variance in a small neighborhood and refining samples only where the scene changes rapidly [S2, unofficial]. Introduced by Levoy [Levoy-1990-HRT], it adapts the sampling rate based on local color gradients, switching to a higher sampling rate in areas of high value change to replace interpolated values with exact color values from a second sampling step [S1, S3, unofficial]. It differs from constant-rate sampling by trading uniform computation for variable cost, aiming to minimize rays in homogeneous regions while preserving detail in complex areas [S2, unofficial].

## How it works
**Inputs:**
- Image resolution $(W, H)$.
- Initial ray count per pixel [S2, unofficial]. [G] Typically 1 or 2 rays.
- Neighborhood size for color comparison [S1, unofficial]. [G] Typically a 3×3 pixel window (radius 1 or 2).
- Variance threshold to decide if further sampling is required [S2, unofficial]. [G] Determined empirically based on scene complexity and desired quality.
- Maximum sampling depth or ray count limit to prevent infinite recursion [G].

**Outputs:**
- Final color buffer $C_{final}[x][y]$ for each pixel $(x, y)$ [S2, unofficial].

**Data Structures:**
- `ColorBuffer[W][H]`: Stores the accumulated color for each pixel.
- `SampleCount[W][H]`: Stores the number of rays traced for each pixel.

**Algorithm Steps:**

1. **Initial Sampling:** For each pixel $(x, y)$ in the image, cast an initial small number of rays into the scene [S2, unofficial]. Accumulate the resulting color values to form an initial estimate $C_{init}[x][y]$ [S2, unofficial].
2. **Variance Estimation:** For each pixel $(x, y)$, compute the color variance within a neighborhood of radius $r$ [S1, S2, unofficial]. Let $N(x, y)$ be the set of pixels $(x', y')$ such that $|x - x'| \le r$ and $|y - y'| \le r$ [G]. Compute the mean color $\mu$ and variance $\sigma^2$ of the initial colors in this neighborhood:
   $$
   \mu = \frac{1}{|N(x, y)|} \sum_{(x', y') \in N(x, y)} C_{init}[x'][y']
   $$
   $$
   \sigma^2 = \frac{1}{|N(x, y)|} \sum_{(x', y') \in N(x, y)} \| C_{init}[x'][y'] - \mu \|^2
   $$
   [G] The norm $\| \cdot \|$ is typically the Euclidean distance in RGB space.
3. **Decision:** If $\sigma^2 < \tau$, the region is considered homogeneous [S2, unofficial]. Terminate sampling for this pixel and store $C_{init}[x][y]$ as the final color [S2, unofficial]. If $\sigma^2 \ge \tau$, the region has high value gradients [S2, unofficial]. Proceed to Step 4.
4. **Refinement:** Cast additional rays in the pixel region to capture rapid scene changes [S2, unofficial]. The number of additional rays $N_{add}$ can be determined by the magnitude of $\sigma^2$ or fixed to a higher rate [G]. Trace rays from the pixel center and potentially jittered positions within the pixel area [G]. Accumulate these new samples with the initial samples to form a refined color $C_{refined}[x][y]$ [S2, unofficial].
5. **Handling Misses:** If rays miss the surface, missing values are interpolated [S1, S3, unofficial]. [G] Linear interpolation between the last known sample and the background color is a common approach.
6. **Iteration:** Optionally, repeat Steps 2-5 with the refined color $C_{refined}$ until the variance $\sigma^2$ falls below $\tau$ or the maximum sampling depth is reached [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_screen_sampling(width, height, neighborhood_radius, variance_threshold, max_depth):
    # Initialize buffers
    color_buffer = [[None] * height for _ in range(width)]
    sample_counts = [[0] * height for _ in range(width)]

    # Step 1: Initial Sampling
    for y in range(height):
        for x in range(width):
            # [G] Cast initial rays (e.g., 1 ray) into the scene
            initial_samples = trace_rays(x, y, count=1)
            color_buffer[x][y] = accumulate(initial_samples)
            sample_counts[x][y] = len(initial_samples)

    # Step 2-6: Adaptive Refinement
    for y in range(height):
        for x in range(width):
            depth = 1
            while depth <= max_depth:
                # Step 2: Variance Estimation
                variance = compute_variance(x, y, neighborhood_radius, color_buffer, width, height)

                # Step 3: Decision
                if variance < variance_threshold:
                    break  # Homogeneous region, stop refining

                # Step 4: Refinement
                # [G] Cast additional rays based on depth or fixed rate
                additional_samples = trace_rays(x, y, count=2 ** depth)
                new_samples = []
                for sample in additional_samples:
                    if sample.hit:
                        new_samples.append(sample.color)
                    else:
                        # Step 5: Handling Misses
                        # [G] Interpolate missing values from neighbors
                        new_samples.append(interpolate_missing(x, y, sample))

                # Accumulate refined color
                all_samples = get_samples_for_pixel(x, y) + new_samples
                color_buffer[x][y] = accumulate(all_samples)
                sample_counts[x][y] += len(new_samples)

                depth += 1

    return color_buffer

def compute_variance(x, y, radius, color_buffer, width, height):
    sum_color = [0.0, 0.0, 0.0]
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and color_buffer[nx][ny] is not None:
                sum_color += color_buffer[nx][ny]
                count += 1
    if count == 0:
        return 0.0
    mean = sum_color / count
    variance = 0.0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and color_buffer[nx][ny] is not None:
                diff = color_buffer[nx][ny] - mean
                variance += dot(diff, diff)
    return variance / count

def trace_rays(x, y, count):
    # [G] Standard ray generation: origin at camera, direction through pixel center/jitter
    pass

def accumulate(samples):
    if not samples:
        return [0.0, 0.0, 0.0]
    total = [0.0, 0.0, 0.0]
    for s in samples:
        total += s.color
    return total / len(samples)

def interpolate_missing(x, y, sample):
    # [G] Linear interpolation between last known sample and background
    pass

def get_samples_for_pixel(x, y):
    # [G] Retrieve previously cast samples for this pixel
    pass
```

**Parameters:**
- `neighborhood_radius`: Typically 1 or 2 pixels. Larger radii smooth out noise but may miss fine details [G].
- `variance_threshold`: Depends on the scene and desired quality. Higher values lead to more aggressive sampling [G].
- `max_depth`: Prevents infinite loops. Typical values are 2-4 [G].

**Edge Cases and Pitfalls:**
- **Rays Missing Surface:** Rays may occasionally miss the surface, requiring interpolation of missing values [S1, S3, unofficial].
- **Heuristic Failure:** Heuristic-based decision making often fails to produce desired visual results, especially in non-homogeneous scenes [S2, unofficial].
- **Overhead:** The computation time spent determining the sample rate can be very close to or exceed the time spent sampling at a constant rate [S2, unofficial].
- **Aliasing:** If not carefully tuned, adaptive sampling risks aliasing and quality loss in non-homogeneous regions [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Variable. In homogeneous regions, it is $O(1)$ per pixel (initial sampling only) [G]. In complex regions, it can approach $O(N)$ where $N$ is the maximum number of samples [G]. The overhead of variance computation adds a constant factor per pixel [G].
- **Memory Complexity:** $O(W \times H)$ for the color buffer and variance map [G].
- **Measured Performance:** Reduces average compute time for homogeneous scenes but may not provide significant benefits for non-homogeneous scenes due to overhead [S2, unofficial].
- **Strengths:** Efficient for scenes with large homogeneous areas [S2, unofficial].
- **Limitations:** Heuristic-based, prone to quality loss if not tuned, overhead can negate benefits [S2, unofficial].
- **When to Use:** Scenes with large uniform regions and limited computational resources [S2, unofficial].
- **When Not to Use:** Scenes with high-frequency details throughout, or when consistent quality is required regardless of scene complexity [S2, unofficial].

## Background
Adaptive screen sampling was introduced by Levoy in 1990 [Levoy-1990-HRT]. It is well known in traditional ray tracing and has been applied to volume rendering as a method to adaptively switch sampling rates based on color change in a pixel neighborhood [S1, S3, unofficial]. The technique is part of the broader family of adaptive sampling and resolution methods [1412-adaptive-sampling-and-resolution.md].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S3] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
