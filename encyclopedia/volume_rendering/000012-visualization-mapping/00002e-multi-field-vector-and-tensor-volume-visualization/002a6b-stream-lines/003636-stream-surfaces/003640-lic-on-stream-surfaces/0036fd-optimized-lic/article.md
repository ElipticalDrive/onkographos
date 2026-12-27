# Optimized LIC

Also called: Fast LIC, LIC with Streamline Reuse, Stalling and Hege LIC

## Overview
Optimized LIC (also known as Fast LIC) is a method to accelerate the Line Integral Convolution algorithm by eliminating redundant numerical integrations and reusing convolution results for adjacent pixels along the same streamline [S1, unofficial][S2]. It solves the performance bottleneck of standard LIC, where each pixel independently computes a separate field line and convolution integral, by computing long field line segments once and incrementally updating the convolution for all pixels they traverse [S2]. Unlike standard LIC, which treats pixels independently, Optimized LIC exploits the spatial coherence of streamlines to achieve significant speedups [S1, unofficial].

## How it works
**Inputs:**
- A 2D or 3D vector field $V$ [S2].
- A random noise texture $T$ [S2].
- A convolution kernel size parameter $n$ (defining the number of sample points on either side of the center) [S2].
- A minimum hit count threshold $minNumHits$ (default 1) to control seeding density [S2].
- A maximum integration step limit $M$ [S2].

**Outputs:**
- An output image (or volume) where each pixel/voxel contains the accumulated LIC intensity [S2].
- A hit count map tracking how many field lines have passed through each pixel [S2].

**Data Structures:**
- `output_image`: Array of floating-point values, initialized to 0 [S2].
- `numHits`: Array of integers, initialized to 0, same dimensions as `output_image` [S2].

**Parameters:**
- $h_t$: Distance between sample points along the field line. Typically $h_t = 0.5 \times \text{width of a texture cell}$ [S2].
- $k$: Normalization constant for the convolution kernel. For a symmetric box filter of width $2n+1$, $k = \frac{1}{2n + 1}$ [S2].
- $M$: Maximum number of steps forward and backward from the center point. The field line length is typically larger than the convolution length [S2].

**Algorithm Steps:**
1. **Initialization:** Initialize `output_image` and `numHits` to zero [S2].
2. **Seeding:** Iterate through each pixel $p$ in the output image [S2].
   - If `numHits(p)` < $minNumHits$:
     - Let $x_0$ be the center of pixel $p$ [S2].
     - Compute the field line segment $\sigma(s)$ starting at $x_0$ using a numerical integrator (e.g., fourth-order Runge-Kutta) [S2]. The segment should be long enough to cover the required convolution range in both directions [S2].
     - Compute the initial convolution integral $I(x_0)$ at $x_0$ [S2].
3. **Initial Convolution:**
   - Sample the noise texture $T$ at evenly spaced locations $x_i$ along the field line $\sigma(s)$, where $x_i = \sigma(s_0 + i \cdot h_t)$ for $i = -n, \dots, n$ [S2].
   - Calculate $I(x_0) = k \sum_{i=-n}^{n} T(x_i)$ [S2].
   - Add $I(x_0)$ to `output_image` at the location corresponding to $x_0$ [S2].
   - Increment `numHits` at the location corresponding to $x_0$ [S2].
4. **Incremental Update:**
   - Initialize step counter $m = 1$.
   - While $m \le M$:
     - **Forward Update:** Compute the convolution at $x_{m+1}$ using the previous value $I(x_m)$:
       $$I(x_{m+1}) = I(x_m) + k [T(x_{m+1+n}) - T(x_{m-n})]$$
       Add $I(x_{m+1})$ to `output_image` at the pixel/voxel containing $x_{m+1}$ [S2]. Increment `numHits` for that pixel/voxel [S2].
     - **Backward Update:** Compute the convolution at $x_{m-1}$ using the previous value $I(x_m)$:
       $$I(x_{m-1}) = I(x_m) + k [T(x_{m-1-n}) - T(x_{m+n})]$$
       Add $I(x_{m-1})$ to `output_image` at the pixel/voxel containing $x_{m-1}$ [S2]. Increment `numHits` for that pixel/voxel [S2].
     - Increment $m$.
5. **Normalization:**
   - After processing all pixels, iterate through each pixel $p$ [S2].
   - Normalize the intensity according to `numHits(p)` [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimized_lic(vector_field, noise_texture, image_width, image_height, n, min_num_hits, max_steps, step_size):
    # Initialize output structures
    output_image = [[0.0] * image_width for _ in range(image_height)]
    num_hits = [[0] * image_width for _ in range(image_height)]
    k = 1.0 / (2 * n + 1)

    def get_pixel_coords(world_pos):
        return (int(world_pos[0]), int(world_pos[1]))

    def integrate_field_line(start_pos, num_samples, step_size):
        positions = [start_pos]
        current_pos = list(start_pos)
        for _ in range(num_samples):
            k1 = vector_field(current_pos)
            k2 = vector_field([current_pos[i] + 0.5 * step_size * k1[i] for i in range(2)])
            k3 = vector_field([current_pos[i] + 0.5 * step_size * k2[i] for i in range(2)])
            k4 = vector_field([current_pos[i] + step_size * k3[i] for i in range(2)])
            current_pos = [current_pos[i] + (step_size / 6.0) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) for i in range(2)]
            positions.append(current_pos)
        return positions

    for y in range(image_height):
        for x in range(image_width):
            if num_hits[y][x] < min_num_hits:
                x0 = [x + 0.5, y + 0.5]
                total_samples = 2 * n + 1 + 2 * max_steps
                field_line = integrate_field_line(x0, total_samples, step_size)
                
                # Initial convolution at x0 (index n)
                current_conv_center = 0.0
                for i in range(-n, n + 1):
                    current_conv_center += noise_texture(field_line[n + i])
                current_conv_center *= k
                
                coords = get_pixel_coords(x0)
                output_image[coords[1]][coords[0]] += current_conv_center
                num_hits[coords[1]][coords[0]] += 1
                
                fwd_idx = n
                bwd_idx = n
                conv_fwd = current_conv_center
                conv_bwd = current_conv_center
                
                for m in range(1, max_steps + 1):
                    # Forward Update
                    next_fwd_idx = fwd_idx + 1
                    term_fwd = noise_texture(field_line[next_fwd_idx + n]) - noise_texture(field_line[fwd_idx - n])
                    conv_fwd = conv_fwd + k * term_fwd
                    coords_fwd = get_pixel_coords(field_line[next_fwd_idx])
                    output_image[coords_fwd[1]][coords_fwd[0]] += conv_fwd
                    num_hits[coords_fwd[1]][coords_fwd[0]] += 1
                    fwd_idx = next_fwd_idx
                    
                    # Backward Update
                    next_bwd_idx = bwd_idx - 1
                    term_bwd = noise_texture(field_line[next_bwd_idx - n]) - noise_texture(field_line[bwd_idx + n])
                    conv_bwd = conv_bwd + k * term_bwd
                    coords_bwd = get_pixel_coords(field_line[next_bwd_idx])
                    output_image[coords_bwd[1]][coords_bwd[0]] += conv_bwd
                    num_hits[coords_bwd[1]][coords_bwd[0]] += 1
                    bwd_idx = next_bwd_idx

    # Normalization
    for y in range(image_height):
        for x in range(image_width):
            if num_hits[y][x] > 0:
                output_image[y][x] /= num_hits[y][x]
```

**Edge Cases and Pitfalls:**
- **Step Size:** If $h_t$ is too large, pixels along the field line may be missed, causing aliasing artifacts [S2]. A value of $h_t = 0.5 \times \text{texture cell width}$ is recommended [S2].
- **Accuracy:** Accuracy is critical, especially near vortex centers, as incorrect field lines disturb the LIC pattern [S2]. Fourth-order Runge-Kutta is preferred over Euler's method for better accuracy [S2].
- **Normalization:** Accumulated intensities for all pixels must be normalized against the number of hits at the end [S2].

## Subtopics

### [Fast-Oriented LIC (Fast-OLIC)](20049-fast-oriented-lic-fast-olic.md)
A modification of fast-LIC that uses an asymmetric filter to convey flow direction via intensity variations, solving the directionality problem of standard fast-LIC.

### [Accelerated Unsteady Flow LIC (AUFLIC)](24495-accelerated-unsteady-flow-lic-auflic.md)
An extension for unsteady flow fields that reuses pathlines during value scattering and uses adaptive step-size integration to achieve high temporal-spatial coherence and speedup.

## Operating characteristics
- **Time Complexity:** Significantly reduced compared to standard LIC [S1, unofficial][S2].
- **Memory Complexity:** Requires storage for the output image, hit count map, and field line segments [S2].
- **Performance:** Provides a "great saving in computing the LIC" [S1, unofficial]. The speedup depends on the streamline length and image resolution [S1, unofficial].
- **Strengths:** High performance due to reduced numerical integrations [S1, unofficial].
- **Limitations:** Requires careful tuning of step size to avoid aliasing [S2]. Accuracy depends on the integrator used [S2].

## Background
Optimized LIC was proposed by Stalling and Hege in 1995 [S2]. It was developed to address the computational expense of the original LIC algorithm by Cabral and Leedom (1993) [S2]. The method is based on two key observations: that streamlines pass through many pixels, and that adjacent pixels along a streamline have similar convolution integrals [S1, unofficial].

## Sources
[S1] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S2] PDF Lecture notes: Visualization I Visualization of vector fields using ..., https://www.sci.utah.edu/~pascucci/classes/2009_fall/files/lec07-notes.pdf, fetched 2026-10-27
