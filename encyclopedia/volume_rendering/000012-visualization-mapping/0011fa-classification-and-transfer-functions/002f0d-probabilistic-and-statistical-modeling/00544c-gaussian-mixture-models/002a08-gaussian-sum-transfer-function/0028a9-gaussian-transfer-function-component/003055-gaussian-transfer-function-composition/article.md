# Gaussian Transfer Function Composition

Also called: TF Blending

## Overview
Gaussian Transfer Function Composition is an interactive method for constructing multi-dimensional transfer functions by blending 2D Gaussian opacity functions with associated color definitions in a reduced-dimensional map space [S1]. It solves the problem of manually defining complex, multi-dimensional classification rules by allowing users to iteratively add Gaussian "blobs" to a transfer function canvas [S1]. What sets it apart from its siblings is its reliance on a pre-computed dimensional reduction map (such as a Kohonen map or spherical map) where the transfer function is defined as an image, rather than directly in scalar or gradient space [S1].

## How it works
The method operates on a 2D map representation of the data (e.g., a Kohonen Self-Organizing Map or a spherical map) where each pixel corresponds to a cluster of voxel signatures [S1]. The transfer function is represented as an RGBA image over this map space [S1].

**Inputs and Outputs**
*   **Input:** A 2D map of data signatures (e.g., scalar, gradient magnitude, directional second derivative mapped to RGB channels) [S1].
*   **Input:** User interaction defining Gaussian parameters (center, radius $\sigma$, height $k$, and color) [S1].
*   **Output:** A final composed RGBA transfer function image [S1].

**Data Structures**
The transfer function is stored as an image with fields for Red, Green, Blue, and Alpha channels for each pixel in the map space [S1].
*   `alpha_current`: 2D array of opacity values, initialized to 0.
*   `color_current`: 2D array of RGB color vectors, initialized to (0, 0, 0).
*   `map_coordinates`: 2D array of coordinates corresponding to the map space [S1].

**Steps**
1.  **Initialize:** Set `alpha_current` to zero and `color_current` to black (RGB 0,0,0) for all pixels in the map space [S1].
2.  **Define Gaussian:** The user specifies a new Gaussian component by clicking or dragging on the map to set the center (peak) and radius ($\sigma$) [S1]. The user also specifies a color and a height factor $k$ [S1].
3.  **Calculate Gaussian Opacity:** For each pixel in the map space, calculate the distance $d$ from the pixel to the Gaussian center [S1]. Compute the Gaussian opacity $\alpha_{Gaussian}$ using Equation 7 [S1]:
    $$ \alpha_{Gaussian} = k \times \exp\left(-\frac{d^2}{2\sigma^2}\right) $$
    where $k$ is a constant between 0 and 1, linearly mapped to the circle color (blue=0, red=1) [S1].
4.  **Calculate Gaussian Color:** Determine the color $C_{Gaussian}$ for the new Gaussian component [S1]. Three types are supported [S1]:
    *   A constant color chosen from a color picker [S1].
    *   Map coordinates directly mapped to color channels [S1].
    *   Interpolated weight vector elements of map cells mapped to color channels [S1].
5.  **Blend Opacity:** Update the current opacity $\alpha_{new}$ by blending the existing opacity with the new Gaussian opacity using Equation 5 [S1]:
    $$ \alpha_{new} = 1 - (1 - \alpha_{current}) \times (1 - \alpha_{Gaussian}) $$
6.  **Blend Color:** Update the current color $C_{new}$ by blending the existing color with the new Gaussian color using Equation 6 [S1]:
    $$ C_{new} = \frac{\alpha_{current} \times C_{current} + \alpha_{Gaussian} \times C_{Gaussian}}{\alpha_{current} + \alpha_{Gaussian}} $$
7.  **Update State:** Set `alpha_current` to $\alpha_{new}$ and `color_current` to $C_{new}$ for all pixels [S1].
8.  **Iterate:** Repeat steps 2-7 for additional Gaussian components until the desired transfer function is reached [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compose_gaussian_tf(map_width, map_height, map_data, gaussians):
    # Initialize current TF with zero opacity and black color
    alpha_current = [[0.0] * map_width for _ in range(map_height)]
    color_current = [[[0.0, 0.0, 0.0] for _ in range(map_width)] for _ in range(map_height)]

    for g in gaussians:
        center_x, center_y = g['center']
        sigma = g['sigma']
        k = g['k']
        color_type = g['color_type']
        color_value = g['color_value']

        alpha_gaussian = [[0.0] * map_width for _ in range(map_height)]
        color_gaussian = [[[0.0, 0.0, 0.0] for _ in range(map_width)] for _ in range(map_height)]

        for y in range(map_height):
            for x in range(map_width):
                # Calculate distance from pixel to Gaussian center
                d_squared = (x - center_x)**2 + (y - center_y)**2
                # Gaussian opacity
                alpha_gaussian[y][x] = k * math.exp(-d_squared / (2 * sigma**2))

                # Determine Gaussian color
                if color_type == 'constant':
                    color_gaussian[y][x] = list(color_value)
                elif color_type == 'coords':
                    # Map coordinates directly mapped to color channels
                    color_gaussian[y][x] = list(map_data[y][x])
                elif color_type == 'weights':
                    # Interpolate weight vectors of near map cells to color channels [G]
                    color_gaussian[y][x] = interpolate_weights(x, y, map_data)

        # Blend Opacity
        alpha_new = [[0.0] * map_width for _ in range(map_height)]
        for y in range(map_height):
            for x in range(map_width):
                alpha_new[y][x] = 1.0 - (1.0 - alpha_current[y][x]) * (1.0 - alpha_gaussian[y][x])

        # Blend Color
        color_new = [[[0.0, 0.0, 0.0] for _ in range(map_width)] for _ in range(map_height)]
        for y in range(map_height):
            for x in range(map_width):
                denom = alpha_current[y][x] + alpha_gaussian[y][x]
                if denom > 0:
                    color_new[y][x] = [
                        (alpha_current[y][x] * color_current[y][x][c] + alpha_gaussian[y][x] * color_gaussian[y][x][c]) / denom
                        for c in range(3)
                    ]
                else:
                    # When both opacities are zero, color remains unchanged [G]
                    color_new[y][x] = list(color_current[y][x])

        alpha_current = alpha_new
        color_current = color_new

    return alpha_current, color_current

def interpolate_weights(x, y, weight_grid):
    # Standard bilinear interpolation of weight vectors [G]
    x0, y0 = int(x), int(y)
    x1, y1 = x0 + 1, y0 + 1
    fx, fy = x - x0, y - y0
    w00 = weight_grid[y0][x0]
    w10 = weight_grid[y0][x1 % len(weight_grid[0])]
    w01 = weight_grid[y1 % len(weight_grid)][x0]
    w11 = weight_grid[y1 % len(weight_grid)][x1 % len(weight_grid[0])]
    return [
        w00[c] * (1 - fx) * (1 - fy) + w10[c] * fx * (1 - fy) +
        w01[c] * (1 - fx) * fy + w11[c] * fx * fy
        for c in range(3)
    ]
```

**Parameters**
*   $\sigma$ (sigma): Standard deviation of the Gaussian, controlling the radius of influence [S1].
*   $k$: Height factor, constant between 0 and 1, controlling the maximum opacity [S1].
*   $s$: Constant for visualization blending, empirically set to 200 [S1].

**Edge Cases and Pitfalls**
*   **Division by Zero:** In the color blending formula, if both $\alpha_{current}$ and $\alpha_{Gaussian}$ are zero, the denominator is zero [G].
*   **Precision:** Floating-point precision may affect the blending of many small Gaussian components [G].
*   **Map Boundaries:** Not given in the sources.

## Subtopics

### TF Visualization Blending
A visualization technique to display Transfer Functions by blending them with a checkerboard pattern, using a logarithmic opacity scaling to enhance visibility of low-opacity regions [S1]. It is used to inspect the transparency of the TF itself [S1]. It uses the formula $C_{out} = \alpha_{blending} \times C_{TF} + (1 - \alpha_{blending}) \times C_{checker}$ where $\alpha_{blending} = \frac{\log(1 + s \times \alpha_{TF})}{\log(1 + s)}$ and $s$ is a constant greater than one (empirically 200) [S1].

## Operating characteristics
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Interactive previewing of the effect of composition while the user explores the map [S1]. Allows for intuitive construction of complex TFs using simple geometric primitives [S1].
*   **Limitations:** The blending is additive in opacity, which may lead to saturation if many high-opacity Gaussians are used [G].
*   **When to use:** When an interactive, visual approach to TF design is preferred over parametric editing [S1].
*   **When not to use:** When high precision or analytical control over the TF is required [G].

## Background
The method was introduced in the paper "Design of Multi-dimensional Transfer Functions Using Dimensional Reduction" by [S1] in 2007. It is used in conjunction with dimensional reduction techniques like Kohonen maps or spherical maps to visualize and edit transfer functions in a reduced space [S1]. The approach allows users to define TFs by manipulating Gaussian blobs on these maps, providing an intuitive interface for exploring the relationship between data signatures and their visual properties [S1].

## Sources
[S1] Design of Multi-dimensional Transfer Functions Using Dimensional Reduction, https://doi.org/10.2312/vissym/eurovis07/131-138, fetched 2026-10-26
