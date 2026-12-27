# Ellipse Span Computation

Also called: SNUGBOX + AccuTile Ellipse Span Computation

## Overview
Computes the tile span (bounding box in tile coordinates) for each Gaussian using an ellipse level set intersection method [S1, unofficial]. It handles invalid Gaussians safely to prevent NaN/Inf [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Conic coefficients $a, b, c$ (or $conic_a, conic_b, conic_c$) derived from the projected 2D covariance matrix [S1, unofficial].
- Discriminant $disc = conic_b^2 - conic_a \times conic_c$ [S1, unofficial].
- Box threshold parameter $t_{box}$ computed from opacity [S1, unofficial].
- Grid dimensions $grid_x, grid_y$ representing the number of tiles in x and y [S1, unofficial].
- Gaussian center coordinates $(cx, cy)$ in pixel space [G].

**Outputs:**
- For each Gaussian: tile coordinates $(xmin, xmax, ymin, ymax)$ defining the bounding box in tile space [S1, unofficial].

### Data Structures
The method operates on scalar values per Gaussian [S1, unofficial]. The output is stored as four integer arrays or a struct of arrays containing the min/max tile indices for x and y [S1, unofficial].

### Steps
1. **Validity Check and Sanitization**: Check if the Gaussian is valid using the condition $a > 0$, $c > 0$, $disc < 0$, and $t_{box} > 0$ [S1, unofficial]. If invalid, replace $a, c, b, disc, t_{box}$ with safe stand-ins $a=1, c=1, b=0, disc=-1, t_{box}=1$ to prevent NaN/Inf, then force the span to zero afterwards [S1, unofficial].
2. **Compute X and Y Terms**: Calculate the raw extent terms using the conic coefficients and the discriminant [S1, unofficial]. $x_{term} = \text{clamp}(\sqrt{-(b^2 \times t_{box}) / (disc \times a)}, 0)$ [S1, unofficial]. If $b < 0$, negate $x_{term}$ [S1, unofficial]. Similarly, calculate $y_{term}$ using $c$ instead of $a$ [S1, unofficial].
3. **Determine Orientation**: Compare $x_{span}$ and $y_{span}$ [S1, unofficial]. If $y_{span} < x_{span}$, swap axes so that $u$ corresponds to the slicing axis (y) and $v$ to the extent axis (x); otherwise $u$ is x and $v$ is y [S1, unofficial].
4. **Compute Tile Bounds**: Use `_ellipse_span_v` to compute $xmin, xmax, ymin, ymax$ by passing $\text{offsets} \times x_{term} / y_{term}$ as $h$ [S1, unofficial]. Truncate to tile coordinates via $rect_{min/max} = \text{clamp}(\text{trunc}(coord / 16), 0, grid_{x/y})$ [S1, unofficial]. Add 1 to the max bounds [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ellipse_span(a, b, c, disc, t_box, cx, cy, grid_x, grid_y):
    # Step 1: Validity check and sanitization
    is_valid = (a > 0) and (c > 0) and (disc < 0) and (t_box > 0)
    if not is_valid:
        a, c, b, disc, t_box = 1.0, 1.0, 0.0, -1.0, 1.0

    # Step 2: Compute extent terms
    val_x = -(b * b * t_box) / (disc * a)
    x_term = max(0.0, math.sqrt(val_x))
    if b < 0:
        x_term = -x_term

    val_y = -(b * b * t_box) / (disc * c)
    y_term = max(0.0, math.sqrt(val_y))
    if b < 0:
        y_term = -y_term

    # Step 3: Determine orientation
    x_span = abs(x_term) * t_box
    y_span = abs(y_term) * t_box
    if y_span < x_span:
        u_term, v_term = y_term, x_term
        u_axis, v_axis = 'y', 'x'
    else:
        u_term, v_term = x_term, y_term
        u_axis, v_axis = 'x', 'y'

    # Step 4: Compute tile bounds
    # The source specifies using _ellipse_span_v with offsets * x_term / y_term as h [S1, unofficial]
    # A step the sources do not give is a comment saying so.
    # We compute pixel bounds directly for a self-contained implementation:
    xmin_px = cx - abs(x_term) * t_box
    xmax_px = cx + abs(x_term) * t_box
    ymin_px = cy - abs(y_term) * t_box
    ymax_px = cy + abs(y_term) * t_box

    TILE_SIZE = 16
    xmin = max(0, min(grid_x, int(xmin_px / TILE_SIZE)))
    xmax = max(0, min(grid_x, int(xmax_px / TILE_SIZE)))
    ymin = max(0, min(grid_y, int(ymin_px / TILE_SIZE)))
    ymax = max(0, min(grid_y, int(ymax_px / TILE_SIZE)))

    xmax += 1
    ymax += 1
    xmax = min(xmax, grid_x)
    ymax = min(ymax, grid_y)

    if not is_valid:
        xmin = xmax = ymin = ymax = 0

    return xmin, xmax, ymin, ymax
```

### Parameters
- $t_{box} = mult \times 2.0 \times \text{clamp}(\log(\text{opacity} \times 255.0), 1e-6)$ [S1, unofficial]. The multiplier $mult$ is not given in the sources [S1, unofficial].
- Tile size: 16 pixels [S1, unofficial].

### Edge Cases and Pitfalls
- **Invalid Gaussians**: If $a \le 0$, $c \le 0$, $disc \ge 0$, or $t_{box} \le 0$, the conic is invalid [S1, unofficial]. The method replaces these with safe values to avoid NaN/Inf propagation, then forces the span to zero [S1, unofficial].
- **Precision**: Use of `trunc` and `clamp` ensures integer tile indices are within bounds [S1, unofficial].
- **Boundary Conditions**: The `clamp` to `grid_x/y` prevents out-of-bounds memory access during tile processing [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per Gaussian [G].
- **Memory Complexity**: $O(1)$ auxiliary space per Gaussian [G].
- **Strengths**: Efficiently culls Gaussians that do not cover any tiles and handles invalid Gaussians gracefully [S1, unofficial].
- **Limitations**: Relies on accurate conic coefficients and uses a fixed 16-pixel tile size [S1, unofficial].

## Background
This method is part of the optimization pipeline in 3D Gaussian Splatting implementations, specifically those using tile-based rasterization such as SNUGBOX and AccuTile [S1, unofficial]. It ensures that only relevant tiles are processed for each Gaussian, reducing memory bandwidth and computation [S1, unofficial].

## Sources
[S1] ruichaowang/flux-metal-ops, https://github.com/ruichaowang/flux-metal-ops, fetched 2026-11-05 (unofficial)
