# Row-constant hoisting for Gaussian Splatting Rasterization

Also called: row-constant optimization, inner-loop hoisting

## Overview
Row-constant hoisting is an optimization for the inner pixel loop of a Gaussian splatting rasterizer that hoists row-constant terms outside the inner (column) loop to minimize arithmetic operations per pixel [S1, unofficial]. It sets itself apart from standard single-pixel rasterization by precomputing terms dependent only on the vertical offset ($dy$) once per row, thereby reducing the per-pixel computational cost of evaluating the 2D Gaussian exponent [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: A projected Gaussian splat with screen-space bounding box $[x_0, y_0]$ to $[x_1, y_1]$, screen-space center $(s_x, s_y)$, inverse covariance matrix elements $a, b, d$ (where $a = \Sigma^{-1}_{00}$, $b = \Sigma^{-1}_{01} = \Sigma^{-1}_{10}$, $d = \Sigma^{-1}_{11}$), opacity $\alpha_{splat}$, and color $C_{splat}$.
- Input: Framebuffer `fb` of width $w$, storing accumulated color and opacity.
- Input: Parameters `saturation` (max accumulated opacity) and `alpha_threshold` (min alpha to contribute).
- Output: Updated framebuffer cells within the bounding box.

**Data structures:**
- Framebuffer cell: A tuple `(Vec3, f32)` storing the accumulated color (3 floats) and accumulated opacity (1 float) [S1, unofficial].

**Steps:**
1. Extract covariance elements $a, b, d$ from the projected Gaussian's inverse covariance matrix [S1, unofficial].
2. Compute constant coefficients for the quadratic form:
   - $dx_{coeff} = -0.5 \cdot a$
   - $dy_{coeff} = -0.5 \cdot d$
   - $cross_{coeff} = -b$ (derived from $-0.5 \cdot 2 \cdot b$) [S1, unofficial]
3. Initialize loop bounds $y$ from $y_0$ to $y_1$ inclusive.
4. For each row $p_y$ in the loop:
   - Compute vertical offset: $dy = p_y - s_y$ [S1, unofficial].
   - Precompute row-constant terms:
     - $row_{base} = dy_{coeff} \cdot dy^2$
     - $row_{slope} = cross_{coeff} \cdot dy$
     - $row_{offset} = p_y \cdot w$ (for framebuffer indexing) [S1, unofficial]
5. For each column $p_x$ in the bounding box $[x_0, x_1]$:
   - Compute framebuffer index: $idx = row_{offset} + p_x$ [S1, unofficial].
   - Check saturation: If `fb[idx].opacity` $\ge$ `saturation`, skip this pixel [S1, unofficial].
   - Compute horizontal offset: $dx = p_x - s_x$ [S1, unofficial].
   - Calculate the Gaussian exponent power using hoisted coefficients:
     $$power = dx_{coeff} \cdot dx^2 + row_{slope} \cdot dx + row_{base}$$
     where $dx_{coeff} = -0.5 \cdot a$, $row_{slope} = -b \cdot dy$, and $row_{base} = -0.5 \cdot d \cdot dy^2$ [S1, unofficial].
   - Check validity: If $power > 0.0$, skip this pixel (exponential would exceed 1 or be invalid) [S1, unofficial].
   - Compute alpha: $\alpha = (\alpha_{splat} \cdot e^{power}).\min(0.999)$ [S1, unofficial].
   - Check threshold: If $\alpha <$ `alpha_threshold`, skip this pixel [S1, unofficial].
   - Composite:
     - $t = 1.0 - fb[idx].opacity$
     - $contrib = t \cdot \alpha$
     - $fb[idx].color += contrib \cdot C_{splat}$
     - $fb[idx].opacity += contrib$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_splat(projected, fb, width, saturation, alpha_threshold):
    # Unpack projected Gaussian properties
    x0, y0, x1, y1 = projected.bbox
    sx = projected.screen.x
    sy = projected.screen.y
    a = projected.cov2d_inv[0, 0]
    b = projected.cov2d_inv[0, 1]  # Symmetric, so cov2d_inv[1, 0] == b
    d = projected.cov2d_inv[1, 1]
    opacity = projected.opacity
    color = projected.color

    # Precompute constant coefficients for the quadratic form
    dx_coeff = -0.5 * a
    dy_coeff = -0.5 * d
    cross_coeff = -b  # Equivalent to -0.5 * 2 * b

    # Iterate over rows in the bounding box
    for py in range(y0, y1 + 1):
        dy = py - sy
        # Hoist row-constant terms
        row_base = dy_coeff * dy * dy
        row_slope = cross_coeff * dy
        row_offset = py * width

        # Iterate over columns in the bounding box
        for px in range(x0, x1 + 1):
            idx = row_offset + px
            cell = fb[idx]

            # Check saturation
            if cell.opacity >= saturation:
                continue

            dx = px - sx
            # Calculate power using hoisted coefficients
            power = dx_coeff * dx * dx + row_slope * dx + row_base

            # Skip if power is positive (invalid Gaussian contribution)
            if power > 0.0:
                continue

            # Compute alpha with clamping
            alpha = min(opacity * fast_exp(power), 0.999)

            # Check alpha threshold
            if alpha < alpha_threshold:
                continue

            # Composite
            t = 1.0 - cell.opacity
            contrib = t * alpha
            cell.color += contrib * color
            cell.opacity += contrib
```

**Parameters:**
- `saturation`: The maximum accumulated opacity value in the framebuffer cell. If reached, further splats are skipped [S1, unofficial].
- `alpha_threshold`: The minimum alpha value for a splat to contribute. Splats with alpha below this are skipped [S1, unofficial].

**Edge cases and pitfalls:**
- If the computed power is positive, the exponential term would exceed 1 (or be invalid for the Gaussian model), so the splat is skipped [S1, unofficial].
- Alpha is clamped to 0.999 to prevent numerical issues when blending [S1, unofficial].

## Subtopics

### [RoofGS Dual-Pixel Incremental Evaluation](9827-roofgs-dual-pixel-incremental-evaluation.md)
An optimization that exploits spatial coherence between vertically adjacent pixels by assigning each thread to process two pixels, $(x, y)$ and $(x, y+1)$, allowing reuse of shared-memory attribute loads and incremental exponent calculation. It sets itself apart from standard single-pixel rasterization by halving shared-memory traffic and replacing the second pixel's full exponent evaluation with a lightweight incremental update.

### [Span Parsing](24289-span-parsing.md)
Span Parsing is a preprocessing technique in Gaussian Splatting rasterization that resolves exact Gaussian row spans using lightweight row-level computation, reducing pixel-wise evaluation to a closed-form reconstruction to avoid serializing blending. It differs from sibling methods like RoofGS Dual-Pixel Incremental Evaluation by decoupling the irregular, arithmetic-heavy span boundary solving from the regular, memory-bound pixel blending tasks, thereby enabling efficient hardware parallelism.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
