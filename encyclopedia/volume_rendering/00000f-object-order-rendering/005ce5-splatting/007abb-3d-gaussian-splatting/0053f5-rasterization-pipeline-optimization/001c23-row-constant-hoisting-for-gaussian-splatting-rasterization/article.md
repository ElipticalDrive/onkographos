# Row-constant hoisting for Gaussian Splatting Rasterization


## Overview
Row-constant hoisting is an optimization for the inner pixel loop of a Gaussian splatting rasterizer that hoists row-constant terms outside the inner (column) loop to minimize arithmetic operations per pixel [S1, unofficial]. It sets itself apart from standard single-pixel rasterization by precomputing terms dependent only on the vertical offset ($dy$) once per row, thereby reducing the per-pixel computational cost from multiple multiplications and additions to a simpler quadratic evaluation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A projected Gaussian primitive $p$ with screen-space center $(sx, sy)$, inverse 2D covariance matrix elements $a, b, d$ (where $a = \Sigma^{-1}_{00}, b = \Sigma^{-1}_{01}, d = \Sigma^{-1}_{11}$), opacity $\alpha_{splat}$, color $C_{splat}$, and an axis-aligned bounding box $[x_0, y_0, x_1, y_1]$ [S1, unofficial].
*   **Input:** A framebuffer `fb` of width $w$, where each cell stores a tuple `(Vec3, f32)` representing accumulated color and accumulated opacity [S1, unofficial].
*   **Input:** Parameters `saturation` (max accumulated opacity) and `alpha_threshold` (min alpha for contribution) [S1, unofficial].
*   **Output:** Updated framebuffer cells within the bounding box [S1, unofficial].

**Data Structures:**
*   **Framebuffer Cell:** A tuple `(Vec3, f32)` storing the accumulated color (3 floats) and accumulated opacity (1 float) [S1, unofficial].
*   **Projected Gaussian:** Contains screen position, bounding box, inverse covariance matrix components, opacity, and color [S1, unofficial].

**Steps:**
1.  Extract the inverse covariance matrix elements $a, b, d$ from the projected Gaussian [S1, unofficial].
2.  Compute the precomputed coefficients for the quadratic power function:
    *   $dx_{coeff} = -0.5 \cdot a$
    *   $dy_{coeff} = -0.5 \cdot d$
    *   $cross_{coeff} = -b$ [S1, unofficial]
3.  Initialize loop bounds $py$ from $y_0$ to $y_1$ inclusive [S1, unofficial].
4.  For each row $py$ in the vertical range:
    a. Compute the vertical offset: $dy = py - sy$ [S1, unofficial].
    b. Precompute row-constant terms:
        *   $row_{base} = dy_{coeff} \cdot dy^2$
        *   $row_{slope} = cross_{coeff} \cdot dy$ [S1, unofficial]
        *   $row_{offset} = py \cdot w$ (for framebuffer indexing) [S1, unofficial]
    c. Iterate through each column $px$ from $x_0$ to $x_1$ inclusive:
        i. Calculate the horizontal offset: $dx = px - sx$ [S1, unofficial].
        ii. Compute the Gaussian exponent power using the hoisted coefficients:
        $$power = dx_{coeff} \cdot dx^2 + row_{slope} \cdot dx + row_{base}$$ [S1, unofficial]
        iii. If $power > 0.0$, skip this pixel (the exponential term would exceed 1 or be invalid) [S1, unofficial].
        iv. Compute the alpha contribution: $\alpha = \min(\alpha_{splat} \cdot e^{power}, 0.999)$ [S1, unofficial].
        v. If $\alpha < \alpha_{threshold}$, skip this pixel [S1, unofficial].
        vi. Check framebuffer saturation: If the cell's accumulated opacity $\ge saturation$, skip [S1, unofficial].
        vii. Perform alpha compositing:
            *   $t = 1.0 - cell.opacity$
            *   $contrib = t \cdot \alpha$
            *   $cell.color += contrib \cdot C_{splat}$ [S1, unofficial]
            *   $cell.opacity += contrib$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def composite_splat(p, fb, w, params):
    x0, y0, x1, y1 = p.bbox
    a = p.cov2d_inv[0][0]
    b = p.cov2d_inv[0][1]
    d = p.cov2d_inv[1][1]
    dx_coeff = -0.5 * a
    dy_coeff = -0.5 * d
    cross_coeff = -b
    saturation = params.saturation
    alpha_threshold = params.alpha_threshold
    opacity = p.opacity
    color = p.color
    sx = p.screen[0]
    sy = p.screen[1]

    for py in range(y0, y1 + 1):
        dy = py - sy
        row_base = dy_coeff * dy * dy
        row_slope = cross_coeff * dy
        row_offset = py * w

        for px in range(x0, x1 + 1):
            idx = row_offset + px
            cell_color, cell_opacity = fb[idx]

            if cell_opacity >= saturation:
                continue

            dx = px - sx
            power = dx_coeff * dx * dx + row_slope * dx + row_base

            if power > 0.0:
                continue

            alpha = min(opacity * math.exp(power), 0.999)

            if alpha < alpha_threshold:
                continue

            t = 1.0 - cell_opacity
            contrib = t * alpha
            fb[idx] = (cell_color + contrib * color, cell_opacity + contrib)
```

**Parameters:**
*   `saturation`: The maximum accumulated opacity value in the framebuffer cell. If reached, further splats are skipped [S1, unofficial].
*   `alpha_threshold`: The minimum alpha value for a splat to contribute. Splats with alpha below this are skipped [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If the computed `power` is positive, the exponential term would exceed 1 (or be invalid for the Gaussian model), so the splat is skipped for that pixel [S1, unofficial].
*   Alpha is clamped to 0.999 to prevent numerical issues when blending [S1, unofficial].

## Subtopics

### [RoofGS Dual-Pixel Incremental Evaluation](9827-roofgs-dual-pixel-incremental-evaluation.md)
An optimization that exploits spatial coherence between vertically adjacent pixels by assigning each thread to process two pixels, $(x, y)$ and $(x, y+1)$, allowing reuse of shared-memory attribute loads and incremental exponent calculation. It sets itself apart from standard single-pixel rasterization by halving shared-memory traffic and replacing the second pixel's full exponent evaluation with a lightweight incremental update.

### [Span Parsing](24289-span-parsing.md)
Span Parsing is a preprocessing technique in Gaussian Splatting rasterization that resolves exact Gaussian row spans using lightweight row-level computation, reducing pixel-wise evaluation to a closed-form reconstruction to avoid serializing blending. It differs from sibling methods like RoofGS Dual-Pixel Incremental Evaluation by decoupling the irregular, arithmetic-heavy span boundary solving from the regular, memory-bound pixel blending tasks, thereby enabling efficient hardware parallelism.

## Operating characteristics
*   **Time Complexity:** Reduces the per-pixel arithmetic cost in the inner loop by hoisting row-constant calculations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Minimizes arithmetic operations per pixel [S1, unofficial].
*   **Limitations:** Requires row-major traversal to effectively hoist row-constant terms [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not:** Not given in the sources [S1, unofficial].

## Background
Row-constant hoisting is an optimization technique applied to the rasterization pipeline of 3D Gaussian Splatting [S1, unofficial]. It was introduced in the context of software implementations of Gaussian Splatting, such as the `tsplat` project, to improve rendering performance by reducing computational overhead in the inner pixel loop [S1, unofficial].

## Sources
[S1] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
