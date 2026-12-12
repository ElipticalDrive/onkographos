# Row-constant hoisting for Gaussian Splatting Rasterization

Also called: Row-constant optimization, Quadratic expansion hoisting

## Overview
Row-constant hoisting is an optimization for the inner pixel loop of a Gaussian splatting rasterizer that hoists row-constant terms outside the inner (column) loop to minimize arithmetic operations per pixel [S1, unofficial]. It sets itself apart from sibling methods like [RoofGS Dual-Pixel Incremental Evaluation](9827-roofgs-dual-pixel-incremental-evaluation.md) by focusing on algebraic simplification of the Gaussian exponent calculation rather than spatial coherence between adjacent pixels or span-based reconstruction [G]. It builds on [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md) by reducing the computational workload within the pixel-level render kernel [G].

## How it works
**Inputs and Outputs:**
- **Input:** A projected 2D Gaussian $p$ with screen-space center $(s_x, s_y)$, bounding box $[x_0, x_1] \times [y_0, y_1]$, inverse covariance matrix elements $a, b, d$ (where $a = \Sigma^{-1}_{00}, b = \Sigma^{-1}_{01}, d = \Sigma^{-1}_{11}$), opacity $\sigma$, and color $c$ [G].
- **Input:** Framebuffer `fb` of width $w$, where each cell is a tuple `(Vec3, f32)` storing accumulated color and accumulated opacity [S1, unofficial].
- **Input:** Parameters `saturation` (maximum accumulated opacity) and `alpha_threshold` (minimum alpha to contribute) [S1, unofficial].
- **Output:** Updated framebuffer cells for pixels covered by the Gaussian [S1, unofficial].

**Data Structures:**
- **Framebuffer Cell:** A tuple `(Vec3, f32)` storing the accumulated color (RGB) and accumulated opacity [S1, unofficial].
- **Projected Gaussian:** Contains screen position, bounding box, inverse covariance matrix, opacity, and color [G].

**Formulas:**
The Gaussian exponent power is calculated as:
$$ power = dx_{coeff} \cdot dx^2 + row_{slope} \cdot dx + row_{base} $$
where:
- $dx_{coeff} = -0.5 \cdot a$
- $row_{slope} = -b \cdot dy$
- $row_{base} = -0.5 \cdot d \cdot dy^2$
- $dx = p_x - s_x$
- $dy = p_y - s_y$
- $a, b, d$ are elements of the inverse covariance matrix [S1, unofficial].

**Steps:**
1. Extract inverse covariance elements $a, b, d$ from the projected Gaussian [G].
2. Precompute coefficients:
   - $dx_{coeff} = -0.5 \cdot a$
   - $dy_{coeff} = -0.5 \cdot d$
   - $cross_{coeff} = -b$ (derived from $-0.5 \cdot 2 \cdot b$) [S1, unofficial].
3. Iterate over each row $p_y$ in the bounding box $[y_0, y_1]$:
   a. Compute $dy = p_y - s_y$.
   b. Precompute row-constant terms:
      - $row_{base} = dy_{coeff} \cdot dy^2$
      - $row_{slope} = cross_{coeff} \cdot dy$
      - $row_{offset} = p_y \cdot w$ (for framebuffer indexing) [S1, unofficial].
4. Iterate over each column $p_x$ in the bounding box $[x_0, x_1]$:
   a. Compute index $idx = row_{offset} + p_x$ [S1, unofficial].
   b. Check saturation: If `fb[idx].opacity >= saturation`, skip to next pixel [S1, unofficial].
   c. Compute $dx = p_x - s_x$.
   d. Compute power using precomputed coefficients: $power = dx_{coeff} \cdot dx^2 + row_{slope} \cdot dx + row_{base}$ [S1, unofficial].
   e. Check validity: If $power > 0.0$, skip (exponential would exceed 1) [S1, unofficial].
   f. Compute alpha: $\alpha = (\sigma \cdot e^{power}).\min(0.999)$ [S1, unofficial].
   g. Check threshold: If $\alpha < alpha_{threshold}$, skip [S1, unofficial].
   h. Composite:
      - $t = 1.0 - fb[idx].opacity$
      - $contrib = t \cdot \alpha$
      - $fb[idx].color += contrib \cdot c$
      - $fb[idx].opacity += contrib$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def composite_splat(p: Projected, fb: list, w: int, params: RenderParams):
    """
    Composite a single Gaussian splat into the framebuffer using row-constant hoisting.
    
    Args:
        p: Projected Gaussian with attributes:
            - bbox: [x0, y0, x1, y1] (integers)
            - cov2d_inv: Inverse 2x2 covariance matrix [[x_axis.x, x_axis.y], [y_axis.x, y_axis.y]]
            - screen: (x, y) center in screen space (float)
            - opacity: float
            - color: Vec3
        fb: Framebuffer list of (Vec3, float) tuples
        w: Framebuffer width
        params: Render parameters with saturation (float) and alpha_threshold (float)
    """
    # Extract bounding box
    x0, y0, x1, y1 = p.bbox
    
    # Extract inverse covariance elements
    # a = Sigma_inv[0,0], b = Sigma_inv[0,1] = Sigma_inv[1,0], d = Sigma_inv[1,1]
    a = p.cov2d_inv.x_axis.x
    b = p.cov2d_inv.x_axis.y
    d = p.cov2d_inv.y_axis.y
    
    # Precompute coefficients
    dx_coeff = -0.5 * a
    dy_coeff = -0.5 * d
    cross_coeff = -b  # Equivalent to -0.5 * 2 * b
    
    saturation = params.saturation
    alpha_threshold = params.alpha_threshold
    opacity = p.opacity
    color = p.color
    sx = p.screen.x
    sy = p.screen.y
    
    # Iterate over rows
    for py in range(y0, y1 + 1):
        dy = py - sy
        row_base = dy_coeff * dy * dy
        row_slope = cross_coeff * dy
        row_offset = py * w
        
        # Iterate over columns
        for px in range(x0, x1 + 1):
            idx = row_offset + px
            
            # Check saturation
            if fb[idx][1] >= saturation:
                continue
            
            dx = px - sx
            power = dx_coeff * dx * dx + row_slope * dx + row_base
            
            # Skip if power is positive (exponential > 1)
            if power > 0.0:
                continue
            
            # Compute alpha with clamping
            alpha = min(opacity * math.exp(power), 0.999)
            
            # Check alpha threshold
            if alpha < alpha_threshold:
                continue
            
            # Composite
            t = 1.0 - fb[idx][1]
            contrib = t * alpha
            fb[idx] = (fb[idx][0] + contrib * color, fb[idx][1] + contrib)
```

**Parameters:**
- **saturation:** The maximum accumulated opacity value in the framebuffer cell. If reached, further splats are skipped [S1, unofficial].
- **alpha_threshold:** The minimum alpha value for a splat to contribute. Splats with alpha below this are skipped [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the computed power is positive, the exponential term would exceed 1 (or be invalid for the Gaussian model), so the splat is skipped [S1, unofficial].
- Alpha is clamped to 0.999 to prevent numerical issues when blending [S1, unofficial].

## Subtopics

### [RoofGS Dual-Pixel Incremental Evaluation](9827-roofgs-dual-pixel-incremental-evaluation.md)
An optimization that exploits spatial coherence between vertically adjacent pixels by assigning each thread to process two pixels, $(x, y)$ and $(x, y+1)$, allowing reuse of shared-memory attribute loads and incremental exponent calculation. It sets itself apart from standard single-pixel rasterization by halving shared-memory traffic and replacing the second pixel's full exponent evaluation with a lightweight incremental update.

### [Span Parsing](24289-span-parsing.md)
Span Parsing is a preprocessing technique in Gaussian Splatting rasterization that resolves exact Gaussian row spans using lightweight row-level computation, reducing pixel-wise evaluation to a closed-form reconstruction to avoid serializing blending. It differs from sibling methods like RoofGS Dual-Pixel Incremental Evaluation by decoupling the irregular, arithmetic-heavy span boundary solving from the regular, memory-bound pixel blending tasks, thereby enabling efficient hardware parallelism.

## Operating characteristics
**Time and Memory Complexity:**
- The optimization reduces the number of arithmetic operations per pixel by hoisting row-constant calculations outside the inner loop [S1, unofficial].
- Memory complexity remains dominated by the framebuffer size $O(w \cdot h)$, as no additional per-pixel data structures are introduced beyond the precomputed row constants [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- The optimization scales with the number of pixels covered by each Gaussian, reducing the computational cost per pixel [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Reduces arithmetic intensity in the inner loop, leading to potential performance gains on CPUs and GPUs where arithmetic operations are a bottleneck [S1, unofficial].
- **Limitations:** Does not address memory bandwidth bottlenecks or culling inefficiencies [G].

**When to Use:**
- Use when the rasterization pipeline is compute-bound on the Gaussian exponent calculation and memory bandwidth is not the primary bottleneck [S1, unofficial].

**When Not to Use:**
- Not recommended when memory bandwidth is the primary bottleneck, as the optimization does not reduce memory accesses [G].

## Background
**Origin:**
- The method is described in the context of "Tsplat," a terminal-based Gaussian splatting renderer [S1, unofficial].

**History and Development:**
- The technique is part of the optimization strategies employed in software implementations of Gaussian Splatting rasterization, specifically targeting the inner pixel loop efficiency [S1, unofficial].

**Where it is used:**
- Used in software rasterizers for Gaussian Splatting, particularly in environments where hardware acceleration is not available or for debugging and educational purposes [S1, unofficial].

## Sources
[S1] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
