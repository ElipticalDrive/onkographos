# Edge-Preserving Kawase Blur

Also called: Edge-Aware Kawase Blur, Kawase Blur with Blue Noise Jittering

## Overview
A post-processing blur technique used to remove dither patterns introduced by blue noise jittering in volume rendering, while preserving cloud edge details [S1, unofficial]. It sets itself apart from standard box blurs by weighting samples based on luminosity or depth differences to prevent edge bleeding, and from temporal accumulation by avoiding reprojection artifacts on inherently fuzzy cloud surfaces [S1, unofficial].

## How it works
**Inputs:**
- Source color buffer $C$ (from raycasting with blue noise jittering) [S1, unofficial].
- Depth buffer $D$ (optional, for depth-based weighting) [S1, unofficial].
- Blue noise texture $B$ (for jittering sample positions) [S1, unofficial].
- Number of passes $R$.

**Outputs:**
- Blurred color buffer $C'$.

**Data Structures:**
- $C, C'$: 2D arrays of floats (RGB) [G].
- $D$: 2D array of floats (depth) [G].
- $B$: 2D array of floats (blue noise values, typically $[0, 1]$) [G].

**Steps:**
1. Initialize $C' = C$.
2. For each pass $p$ from $1$ to $R$:
   a. Create temporary buffer $T$ and weight accumulator $W$ initialized to zero [G].
   b. For each pixel $(x, y)$ in $C'$:
      i. Let $c_{center} = C'(x, y)$.
      ii. Let $d_{center} = D(x, y)$ if depth is available, else $d_{center} = 0$ [G].
      iii. Compute jitter offset using blue noise: $j = (B(x, y) - 0.5) \times \delta_p$, where $\delta_p$ scales with pass $p$ [G].
      iv. For each of the 4 diagonal neighbors $k \in \{(-1, -1), (-1, 1), (1, -1), (1, 1)\}$:
          1. Calculate sample coordinates: $x_s = x + k_x \times \delta_p + j$, $y_s = y + k_y \times \delta_p + j$ [G].
          2. Clamp $(x_s, y_s)$ to image boundaries [G].
          3. Let $c_{sample} = C'(x_s, y_s)$.
          4. Let $d_{sample} = D(x_s, y_s)$ if depth is available [G].
          5. Calculate weight $w$ based on difference from center: samples with very different luminosity or depth relative to the center are weighed less to preserve edges [S1, unofficial].
          6. Add to $T(x, y)$: $T(x, y) += w \times c_{sample}$ [G].
          7. Add to weight accumulator $W(x, y)$: $W(x, y) += w$ [G].
      v. Normalize: $T(x, y) = T(x, y) / W(x, y)$ if $W(x, y) > 0$, else $T(x, y) = c_{center}$ [G].
   c. Update $C' = T$.
3. Apply extra blurring to further away surfaces, but not enough to create a depth of field effect [S1, unofficial].

**Formulas:**
- Jitter offset: $j = (B(x, y) - 0.5) \times \delta_p$ [G].
- Sample coordinates: $x_s = x + k_x \times \delta_p + j$, $y_s = y + k_y \times \delta_p + j$ [G].
- Weight calculation: Not given in the sources. Implementations typically use an exponential decay based on the absolute difference in luminosity or depth [G].
- Normalization: $C'(x, y) = \frac{\sum w_i c_i}{\sum w_i}$ [G].

**Parameters:**
- $R$: Number of passes. Typical value: 2-4 [G].
- $\sigma_d$: Depth tolerance. Not given in the sources. [G]
- $\sigma_l$: Luminosity tolerance. Not given in the sources. [G]
- $\delta_p$: Step size for pass $p$. Typically $\delta_p = p$ pixels. [G]
- $D_{threshold}$: Depth threshold for extra blur. Not given in the sources. [G]

**Edge Cases:**
- Boundary conditions: Clamp sample coordinates to image boundaries [G].
- Zero weight: If $W(x, y) = 0$, use center color [G].
- Precision errors: Blue noise jittering helps prevent banding but may introduce dither patterns, which this blur removes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_preserving_kawase_blur(C, D, B, R, sigma_d, sigma_l, depth_threshold):
    C_out = C.copy()
    for p in range(1, R + 1):
        step = p
        T = zeros_like(C_out)
        W = zeros_like(C_out)
        for y in range(height):
            for x in range(width):
                c_center = C_out[x, y]
                d_center = D[x, y] if D is not None else 0.0
                jitter = (B[x, y] - 0.5) * step
                for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                    sx = clamp(x + dx * step + jitter, 0, width - 1)
                    sy = clamp(y + dy * step + jitter, 0, height - 1)
                    c_sample = C_out[sx, sy]
                    d_sample = D[sx, sy] if D is not None else 0.0
                    if D is not None:
                        diff = abs(d_sample - d_center)
                        w = exp(-diff / sigma_d)
                    else:
                        diff = norm(c_sample - c_center)
                        w = exp(-diff / sigma_l)
                    T[x, y] += w * c_sample
                    W[x, y] += w
        for y in range(height):
            for x in range(width):
                if W[x, y] > 0:
                    C_out[x, y] = T[x, y] / W[x, y]
                else:
                    C_out[x, y] = c_center
    # Extra blurring for distant surfaces [S1, unofficial]
    if D is not None:
        C_extra = C_out.copy()
        for y in range(height):
            for x in range(width):
                if D[y, x] > depth_threshold:
                    acc = zeros(3)
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            ny = clamp(y + dy, 0, height - 1)
                            nx = clamp(x + dx, 0, width - 1)
                            acc += C_out[ny, nx]
                    C_extra[y, x] = acc / 9.0
        C_out = C_extra
    return C_out
```

## Subtopics

### [Median Filter Denoising](8243-median-filter-denoising.md)
A post-processing technique used to reduce 'Salt and Pepper' noise caused by unpredictable precision errors in raycasting that result in wrong or missing pixel colors.

## Operating characteristics
- **Time Complexity:** $O(R \times N)$, where $N$ is the number of pixels. Each pass involves 4 samples per pixel [G].
- **Memory Complexity:** $O(N)$ for temporary buffers [G].
- **Performance:** Cheap and effective blur [S1, unofficial].
- **Strengths:** Removes dither patterns, preserves edges, avoids banding [S1, unofficial].
- **Limitations:** May not handle moving scenes as well as TAA (which requires reprojection) [S1, unofficial]. Extra blurring for distant surfaces is heuristic [S1, unofficial].

## Background
Described in a forum post on efficient volumetric cloud rendering [S1, unofficial]. It builds on a box-blur variant that produces banding patterns, and combines it with blue noise jittering to mitigate these artifacts [S1, unofficial].

## Sources
[S1] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
