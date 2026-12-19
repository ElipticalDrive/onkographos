# Coherence Metric

Also called: Focus Structure Coherence

## Overview
The Coherence Metric evaluates whether a specific "focus structure" is presented clearly and without distortion in a Direct Volume Rendering Image (DVRI) [S1]. It solves the problem of inconsistent shading distributions caused by partial occlusion, ensuring that the visual representation of a unique structure remains comprehensible [S1]. It operates on a per-structure basis rather than the entire image [S1].

## How it works
**Inputs:**
- $f$: The focus structure (unique in the candidate solution) [S1].
- $c$: The candidate solution (current rendering parameters/opacity settings) [S1].
- $V(f)$: The visibility score of structure $f$ in the current rendering [S1].
- $t_{sv}$: The visibility threshold [S1].
- $K_h$: A large constant for penalizing bad coherence [S1].

**Outputs:**
- $H(c)$: The coherence score [S1].

**Data Structures:**
- `image_f`: Grayscale image of the exclusively rendered focus structure [S1].
- `image_c`: Grayscale image of the candidate solution's DVRI [S1].
- `image_diff`: Image storing absolute differences between `image_f` and `image_c` [S1].
- $P$: Set of pixel coordinates belonging to the focus structure in `image_diff` [S1].

**Steps:**
1. **Visibility Check:** If $V(f) < t_{sv}$, the structure is not visible enough [S1]. Return bad coherence quality:
   $$H(c) = \left(1 + \frac{t_{sv} - V(f)}{t_{sv}}\right) \cdot K_h$$
   The worse the visibility, the worse the coherence [S1].

2. **Exclusive Rendering:** If $V(f) \ge t_{sv}$, exclusively render the focus structure $f$ to obtain its structure image [S1].

3. **Grayscale Conversion:** Convert the structure image of $f$ to a grayscale image `image_f` to capture luminance variation (shading distribution) [S1].

4. **Candidate Grayscale:** Obtain `image_c`, the grayscale image of the DVRI produced by candidate solution $c$ [S1].

5. **Difference Calculation:** Compute `image_diff` where each pixel value is the absolute difference:
   $$image\_diff(x, y) = |image\_f(x, y) - image\_c(x, y)|$$
   for each pixel $(x, y)$ [S1].

6. **Pixel Set Identification:** Identify set $P$ of pixels in `image_diff` that belong to the focus structure [S1].

7. **Variance Calculation:** Calculate the coherence score as the statistical variance of the difference values in $P$:
   $$H(c) = \sigma^2(P)$$
   Low variance implies high coherence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coherence_metric(f, c, V_f, t_sv, K_h, H, W):
    # Step 1: Visibility Check
    if V_f < t_sv:
        return (1 + (t_sv - V_f) / t_sv) * K_h
    
    # Step 2: Exclusive Rendering
    # Renders only structure f. Not given in the sources.
    structure_image_f = render_structure(f)
    
    # Step 3: Grayscale Conversion
    # Converts RGB to luminance grayscale using standard weights [G]
    image_f = [[0.299 * r + 0.587 * g + 0.114 * b for r, g, b in row] for row in structure_image_f]
    
    # Step 4: Candidate Grayscale
    # Renders candidate solution c. Not given in the sources.
    dvri_c = render_candidate(c)
    image_c = [[0.299 * r + 0.587 * g + 0.114 * b for r, g, b in row] for row in dvri_c]
    
    # Step 5: Difference Calculation
    image_diff = [[0.0] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            image_diff[y][x] = abs(image_f[y][x] - image_c[y][x])
            
    # Step 6: Pixel Set Identification
    # Identifies pixels belonging to the focus structure. Not given in the sources.
    P = [(x, y) for y in range(H) for x in range(W) if is_in_structure(f, x, y)]
    
    # Step 7: Variance Calculation
    diff_values = [image_diff[y][x] for x, y in P]
    n = len(diff_values)
    if n == 0:
        return 0.0
    mean = sum(diff_values) / n
    return sum((v - mean) ** 2 for v in diff_values) / n

def render_structure(f):
    # Not given in the sources.
    pass

def render_candidate(c):
    # Not given in the sources.
    pass

def is_in_structure(f, x, y):
    # Not given in the sources.
    return False
```

**Parameters:**
- $K_h$: Large constant used to penalize bad coherence when visibility is insufficient. Value not given in the sources [S1].
- $t_{sv}$: Visibility threshold. Value not given in the sources [S1].

**Edge Cases and Pitfalls:**
- If $V(f)$ is below $t_{sv}$, the penalty term grows linearly with the visibility deficit, representing bad coherence quality [S1].
- The method assumes the focus structure is unique in the candidate solution [S1].
- Precision issues may arise if `image_f` and `image_c` have different scales or bit depths; they must be normalized to the same grayscale range before difference calculation [G].

## Subtopics

### [Context Metric](13254-context-metric.md)
Ensures relationships between volume structures remain understandable by maintaining shared context while revealing new information. It is used within the Coherence Metric framework to prevent DVRIs that lack relational context with previously shown views.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Directly addresses shading distortion and occlusion artifacts for specific structures [S1].
- **Limitations:** Requires explicit visibility metrics and exclusive rendering capabilities [S1].
- **When to Use:** When clear, undistorted presentation of specific anatomical or mechanical parts is critical [S1].
- **When Not to Use:** Not given in the sources [S1].

## Background
The Coherence Metric was introduced in the context of Visibility-Aware Direct Volume Rendering to improve the clarity of rendered images by ensuring focus structures are presented correctly [S1].

## Sources
[S1] Visibility-Aware Direct Volume Rendering, https://doi.org/10.1007/s11390-011-9428-3, fetched 2026-10-26
