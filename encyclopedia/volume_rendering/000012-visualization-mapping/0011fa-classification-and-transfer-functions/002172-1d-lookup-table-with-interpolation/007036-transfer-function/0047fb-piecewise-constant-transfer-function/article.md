# Piecewise Constant Transfer Function

Also called: 1-dimensional TF, 1D Transfer Functions, CT Value to Color Mapping, One-dimensional transfer function, Opacity/Color Mapping, Step Transfer Function, TF1, TF2

## Overview
The Piecewise Constant Transfer Function maps scalar voxel intensity values to RGBA color and opacity using a series of threshold-based intervals where the output is constant within each interval [S1, S2, unofficial]. It solves the problem of visualizing specific features in volume data by assigning distinct material appearances to specific data ranges, such as separating air, soft tissue, and bone in CT scans [S3, unofficial]. Unlike its sibling [Transfer Function Mapping via 1D Textures](8608-transfer-function-mapping-via-1d-textures.md), which may use interpolation or more complex mappings, this method produces sharp, discontinuous boundaries in the visual output, making it ideal for segmentation-like visualization where smooth transitions are not desired [S2, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A scalar voxel value $V$ (typically a `short` integer representing CT Hounsfield units or similar density measures) [S1, S2, unofficial].
*   **Output:** A 4-tuple $(R, G, B, O)$ representing the red, green, blue, and opacity components of the color [S1, S2, unofficial].

### Data Structures
The transfer function is defined by a set of disjoint intervals and corresponding constant RGBA values [S2, unofficial]. It is implemented as a sequence of conditional checks rather than a complex data structure [S1, unofficial].

### Parameters
*   **Opacity ($O_{skin}$):** A double parameter controlling the opacity of the skin/soft tissue region. Range: $[0, 1]$. Default in examples: $0.12$ [S1, S2, unofficial].
*   **Thresholds:** Implementation boundaries vary between documented sources. S1 uses strict inequalities with boundaries at $-299$, $50$, and $300$ [S1, unofficial]. S2 uses inclusive inequalities with boundaries at $-300$, $49$, and $299$ [S2, unofficial].

### Formulas
The mapping is defined piecewise. Two common variants are documented:

**Variant 1 (TF1 - Default):**
$$
\text{Color}(V) = 
\begin{cases} 
(1.0, 0.79, 0.6, O_{skin}) & \text{if } -299 < V < 50 \\
(1.0, 1.0, 1.0, 0.8) & \text{if } V > 300 \\
(0.0, 0.0, 0.0, 0.0) & \text{otherwise}
\end{cases}
$$
[S1, unofficial]

**Variant 2 (TF2 - Visible Human Dataset):**
$$
\text{Color}(V) = 
\begin{cases} 
(1.0, 0.79, 0.6, O_{skin}) & \text{if } -299 < V < 50 \\
(0.0, 0.0, 0.0, 0.0) & \text{otherwise}
\end{cases}
$$
[S1, unofficial]

**Alternative Definition (S2):**
Some implementations use inclusive bounds and slightly different color values:
$$
\text{Color}(V) = 
\begin{cases} 
(0.0, 0.0, 0.0, 0.0) & \text{if } V < -300 \\
(0.82, 0.49, 0.18, 0.12) & \text{if } -300 \le V \le 49 \\
(0.0, 0.0, 0.0, 0.0) & \text{if } 50 \le V \le 299 \\
(1.0, 1.0, 1.0, 0.8) & \text{if } V > 299
\end{cases}
$$
[S2, unofficial]

### Pseudocode
The following implementation follows the TF1 variant from [S1, unofficial], which is the default in the reference codebase. It handles the mapping for a single voxel.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_piecewise_constant_transfer_function(voxel: int, opacity_skin: float):
    """
    Maps a scalar voxel value to RGBA using piecewise constant intervals.
    
    Args:
        voxel: The scalar intensity value of the voxel (e.g., CT value).
        opacity_skin: The opacity value for the skin/soft tissue range.
        
    Returns:
        A tuple (R, G, B, O) with values in [0.0, 1.0].
    """
    R = 0.0
    G = 0.0
    B = 0.0
    O = 0.0

    # Interval 1: Skin/Soft Tissue
    # Range: -299 < voxel < 50
    if voxel > -299 and voxel < 50:
        R = 1.0
        G = 0.79
        B = 0.6
        O = opacity_skin
        
    # Interval 2: Bone/High Density
    # Range: voxel > 300
    elif voxel > 300:
        R = 1.0
        G = 1.0
        B = 1.0
        O = 0.8
        
    # Interval 3: Everything else (Air/Background/Water)
    else:
        R = 0.0
        G = 0.0
        B = 0.0
        O = 0.0
        
    return (R, G, B, O)
```

### Edge Cases and Pitfalls
*   **Boundary Precision:** The sources show slight discrepancies in boundary conditions (e.g., $-299$ vs $-300$, $50$ vs $49$) [S1, S2, unofficial]. Implementers must choose one convention and stick to it to avoid gaps or overlaps in the visualization [G]. The code in [S1, unofficial] uses strict inequalities ($>$ and $<$), leaving integer values exactly at $-299, 50, 300$ to fall into the "else" (transparent) category.
*   **Data Type:** The input is typically a `short` (16-bit signed integer) in CT contexts [S1, S2, unofficial]. Ensure the comparison logic handles signed integers correctly [G].
*   **Opacity Accumulation:** When used in ray casting, the constant opacity $O$ is accumulated using standard front-to-back compositing [S2, unofficial]. If $O=0$, the voxel is skipped. If $O=1$, it blocks all subsequent voxels [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel due to the fixed number of comparisons [S1, unofficial].
*   **Memory Complexity:** $O(1)$ as no large lookup tables are required [S1, unofficial].
*   **Strengths:** Simple to implement and understand. Provides clear, sharp separation between different tissue types (e.g., bone vs. soft tissue) [S2, unofficial].
*   **Limitations:** Lacks smoothness. Not suitable for visualizing gradients or continuous variations within a material class [G].
*   **When to use:** When the goal is to highlight specific discrete structures (like bone or skin) and ignore others (like air or water) with high contrast [S1, unofficial].
*   **When not to use:** When smooth blending between materials is required [G].

## Background
Transfer functions are mappings that assign color and opacity values to data values in the volume to control material appearance [S3, unofficial]. They can be one-dimensional, mapping scalar values directly, or multi-dimensional [S3, unofficial]. The specific TF1 and TF2 variants are documented in educational volume rendering projects [S1, S2, unofficial]. The method relies on the physical property that different materials have distinct density values in CT scans, allowing effective segmentation via simple thresholds [S2, S3, unofficial].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] dishitayadav/Visual-Computing-Project, https://github.com/dishitayadav/Visual-Computing-Project, fetched 2026-10-26 (unofficial)
[S3] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
