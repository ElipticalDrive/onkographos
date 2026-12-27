# Opacity Culling

Also called: Modality-based Opacity Culling, Negative Opacity Culling, Tetrahedral Culling

## Overview
Opacity culling removes primitives with zero or negative opacity from the rendering pipeline to reduce the number of processed elements [S1, S2, unofficial]. In tetrahedral volume rendering, it eliminates tetrahedra with zero opacity before sorting and rendering [S1, S2, unofficial]. In Gaussian Splatting, it discards predicted Gaussians with negative opacity to avoid unnecessary rendering when visualizing a specific modality [S3].

## How it works
**Inputs:** A list of primitives (tetrahedra or Gaussians) with associated opacity values [G].
**Outputs:** A filtered list of primitives where opacity meets the culling threshold [G].
**Data Structures:** A linear list of primitives, each storing position, geometry, and opacity [G]. No complex structures are required; a simple linear scan suffices [G].
**Steps:**
1. Iterate through the input list of primitives.
2. Evaluate the opacity value for each primitive.
3. Remove tetrahedra with zero opacity from the list [S1, S2, unofficial].
4. Remove Gaussians with negative opacity from the list [S3].
5. Pass the filtered list to the subsequent sorting and rendering stages [S1, S2, unofficial].
**Formulas:**
- Tetrahedral condition: $\alpha_i > 0$ [G].
- Gaussian condition: $\alpha_i \geq 0$ [G].
**Parameters:**
- Opacity threshold: $0$ for tetrahedra and $0$ for Gaussians (negative values are culled) [S1, S2, unofficial][S3].
**Edge Cases and Pitfalls:**
- Modality Specificity: In Gaussian Splatting, culling is modality-dependent, as Gaussians trained for one modality may have negative opacity in another, making culling effective only when the visualized modality is known [S3].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Tetrahedron:
    def __init__(self, opacity):
        self.opacity = opacity
        self.type = "tetrahedron"

class Gaussian:
    def __init__(self, opacity):
        self.opacity = opacity
        self.type = "gaussian"

def opacity_cull_primitives(primitives):
    """Filters primitives based on opacity thresholds."""
    filtered = []
    for p in primitives:
        alpha = p.opacity
        if p.type == "tetrahedron":
            if alpha > 0.0:
                filtered.append(p)
        elif p.type == "gaussian":
            if alpha >= 0.0:
                filtered.append(p)
    return filtered
```

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of primitives, requiring a single linear scan [G].
- **Memory Complexity:** $O(N)$ for the filtered list, or $O(1)$ auxiliary if performed in-place [G].
- **Performance:** Yields a 20% reduction in tetrahedra for the Langley Fighter dataset and a 36% reduction for the F117 dataset [S1, S2, unofficial]. The runtime decreases accordingly [S1, S2, unofficial].
- **Strengths:** Simple linear filtering reduces sorting and rasterization overhead [S1, S2, unofficial].
- **Limitations:** Effectiveness depends on data sparsity and classification accuracy [S1, S2, unofficial]. For Gaussians, culling is modality-dependent, as generated Gaussians may not contribute to the currently visualized modality [S3].
- **When to Use:** When a significant portion of primitives have zero or negative opacity, particularly in large datasets with sparse content or multi-modal Gaussian representations [S1, S2, unofficial][S3].

## Background
Opacity culling was introduced in the context of tetrahedral volume rendering to optimize the sorting and rendering pipeline [S1, S2, unofficial]. It was later adapted for Gaussian Splatting to handle multi-modal scenarios where predicted Gaussians may not contribute to the current visualization [S3].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S3] Shape-Shifting Splats: Realtime Context Translation for Gaussian Splatting in VR, https://doi.org/10.1109/vr67842.2026.00046, fetched 2026-11-01
