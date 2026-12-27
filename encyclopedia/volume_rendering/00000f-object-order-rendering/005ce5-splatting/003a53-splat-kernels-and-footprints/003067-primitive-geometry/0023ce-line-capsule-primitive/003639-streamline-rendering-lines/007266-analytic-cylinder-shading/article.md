# Analytic Cylinder Shading
## Overview
Analytic Cylinder Shading renders streamlines by computing the average color integrated across the width of the projected cylinder [S1, unofficial]. It provides a volumetric appearance without the cost of fully modeled 3D tubes, distinguishing it from basic line rendering [S1, unofficial], and from [Cylindrical Shading via Texture Map](#cylindrical-shading-via-texture-map) by evaluating a closed-form analytic formula based on viewing and lighting directions rather than sampling a texture [S1, unofficial].

## How it works
**Inputs:** Streamline segment, viewing direction $\mathbf{v}$, lighting direction $\mathbf{l}$ [S1, unofficial].
**Outputs:** Shaded color [S1, unofficial].
**Data Structures:** Lookup table or texture for precomputed average color [S1, unofficial].
**Steps:**
1. Compute the average color integrated across the width of the projected cylinder using an analytic formula based on the viewing and lighting directions [S1, unofficial].
2. Alternatively, retrieve the precomputed average color from a lookup table or texture [S1, unofficial].
**Formulas:** The exact analytic integration formula is not provided in the sources [S1, unofficial].
**Parameters:** Cylinder radius and specific lighting model details are not given in the sources [S1, unofficial].
**Edge Cases and Pitfalls:** Rendering fully modeled cylindrical tubes takes more time than this method [S1, unofficial]. Depth buffer visibility testing with narrower brighter lines produces an outlined or haloed line effect [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def analytic_cylinder_shading(view_dir, light_dir, base_color):
    # Compute the average color integrated across the width of the projected cylinder
    # using an analytic formula based on viewing and lighting directions [S1, unofficial].
    # [Comment] The exact analytic integration formula is not given in the sources.
    return base_color
```

## Subtopics

### Cylindrical Shading via Texture Map
Simulates cylindrical shading on streamlines using a texture map instead of fully modeled geometry [S1, unofficial].

## Operating characteristics
Faster than rendering fully modeled cylindrical tubes [S1, unofficial]. Other performance metrics are not given in the sources [S1, unofficial].

## Background
Discussed by Schussman [19] in the context of streamline rendering techniques [S1, unofficial].

## Sources
[S1] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
