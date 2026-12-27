# SDF Rounding

Also called: Distance Offset, Rounded, Rounded Corners in SDFs, Rounding Transformation, SDF Domain Manipulation, SDF Offset, SDF Rounding/Offset

## Overview
SDF Rounding is a geometric transformation that modifies a Signed Distance Field (SDF) primitive by subtracting a constant scalar value from its distance result, effectively rounding off hard edges and corners with a specified radius [S1, S5, unofficial]. Unlike CSG operations which combine shapes, or Elongation which stretches them, Rounding uniformly expands or contracts the implicit surface by a fixed distance [S3, unofficial]. It is a specific instance of domain manipulation where the distance value itself is offset rather than the query position [S1, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} \in \mathbb{R}^3$ and a base SDF function $d_{base}(\mathbf{p})$ [S1, S3, unofficial].
*   **Parameter:** A scalar radius $r$ (or offset value) representing the rounding amount [S1, S3, unofficial].
*   **Output:** The rounded signed distance $d_{rounded}$ [S1, S4, unofficial].

**Data Structures:**
No complex data structures are required. In object-oriented implementations, the radius is stored as a field within the rounding operator struct [S2, S3, unofficial].

**Steps:**
1.  Query the base SDF at the original point $\mathbf{p}$ to obtain the raw distance $d = d_{base}(\mathbf{p})$ [S3, unofficial].
2.  Subtract the rounding radius $r$ from $d$ [S1, S4, unofficial].
3.  Return the result [S4, unofficial].

**Formula:**
$$ d_{rounded}(\mathbf{p}) = d_{base}(\mathbf{p}) - r $$

Where:
*   $d_{base}(\mathbf{p})$ is the signed distance from $\mathbf{p}$ to the unrounded primitive [S1, S5, unofficial].
*   $r$ is the rounding radius (scalar) [S1, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_rounding(p, base_sdf, radius):
    """
    Rounds the edges of a shape defined by base_sdf by a specified radius.
    
    Args:
        p: The query point in 3D space.
        base_sdf: A function that returns the signed distance of the base primitive at p.
        radius: The radius of rounding. Positive values round inward (shrink), 
                negative values round outward (expand).
                
    Returns:
        The rounded signed distance.
    """
    # Step 1: Query the base SDF at the original point
    d = base_sdf(p)
    
    # Step 2: Subtract the radius from the SDF value
    d_rounded = d - radius
    
    # Step 3: Return the result
    return d_rounded
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [SDF Onion](1846-sdf-onion.md)
The SDF Onion operation creates a hollow shell or layered structure from a solid SDF primitive by taking the absolute value of the distance and subtracting a specified radius. It is a specific application of SDF Rounding that inverts the interior of the shape to create a void. It is chosen when a hollow object or a series of concentric shells is required. Link: [SDF Onion](1846-sdf-onion.md).

### SDF Displacement Maps
This variant applies a spatially varying offset to the SDF, effectively creating a displacement map on the implicit surface [S5, unofficial]. The offset is calculated as a function of position and time, allowing for dynamic deformation [S5, unofficial]. It is chosen when procedural noise or wave-like distortions are needed on a surface [S5, unofficial]. The formula adds a variable offset to the base SDF: $d_{result} = d_{base}(\mathbf{p}) + \text{offset}(\mathbf{p}, t)$ [S5, unofficial]. Example implementation: `offset = sin(k * pt.x) * sin(k * pt.y) * sin(k * pt.z) * (0.25 + 0.25 * sin(time)); return cube(pt) + offset;` [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(1)$ per query point. The operation consists of one base SDF evaluation and one scalar subtraction [G].
*   **Memory:** $O(1)$. No additional memory is required beyond storing the radius parameter [G].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Scales linearly with the complexity of the base SDF evaluation [G].

**Strengths and Limitations:**
*   **Strengths:** Provides exact analytical rounding without tessellation artifacts; works with any base SDF [G].
*   **Limitations:** Cannot create sharp features; large radii may eliminate the zero-crossing if they exceed the primitive's minimum feature size [G].

**When to Use:**
Use when smooth, organic, or chamfered geometry is required from sharp primitives [G].

**When Not to Use:**
Do not use when sharp edges are required or when the radius exceeds the minimum feature size of the primitive [G].

## Background
SDF Rounding leverages the mathematical property that the signed distance function represents the distance to the surface, so offsetting this distance uniformly shifts the isosurface [S5, unofficial]. It is widely used in real-time graphics and procedural generation due to its efficiency [S5, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S3] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S4] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S5] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
