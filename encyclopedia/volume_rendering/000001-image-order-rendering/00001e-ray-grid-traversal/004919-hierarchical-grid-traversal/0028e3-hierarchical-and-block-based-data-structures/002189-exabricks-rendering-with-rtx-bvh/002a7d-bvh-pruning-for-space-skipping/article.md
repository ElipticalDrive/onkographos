# BVH Pruning for Space Skipping
Also called: Space Skipping via BVH Pruning

## Overview
BVH Pruning for Space Skipping is a technique that accelerates volume rendering by excluding fully transparent regions from the Bounding Volume Hierarchy (BVH) during construction, thereby allowing hardware ray traversal to skip empty space and non-visible data without runtime checks [S1].

## How it works
**Inputs:**
*   A set of Adaptive Block-Refined (ABR) regions [S1].
*   Precomputed scalar ranges for each ABR [S1].
*   A transfer function mapping scalar values to opacity [S1].

**Outputs:**
*   A BVH containing only regions with non-zero maximum opacity [S1].

**Data Structures:**
*   Each ABR maps to a BVH primitive represented by a bounding box [S1].

**Steps:**
1.  **Compute Maximum Opacity:** For each ABR, retrieve its precomputed scalar range $[min\_val, max\_val]$ [S1]. Evaluate the transfer function $T(v)$ over this range to find the maximum opacity:
    $$
    \alpha_{max} = \max_{v \in [min\_val, max\_val]} T(v)
    $$
    [S1]
2.  **Prune Decision:**
    *   If $\alpha_{max} = 0$, the region is fully transparent [S1]. Discard the region from the BVH construction by returning an empty box for its primitive [S1].
    *   If $\alpha_{max} \neq 0$, the region contains visible data [S1]. Return the region's standard bounding box for its primitive [S1].
3.  **BVH Construction:** Build the BVH using the resulting set of primitives (valid boxes and empty boxes) [S1].

**Pitfalls:**
*   **Transfer Function Changes:** The BVH requires a full rebuild whenever the transfer function or iso-value changes [S1].
*   **No Runtime Checks:** Inactive regions are excluded from the BVH, so no validity checks are needed during traversal [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_pruned_bvh(abr_regions, transfer_function):
    """
    Builds a BVH where fully transparent ABRs are excluded.
    
    Args:
        abr_regions: List of dicts with keys 'scalar_range' (min, max) and 'bounding_box' (min, max).
        transfer_function: Callable T(v) returning opacity for scalar v.
        
    Returns:
        List of primitives (bounding boxes) ready for BVH construction.
    """
    primitives = []
    
    for region in abr_regions:
        min_val, max_val = region['scalar_range']
        
        # Evaluate transfer function over the scalar range to find maximum opacity
        # The source does not specify the sampling strategy for the range [G]
        alpha_max = 0.0
        steps = 1000
        for i in range(steps + 1):
            v = min_val + (max_val - min_val) * i / steps
            opacity = transfer_function(v)
            if opacity > alpha_max:
                alpha_max = opacity
        
        # Prune if fully transparent
        if alpha_max == 0:
            # Return an empty box as specified by the source
            primitives.append({'min': (0.0, 0.0, 0.0), 'max': (0.0, 0.0, 0.0)})
        else:
            primitives.append(region['bounding_box'])
            
    # Construct BVH from the filtered primitives
    # The source does not specify the exact BVH construction algorithm; standard methods (e.g., SAH) are used [G]
    return primitives
```

## Subtopics

### [Region Clustered BVH Volume Rendering](17973-region-clustered-bvh-volume-rendering.md)
A GPU-based Empty Space Skipping (ESS) technique that uses a Bounding Volume Hierarchy (BVH) built from clustered active regions of a volume, traced via NVIDIA OptiX, to skip empty space during direct volume rendering.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Hardware ray traversal is cheap and amortized over multiple samples [S1]. A full BVH rebuild on the Exajet dataset takes roughly 300ms on a Titan RTX or RTX 8000 GPU [S1].
*   **Strengths:** No additional structures needed for space skipping; no runtime validity checks during traversal; leverages hardware acceleration efficiently [S1].
*   **Limitations:** Requires BVH rebuild on transfer function or iso-value changes [S1].

## Background
This method is part of the ExaBricks rendering framework for Adaptive Block-Refined (ABR) data, which uses hardware-accelerated RTX BVH traversal [S1]. It was introduced to handle visibility-dependent regions efficiently, avoiding the need for additional structures like those used by Morrical et al. [S1].

## Sources
[S1] Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
