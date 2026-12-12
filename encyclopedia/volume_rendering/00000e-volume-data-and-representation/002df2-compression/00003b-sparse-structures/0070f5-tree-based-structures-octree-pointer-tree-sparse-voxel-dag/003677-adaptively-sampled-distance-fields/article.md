# Adaptively Sampled Distance Fields

Also called: ASDF

## Overview
Adaptively Sampled Distance Fields (ADFs) are a hierarchical data structure for representing 3D shapes and vector outlines by storing signed distance fields (SDFs) in an adaptive spatial hierarchy [S2, book]. Unlike traditional binary-valued trees that store occupancy flags, ADFs store continuous distance values, allowing the representation to exploit the smoothness of shape boundaries [S1, unofficial]. This approach precisely encodes the zero set (the shape boundary) while maintaining compact storage, enabling resolution-independent antialiasing and high-quality magnification [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A target shape (vector outline or 3D mesh) and a simplification tolerance $\tau$ [S1, unofficial].
*   **Output:** A compressed tree structure where leaf nodes store signed distance values, and internal nodes store child pointers and compression metadata [S2, book].

**Data Structures:**
The ADF is a tree-based spatial hierarchy (typically an octree) [S2, book].
*   **Internal Nodes:** Contain pointers to eight children and metadata for compression (e.g., codebook indices) [S1, unofficial].
*   **Leaf Nodes:** Store a signed distance value $d$ at a specific sample point [S2, book]. The sign indicates whether the point is inside (negative) or outside (positive) the shape [S2, book].

**Method Steps:**
1.  **Distance Field Computation:** Compute the signed distance field for the input shape [G]. The distance $d(p)$ is the minimum distance from point $p$ to the shape boundary, with sign indicating inside/outside [G].
2.  **Adaptive Sampling:** Sample the distance field adaptively according to local detail and store the samples in a spatial hierarchy [S2, book].
3.  **Sign-Preserving Simplification:** Apply tree compression with tolerance $\tau$, restricting the simplification to preserve the sign of the approximated data $a_l$ everywhere [S1, unofficial].
4.  **Compression:** Store the simplified tree using codebooks or entropy coding to achieve compact representation [S1, unofficial].

**Formulas:**
*   **Signed Distance:** $d(p) = \text{sign}(p) \cdot \min_{q \in \partial S} \|p - q\|$, where $\partial S$ is the shape boundary [G].
*   **Geometric Accuracy:** Measured by the RMS distance between the extracted zero isocurve of the compressed field and the original curve [S1, unofficial].

**Parameters:**
*   **Tolerance ($\tau$):** Controls simplification. A larger $\tau$ allows more compression but requires strict sign preservation [S1, unofficial].
*   **Geometric PSNR:** Accuracy metric. Example value: 82 dB, corresponding to an error not visible if rasterized at less than $10K^2$ pixels [S1, unofficial]. The source cites a resolution of $10252$ for the example [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sign Preservation:** Failure to preserve the sign of the distance field during simplification corrupts the zero set (boundary) [S1, unofficial].
*   **Precision:** High geometric PSNR (82 dB) ensures the boundary is accurately encoded, but aggressive compression without sign checks introduces topological errors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_adf(shape_eval, bounds, max_depth, tolerance):
    # Step 1 & 2: Adaptive sampling of the signed distance field
    def sample(point, depth):
        if depth >= max_depth:
            return {'type': 'leaf', 'dist': shape_eval(point)}
        mid = (bounds.min + bounds.max) / 2.0
        d = shape_eval(mid)
        # Recurse based on local detail; standard octree subdivision [G]
        children = [sample(bounds.subdivide(i), depth + 1) for i in range(8)]
        return {'type': 'internal', 'children': children}
    tree = sample(bounds.origin, 0)

    # Step 3 & 4: Sign-preserving simplification and compression
    def simplify(node):
        if node['type'] == 'leaf':
            return node
        simplified_children = [simplify(c) for c in node['children']]
        # Restrict simplification to preserve sign of approximated data a_l [S1, unofficial]
        signs = [c['dist'] for c in simplified_children if c['type'] == 'leaf']
        if not signs:
            return node
        # If all children have the same sign, collapse to a single leaf
        if all(s > 0 for s in signs) or all(s < 0 for s in signs):
            return {'type': 'leaf', 'dist': sum(signs) / len(signs)}
        return {'type': 'internal', 'children': simplified_children}
    return simplify(tree)
```

## Subtopics

### Distance Volumes
The precursor to ADFs, storing distance values in a fixed grid. ADFs extend this by adding adaptive sampling [S2, book].

### Tree Compression
The technique used to compactly store the ADF tree, often using codebooks. This enables small file sizes (e.g., 7.8 KB for a complex shape at $10252$ resolution) [S1, unofficial].

## Operating characteristics
*   **Memory Complexity:** Highly compact for smooth shapes. Example: 7.8 KB for a complex vector shape at $10252$ resolution, compared to 131 KB for a binary image [S1, unofficial].
*   **Strengths:** Resolution-independent antialiasing, high-quality magnification, compact storage for smooth shapes, precise boundary representation [S1, unofficial].
*   **Limitations:** Traditional binary-valued trees are much larger for such data because they cannot exploit the smoothness of the vector outline and require more refinement [S1, unofficial].
*   **When to Use:** Ideal for representing vector outlines, 3D models with smooth boundaries, and applications requiring resolution-independent rendering (e.g., character design in entertainment industry) [S2, book].
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, book].

## Background
ADFs were introduced by Frisken et al. as an extension of distance volumes to adaptively sampled distance fields for use as a fundamental graphical data structure [S2, book]. They were subsequently used in the Kizamu sculpting system for designing digital characters in the entertainment industry [S2, book]. The concept of using tree compression on signed distance fields to preserve the zero set was further explored in the context of compressed random-access trees [S1, unofficial].

## Sources
[S1] Compressed Random-Access Trees for Spatially Coherent Data, https://doi.org/10.2312/egwr/egsr07/339-349, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
