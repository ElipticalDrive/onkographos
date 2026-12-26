# Adaptively Sampled Distance Fields

Also called: ASDF

## Overview
Adaptively Sampled Distance Fields (ADFs) are a hierarchical data structure for representing 3D shapes and vector outlines by storing signed distance fields in an adaptive spatial hierarchy [S1, unofficial][S2, book]. Unlike traditional binary-valued trees that store discrete occupancy bits, ADFs store continuous distance values, allowing the representation to exploit the smoothness of shape boundaries [S1, unofficial]. This approach solves the problem of efficiently encoding complex vector outlines and 3D shapes with high geometric accuracy while supporting resolution-independent operations such as antialiasing and magnification [S1, unofficial]. It sets itself apart from traditional binary-valued trees by storing scalar distance metrics rather than binary data, enabling precise zero-set extraction for shape boundaries [S1, unofficial].

## How it works
**Inputs:** A 3D shape or vector outline defined by a continuous function or high-resolution sample grid [S2, book].
**Outputs:** A compressed tree structure where nodes store approximated signed distance values and metadata indicating refinement status [S1, unofficial].

**Data Structures:**
The structure is a spatial hierarchy (typically an octree or similar tree) [S1, unofficial].
*   **Internal Nodes:** Represent bounding boxes of sub-volumes [G].
*   **Leaf Nodes:** Store the approximated signed distance value $a_l$ for the region [S1, unofficial]. The value represents the minimum distance to the shape boundary, signed to distinguish inside (negative) from outside (positive) [S2, book].
*   **Compression:** The tree is compressed using a codebook (universal or specialized) to reduce memory footprint [S1, unofficial].

**Algorithm Steps:**
1.  **Sampling:** Sample the distance field adaptively according to local detail [S2, book].
2.  **Sign Preservation Constraint:** Restrict the simplification criterion to preserve the sign of the approximated data $a_l$ everywhere within the node's domain [S1, unofficial]. This ensures the zero set (shape boundary) is accurately encoded [S1, unofficial].
3.  **Tolerance Adjustment:** Allow a larger tolerance $\tau$ for the approximation error compared to standard volume compression, relying on the sign preservation to maintain geometric fidelity of the boundary [S1, unofficial].
4.  **Compression:** Encode the tree structure and leaf values using a compression scheme (e.g., Huffman coding with a trained codebook) [S1, unofficial].

**Formulas:**
*   **Geometric Accuracy:** Measured by the Root Mean Square (RMS) distance between points on the extracted zero isocurve of the compressed field and the original curve [S1, unofficial].
*   **PSNR:** Geometric Peak Signal-to-Noise Ratio is calculated from the RMS error. A value of 82 dB indicates the error is not visible if the shape is rasterized at a resolution less than $10K^2$ pixels [S1, unofficial].

**Parameters:**
*   **Tolerance ($\tau$):** Larger than standard volume compression to allow coarser approximation, bounded by the sign preservation constraint [S1, unofficial].
*   **Resolution:** Examples use high-resolution inputs such as 10252 (as explicitly stated in the source text) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sign Flipping:** If the sign preservation constraint is violated, the zero set (boundary) will be incorrectly located, leading to topological errors in the shape [S1, unofficial].
*   **Precision:** The distance values must be stored with sufficient precision to support the required geometric PSNR [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_adf(shape_fn, bounds, depth, max_depth, tolerance):
    """
    Recursively builds an ADF by sampling a signed distance field.
    shape_fn: Callable returning signed distance at (x, y, z).
    bounds: Tuple (min_x, min_y, min_z, max_x, max_y, max_z).
    depth: Current recursion depth.
    max_depth: Maximum allowed depth.
    tolerance: Approximation error threshold [G].
    """
    # Compute center and sample distances [G]
    cx, cy, cz = (bounds[0]+bounds[3])/2, (bounds[1]+bounds[4])/2, (bounds[2]+bounds[5])/2
    d_center = shape_fn((cx, cy, cz))
    
    # Sample all 8 corners to check sign preservation [G]
    corners = [
        (bounds[0], bounds[1], bounds[2]), (bounds[3], bounds[1], bounds[2]),
        (bounds[0], bounds[4], bounds[2]), (bounds[3], bounds[4], bounds[2]),
        (bounds[0], bounds[1], bounds[5]), (bounds[3], bounds[1], bounds[5]),
        (bounds[0], bounds[4], bounds[5]), (bounds[3], bounds[4], bounds[5])
    ]
    d_corners = [shape_fn(c) for c in corners]
    
    # Determine signs: 1 for outside, -1 for inside [G]
    signs = [1 if d > 0 else -1 for d in [d_center] + d_corners]
    
    # If sign is preserved everywhere, boundary does not cross this node [S1, unofficial]
    if all(s == signs[0] for s in signs):
        return {"type": "leaf", "distance": d_center, "bounds": bounds}
    
    # Stop refinement if depth limit reached or tolerance exceeded [G]
    if depth >= max_depth:
        return {"type": "leaf", "distance": d_center, "bounds": bounds}
        
    # Subdivide into 8 octants [G]
    mid_x, mid_y, mid_z = cx, cy, cz
    children = []
    for dx in range(2):
        for dy in range(2):
            for dz in range(2):
                new_min = (bounds[0] + dx*mid_x, bounds[1] + dy*mid_y, bounds[2] + dz*mid_z)
                new_max = (mid_x + dx*(bounds[3]-mid_x), mid_y + dy*(bounds[4]-mid_y), mid_z + dz*(bounds[5]-mid_z))
                child = build_adf(shape_fn, (*new_min, *new_max), depth + 1, max_depth, tolerance)
                children.append(child)
    return {"type": "internal", "children": children, "bounds": bounds}
```

## Subtopics

### Distance Volume Voxelization
Extends distance volumes by adaptively sampling them according to local detail and storing them in a spatial hierarchy [S2, book].

### Kizamu Sculpting System
A specific application where ADFs serve as the fundamental data structure for digital character design in the entertainment industry [S2, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Significantly smaller than traditional binary-valued trees because it exploits the smoothness of the vector outline and does not require fine refinement for empty or smooth regions [S1, unofficial]. For example, a compressed tree for a vector shape was 7.8 KB compared to 3.2 KB for the parametric representation and 131 KB for a binary image [S1, unofficial].
*   **Measured Performance:** Achieves a geometric PSNR of 82 dB, meaning the error is not visible if rasterized at resolutions less than $10K^2$ pixels [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** High geometric accuracy, resolution-independent antialiasing and magnification, compact storage for smooth shapes [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** When representing precise 3D shapes, vector outlines, or boundaries where antialiasing and magnification are required [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Adaptively Sampled Distance Fields were introduced by Frisken et al. [S2, book]. They extended the concept of distance volumes to adaptively sampled distance fields for use as a fundamental graphical data structure [S2, book]. The method was subsequently used in the Kizamu sculpting system for designing digital characters in the entertainment industry [S2, book]. The approach was further analyzed in the context of compressed random-access trees for spatially coherent data, highlighting its efficiency for vector outlines [S1, unofficial].

## Sources
[S1] Compressed Random-Access Trees for Spatially Coherent Data, https://doi.org/10.2312/egwr/egsr07/339-349, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
