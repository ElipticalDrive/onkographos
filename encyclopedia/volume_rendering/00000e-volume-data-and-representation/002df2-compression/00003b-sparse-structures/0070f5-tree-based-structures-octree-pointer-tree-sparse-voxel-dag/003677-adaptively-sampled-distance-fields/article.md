# Adaptively Sampled Distance Fields

Also called: ASDF

## Overview
Adaptively Sampled Distance Fields (ADFs) are a hierarchical data structure for representing 3D shapes and vector outlines by storing signed distance fields in an adaptive spatial hierarchy [S1, unofficial][S2, book]. Unlike traditional binary-valued trees that store discrete occupancy bits, ADFs store continuous distance values, allowing the representation to exploit the smoothness of shape boundaries [S1, unofficial]. This approach solves the problem of efficiently encoding complex vector outlines and 3D shapes with high geometric accuracy while supporting resolution-independent operations such as antialiasing and magnification [S1, unofficial]. It sets itself apart from siblings like the Sparse Voxel Octree by storing scalar distance metrics rather than binary data, enabling precise zero-set extraction for shape boundaries [S1, unofficial].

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
*   **Resolution:** Examples use high-resolution inputs such as $10252$ (as explicitly stated in the source text) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sign Flipping:** If the sign preservation constraint is violated, the zero set (boundary) will be incorrectly located, leading to topological errors in the shape [S1, unofficial].
*   **Precision:** The distance values must be stored with sufficient precision to support the required geometric PSNR [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ADFNode:
    def __init__(self, bounds):
        self.bounds = bounds  # Bounding box of the region [G]
        self.children = []    # List of child nodes [G]
        self.distance_value = None  # Stored only in leaf nodes [S1, unofficial]
        self.is_leaf = False

    def is_empty(self):
        # Returns true if the node has no children and represents empty space [G]
        return not self.children and self.distance_value is not None and self.distance_value > 0

def adaptively_sample_distance_field(shape_function, bounds, depth, max_depth):
    """
    Recursively samples the distance field and builds the ADF tree.
    shape_function: A callable that returns the signed distance at a point (x, y, z).
    bounds: The current bounding box.
    depth: Current recursion depth.
    max_depth: Maximum allowed depth.
    """
    node = ADFNode(bounds)
    
    # Sample the center and corners to estimate variation [G]
    center = bounds.center()
    corners = bounds.corners()
    
    # Evaluate distance at key points [G]
    d_center = shape_function(center)
    d_corners = [shape_function(c) for c in corners]
    
    # Check if sign is preserved across the region [S1, unofficial]
    # If all distances have the same sign, the boundary does not pass through this node
    signs = [1 if d > 0 else -1 for d in [d_center] + d_corners]
    if all(s == signs[0] for s in signs):
        # No boundary crossing, store distance (e.g., at center) [G]
        node.distance_value = d_center
        node.is_leaf = True
        return node
    
    # If boundary crosses or depth limit reached, refine [G]
    if depth >= max_depth:
        node.distance_value = d_center
        node.is_leaf = True
        return node
    
    # Subdivide [G]
    sub_bounds = bounds.subdivide()
    for sub_b in sub_bounds:
        child = adaptively_sample_distance_field(shape_function, sub_b, depth + 1, max_depth)
        if not child.is_empty():
            node.children.append(child)
    
    if not node.children:
        node.is_leaf = True
        node.distance_value = d_center # Fallback [G]
        
    return node

def compress_adf(node, codebook):
    """
    Compress the ADF tree using a codebook.
    """
    if node.is_leaf:
        # Encode distance value and leaf marker [G]
        return codebook.encode_leaf(node.distance_value)
    else:
        # Encode internal node marker and children [G]
        children_data = [compress_adf(child, codebook) for child in node.children]
        return codebook.encode_internal(children_data)
```

## Subtopics

### Distance Volume Voxelization
The process of converting a shape into a distance field before ADF construction [S2, book]. ADFs extend this by adaptively sampling the resulting volume [S2, book].

### Kizamu Sculpting System
A specific application of ADFs where they serve as the fundamental data structure for digital character design in the entertainment industry [S2, book].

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
