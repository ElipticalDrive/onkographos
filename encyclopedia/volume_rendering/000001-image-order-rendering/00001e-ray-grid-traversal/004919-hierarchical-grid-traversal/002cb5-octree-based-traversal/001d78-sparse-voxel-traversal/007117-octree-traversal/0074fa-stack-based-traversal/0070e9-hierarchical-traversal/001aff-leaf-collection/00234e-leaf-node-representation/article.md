# Leaf Node Representation

Also called: Leaf struct

## Overview
The Leaf Node Representation defines the data layout and traversal logic for terminal nodes in sparse voxel octree rendering [S1, unofficial]. It stores RGBA sample data alongside bitmasks for octant validity and leaf status, providing methods for validity checking and color manipulation during ray marching [S1, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources.

**Data Structures:**
Each node stores a contiguous 4-byte RGBA block and two bitmasks (`valid` and `leaf`), where each bit corresponds to one of the eight octants within the block [S1, unofficial]. A node is classified as a leaf when its bounding box radius constant equals `2.0f` [S3, unofficial].

**Steps:**
1. **Octant Validity:** Traversal checks the corresponding bit in the `valid` bitmask to determine if the current octant contains data [S1, unofficial].
2. **Leaf Detection:** The traversal checks the corresponding bit in the `leaf` bitmask to determine if the current octant is a terminal node [S1, unofficial].
3. **Node Validity:** The `valid()` method returns true if the alpha channel of the RGBA block is non-zero [S1, unofficial].
4. **Color Application:** The `set_color(pixel, lightness)` function multiplies the RGB channels of the pixel by the `lightness` factor while leaving the alpha channel unmodified [S1, unofficial].
5. **Equality Check:** Two leaf nodes are compared using a bitwise comparison of their entire 4-byte RGBA blocks rather than element-wise comparison [S1, unofficial].

**Formulas:**
- Octant validity: `is_valid = (valid_mask >> octant_index) & 1` [S1, unofficial].
- Node validity: `rgba[3] != 0x00` [S1, unofficial].
- Leaf condition: `bbox_r == 2.0f` [S3, unofficial].
- Color update: `pixel.rgb = rgba.rgb * lightness`, `pixel.a = rgba.a` [S1, unofficial].

**Parameters:**
- `lightness`: Scalar multiplier for RGB channels. Typical value: Not given in the sources.
- `octant_index`: Integer index (0–7) of the voxel within the leaf block.
- `bbox_r`: Bounding box radius constant. Value: `2.0f` [S3, unofficial].

**Edge Cases and Pitfalls:**
- Zero alpha (`rgba[3] == 0x00`) marks a voxel as invalid and skips further processing [S1, unofficial].
- Bitmask indexing requires `octant_index` to be within the valid range of the bitmask width [G].
- Degenerate input with `lightness = 0` zeroes out RGB channels but preserves alpha [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def check_octant(voxel, octant_index):
    is_leaf = (voxel.leaf >> octant_index) & 1
    if not is_leaf:
        return False
    rgba = voxel.rgba
    if not is_valid(rgba):
        return False
    return True

def is_valid(rgba):
    return rgba[3] != 0x00

def set_color(pixel, rgba, lightness):
    pixel[0] = rgba[0] * lightness
    pixel[1] = rgba[1] * lightness
    pixel[2] = rgba[2] * lightness
    pixel[3] = rgba[3]

def check_equality(node_a, node_b):
    return node_a.rgba == node_b.rgba
```

## Subtopics

### Bitfield Histogram Culling
This variant stores a histogram of values contained in the spatial region represented by an octree node as a bitfield instead of transfer-function dependent visibility information [S2, unofficial]. The visible value range of a transfer function is also represented as a histogram [S2, unofficial]. To determine if a node is empty, its bitfield is tested against the transfer function's bitfield using a bitwise AND operation [S2, unofficial]. This allows transfer-function changes at run-time without reconstructing the acceleration structure [S2, unofficial]. The approach achieved best results with a leaf-node size of $4^3$ and optimized traversal by starting at a subdivision level other than the root node [S2, unofficial].

## Operating characteristics
* **Memory:** Leaf-node size of $4^3$ achieved best results [S2, unofficial].
* **Performance:** Bitwise operations are used for validity checks and culling [S1, S2, unofficial].
* **Limitations:** Not given in the sources.

## Background
The leaf node representation is derived from the Zazen renderer [S1, unofficial]. The bitfield histogram culling variant was proposed by Faludi et al. [S2, unofficial]. The leaf radius constant `2.0f` originates from the SolidVoxelization project [S3, unofficial].

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S3] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)
