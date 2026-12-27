# Direct Access Offset Calculation

Also called: InternalNode offset calculation, LeafNode offset calculation, VDB Direct Access Offset Calculation

## Overview
Direct Access Offset Calculation computes the index of a child node within a parent node's data structure based on global 3D grid coordinates $(x, y, z)$ [S1, unofficial]. It solves the problem of mapping spatial positions to hierarchical tree indices without using division, multiplication, or modulus operations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Global grid coordinates $(x, y, z)$; compile-time constants `sLog2X`, `sLog2Y`, `sLog2Z` representing the base-2 logarithm of the child block dimensions in X, Y, and Z; derived constants `Log2Y` and `Log2Z`; `mChildMask` (bitmask of existing children); `mInternalDAT` (data array for internal nodes) [S1, unofficial].
*   **Outputs:** An unsigned integer offset into the child data structure; for InternalNodes, a boolean indicating if the location is a tile (constant value) or a child node [S1, unofficial].

**Data Structures:**
*   `mChildMask`: A bitmask where each bit corresponds to a potential child octant [S1, unofficial].
*   `mInternalDAT`: An array storing tile values or child node pointers/indices, indexed by the calculated offset [S1, unofficial].

**Formulas:**
The offset is calculated using bitwise operations to extract the relative position within the child block and pack it into an index [S1, unofficial].

For an **InternalNode**, the offset is:
$$
\text{internalOffset} = \left( \left( (x \ \& \ ((1 \ll \text{sLog2X}) - 1)) \gg \text{sLog2X} \right) \ll \text{Log2YZ} \right) + \left( \left( (y \ \& \ ((1 \ll \text{sLog2Y}) - 1)) \gg \text{sLog2Y} \right) \ll \text{Log2Z} \right) + \left( (z \ \& \ ((1 \ll \text{sLog2Z}) - 1)) \gg \text{sLog2Z} \right)
$$
where $\text{Log2YZ} = \text{Log2Y} + \text{Log2Z}$ [S1, unofficial].

For a **LeafNode**, the offset is:
$$
\text{leafOffset} = \left( (x \ \& \ ((1 \ll \text{sLog2X}) - 1)) \ll (\text{Log2Y} + \text{Log2Z}) \right) + \left( (y \ \& \ ((1 \ll \text{sLog2Y}) - 1)) \ll \text{Log2Z} \right) + (z \ \& \ ((1 \ll \text{sLog2Z}) - 1))
$$
where shifts are bitwise left shifts [S1, unofficial].

**Steps:**
1.  **Compute Offset:** Calculate `internalOffset` or `leafOffset` using the respective formula [S1, unofficial].
2.  **Check Child Mask:** Check if the bit at index `internalOffset` in `mChildMask` is off [S1, unofficial].
3.  **Handle Tile:** If the bit is off, the coordinate $(x, y, z)$ lies within a constant tile; return the tile value from `mInternalDAT` at index `internalOffset` and terminate traversal [S1, unofficial].
4.  **Handle Child Node:** If the bit is on, extract the child node from `mInternalDAT` at index `internalOffset` and continue traversal until a zero bit is encountered in an `InternalNode`'s `mChildMask` or a `LeafNode` is reached [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_internal_offset(x, y, z, sLog2X, sLog2Y, sLog2Z, Log2Y, Log2Z):
    # Mask coordinates to block size
    x_local = x & ((1 << sLog2X) - 1)
    y_local = y & ((1 << sLog2Y) - 1)
    z_local = z & ((1 << sLog2Z) - 1)
    # Shift to align bits and combine
    Log2YZ = Log2Y + Log2Z
    offset = ((x_local >> sLog2X) << Log2YZ) + ((y_local >> sLog2Y) << Log2Z) + (z_local >> sLog2Z)
    return offset

def calculate_leaf_offset(x, y, z, sLog2X, sLog2Y, sLog2Z, Log2Y, Log2Z):
    # Mask coordinates to block size
    x_local = x & ((1 << sLog2X) - 1)
    y_local = y & ((1 << sLog2Y) - 1)
    z_local = z & ((1 << sLog2Z) - 1)
    # Pack into offset using left shifts
    offset = (x_local << (Log2Y + Log2Z)) + (y_local << Log2Z) + z_local
    return offset

def check_and_return_node(x, y, z, mChildMask, mInternalDAT, sLog2X, sLog2Y, sLog2Z, Log2Y, Log2Z):
    offset = calculate_internal_offset(x, y, z, sLog2X, sLog2Y, sLog2Z, Log2Y, Log2Z)
    # Check if bit is off (0) or on (1)
    if not (mChildMask & (1 << offset)):
        return mInternalDAT[offset]  # Tile value
    else:
        child_node = mInternalDAT[offset]
        # [G] Standard octree traversal adjusts coordinates relative to the child's origin
        # and recursively calls this function on the child node.
        return child_node
```

**Parameters:**
*   `sLog2X`, `sLog2Y`, `sLog2Z`: Compile-time constants for child block sizes [S1, unofficial].
*   `Log2Y`, `Log2Z`: Derived constants used for bit shifting [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Negative Coordinates:** Bit-wise AND is well-defined for signed integers, and two's complement representation allows these bit operations to work correctly for negative $(x, y, z)$ [S1, unofficial].
*   **Shift Safety:** Bit-wise shifts must be performed on unsigned integers to ensure defined behavior [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** InternalNode offset calculation reduces to three bitwise ANDs, five bit shifts, and two additions at compile time [S1, unofficial]. LeafNode offset calculation reduces to three bitwise ANDs, two left shifts, and two additions [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Extremely fast, avoiding expensive division/multiplication/modulus operations; works for negative coordinates; deterministic performance [S1, unofficial].
*   **Limitations:** Requires compile-time knowledge of block sizes; only applicable to regular hierarchical structures like VDB octrees [S1, unofficial].

## Background
Direct Access Offset Calculation was introduced in the VDB (Voxel Database) system by Ken Museth et al. [S1, unofficial]. It is part of the VDB architecture designed for high-resolution sparse volumes with dynamic topology [S1, unofficial]. The method leverages the height-balanced nature of VDB octrees, where tree depth and branching factors are known at compile time, allowing for level-independent, non-recursive lookup logic [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
