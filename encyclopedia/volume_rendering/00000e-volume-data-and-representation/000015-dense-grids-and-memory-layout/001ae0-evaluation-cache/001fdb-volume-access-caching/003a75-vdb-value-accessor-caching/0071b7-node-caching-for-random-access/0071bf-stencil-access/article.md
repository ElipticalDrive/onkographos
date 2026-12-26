# Stencil Access

Also called: Combined Sequential and Random Stencil, VDB Stencil Iterator

## Overview
Stencil Access provides efficient evaluation of a local neighborhood (support stencil) of grid points for Finite Difference computations, interpolation, or filtering [S1, unofficial]. It sets itself apart from sibling methods like DT-Grid and H-RLE by combining a single sequential iterator for the stencil center with accelerated random access via an `Accessor` (see [Node Caching for Random Access](22341-node-caching-for-random-access.md)), rather than grouping multiple sequential iterators [S1, unofficial]. This approach avoids the linear overhead scaling with stencil size found in those alternatives, amortizing retrieval costs through cache reuse [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A linear `offset` identifying the center point's position within a node's bit mask [S1, unofficial]; the node's signed origin $(x_0, y_0, z_0)$ [S1, unofficial]; the node's dimension logarithms $\text{sLog2Y}$ and $\text{sLog2Z}$ [S1, unofficial].
*   **Outputs:** Global coordinates $(x, y, z)$ of the stencil center [S1, unofficial]; values for all stencil points via the `Accessor` [S1, unofficial].

**Data Structures:**
*   **Iterator:** A sequential iterator over the node's bit mask that yields the `offset` for the center point [S1, unofficial].
*   **Accessor:** An instance of the node caching accessor used to retrieve values at arbitrary global coordinates [S1, unofficial].

**Numbered Steps:**
1. Initialize a single sequential iterator to traverse the active voxels or tiles of the current node [S1, unofficial].
2. The iterator defines the location of the center point and provides the linear `offset` [S1, unofficial].
3. Derive the global coordinates $(x, y, z)$ of the center point using bitwise operations on the `offset` [S1, unofficial].
4. Use an `Accessor` (node caching) to provide accelerated random access to the remaining stencil points [S1, unofficial].
5. For very large stencils (e.g., convolution), employ multiple `Accessor` instances, each associated with a compact subset of the stencil, to decrease `LeafNode` cache misses [S1, unofficial].

**Formulas:**
$$x = x_0 + (\text{offset} \gg \text{sLog2Y} + \text{sLog2Z})$$
$$n = \text{offset} \ \& \ ((1 \ll \text{sLog2Y} + \text{sLog2Z}) - 1)$$
$$y = y_0 + (n \gg \text{sLog2Z})$$
$$z = z_0 + (n \ \& \ (1 \ll \text{sLog2Z}) - 1)$$
where $\text{offset}$ is the linear index within the bit mask, $\text{sLog2Y}$ and $\text{sLog2Z}$ are the base-2 logarithms of the node's Y and Z dimensions, and $n$ is an intermediate variable holding the lower bits of the offset [S1, unofficial].

**Parameters:**
*   $(x_0, y_0, z_0)$: The signed origin of the node. Encoded in `mFlags` for `LeafNodes` and in `mX, mY, mZ` for `InternalNodes` [S1, unofficial].
*   $\text{sLog2Y}, \text{sLog2Z}$: Compile-time constants representing the logarithm of the node width, height, and depth [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Large Stencils:** A single `Accessor` may cause frequent `LeafNode` cache misses for very large stencils, triggering expensive tree traversals. Partition the stencil into compact subsets and use multiple `Accessor` instances to mitigate this [S1, unofficial].
*   **Coordinate Derivation:** The bitwise operations rely on the linear offset uniquely identifying the iterator's position within the node's bit mask [S1, unofficial].
*   **Node Origin:** The origin $(x_0, y_0, z_0)$ must be correctly retrieved from the node's metadata based on its type (`mFlags` for `LeafNodes`, `mX, mY, mZ` for `InternalNodes`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_stencil_center_global_coords(offset, x0, y0, z0, sLog2Y, sLog2Z):
    x = x0 + (offset >> (sLog2Y + sLog2Z))
    n = offset & ((1 << (sLog2Y + sLog2Z)) - 1)
    y = y0 + (n >> sLog2Z)
    z = z0 + (n & ((1 << sLog2Z) - 1))
    return (x, y, z)

def access_stencil(center_offset, node_origin, accessor, stencil_offsets, sLog2Y, sLog2Z):
    x0, y0, z0 = node_origin
    cx, cy, cz = compute_stencil_center_global_coords(
        center_offset, x0, y0, z0, sLog2Y, sLog2Z
    )
    values = []
    for dx, dy, dz in stencil_offsets:
        nx = cx + dx
        ny = cy + dy
        nz = cz + dz
        val = accessor.getValue(nx, ny, nz)
        values.append(val)
    return values
```

## Operating characteristics
*   **Complexity:** Constant-time complexity for stencil access, amortizing overhead via cache reuse [S1, unofficial].
*   **Performance:** In practice, VDB amortizes the overhead of retrieving multiple stencil elements through cache reuse, whereas DT-Grid and H-RLE suffer from overhead scaling linearly with stencil size due to multiple iterator synchronization [S1, unofficial].
*   **Strengths:** Efficient for both sequential and random stencil access; suitable for Finite Difference computations, interpolation, and filtering [S1, unofficial].
*   **Limitations:** Performance degrades for very large stencils if not partitioned into multiple `Accessor` instances [S1, unofficial].

## Background
Stencil access is a fundamental requirement for Finite Difference (FD) computations, which approximate differential operators with discrete differences of grid values in a local neighborhood [S1, unofficial]. Common applications include interpolation and filtering with convolution kernels [S1, unofficial]. The VDB method was introduced to address the limitations of prior approaches like DT-Grid and H-RLE, which grouped multiple sequential iterators and caused linear overhead scaling with stencil size [S1, unofficial]. VDB's approach leverages its sparse volume representation and node caching to provide a more efficient solution [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
