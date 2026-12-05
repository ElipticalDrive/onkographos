# Morphological Dilation via Bit-Parallel Leaf Influence

Also called: Hierarchical bit-parallel dilation, Leaf-level Neighbor Influence Masks [S1, unofficial]

## Overview
This method expands the topology of a sparse voxel grid by determining which leaf nodes must be materialized based on the active voxels within existing leaves, using bitwise operations on packed occupancy masks to avoid expensive tree traversals [S1, unofficial]. It sets itself apart from dense grid morphological operations by operating directly on the sparse hierarchy's leaf structure, and from other sparse methods by decoupling topological expansion (which leaf nodes exist) from voxel-level population (which voxels are active) to minimize global memory contention [S1, unofficial].

## How it works
**Inputs:**
- Source sparse voxel grid (compliant with NanoVDB specification) [S1, unofficial].
- Dilation radius $r$ (typically $r=1$ for a $3 \times 3 \times 3$ stencil) [S1, unofficial].

**Outputs:**
- Dilated sparse voxel grid topology (updated `upperMasks` and `lowerMasks`) [S1, unofficial].
- Dilated voxel values (via separate sidecar update, not detailed here) [S1, unofficial].

**Data Structures:**
- `Mask<3>`: An 8x8x8 voxel occupancy mask bit-packed into eight `uint64_t` variables [S1, unofficial].
- `Mask<4>`: A 16x16x16 leaf-node occupancy mask (representing the children of a lower internal node) bit-packed into 16 `uint64_t` variables [G].
- `offsetMasks`: An array of 27 `Mask<4>` bitmaps, one for each neighbor offset in a $3 \times 3 \times 3$ stencil.
- `resultMasks`: An array of 27 `Mask<4>` bitmaps, one for the central lower node and one for each of its 26 neighbors.

**Steps:**

1.  **Leaf-Level Neighbor Influence Mask Computation:**
    For each leaf node, a single CUDA thread determines if its active voxels require materializing any of its 26 leaf neighbors [S1, unofficial].
    - For a standard $3 \times 3 \times 3$ box dilation ($r=1$), the influence is confined to the immediate $3 \times 3 \times 3$ cluster of leaf neighbors [S1, unofficial].
    - Compute a 27-bit influence mask per leaf. This is done by combining slices of the `Mask<3>` via bitwise OR and isolating the "faces" of the 8x8x8 volume via bitwise AND with predetermined masks. A bit set in the 27-bit mask indicates that the corresponding neighbor leaf node must be materialized [S1, unofficial].
    - Note: For any stencil with radius $r \le 8$, the influence of an 8x8x8 leaf node is strictly confined to its immediate $3 \times 3 \times 3$ cluster of leaf neighbors [S1, unofficial].

2.  **Leaf-Major to Tap-Major Transposition:**
    To avoid high contention from irregular atomic updates, transpose the influence masks from shared memory [S1, unofficial].
    - **Leaf-Major (Scatter):** Each leaf thread updates 27 "taps" (neighbor offsets) [S1, unofficial].
    - **Tap-Major (Gather):** The lower internal node computes 27 uniform spatial shifts [S1, unofficial].
    - Transpose the grid-of-stencils (leaf-major) into a stencil-of-grids (tap-major). Each grid is encoded as a `Mask<4>` [S1, unofficial].
    - At the warp level, use `CUB::WarpReduce` to aggregate influence bits across lanes. Tally the "votes" of 32 leaves into a single bit-parallel write to produce the `offsetMasks` [S1, unofficial]. These `offsetMasks` represent the collective topological footprint of the lower internal node for every neighbor offset [S1, unofficial].

3.  **Warp-Collective Stencil Convolution:**
    Combine the 27 `offsetMask` bitmaps to compute the leaf nodes that should be marked active [S1, unofficial].
    - Implement a warp-level operator `MaskShift`: a 3-dimensional bit shift on a `Mask<4>` with compile-time signed shift distances. This uses warp-level shuffle and rotation instructions to exploit bit-level parallelism [S1, unofficial].
    - Accumulate the result by shifting each `offsetMask` by its own tap offset $(dx, dy, dz)$ and combining the shifted masks with a bitwise OR. A bit set at leaf slot $i$ of tap $(dx, dy, dz)$ indicates that slot $i + (dx, dy, dz)$ must be materialized [S1, unofficial].
    - Bits displaced past the $16^3$ extent of the lower node are accumulated into the mask of the corresponding neighboring lower node [S1, unofficial].
    - The kernel yields 27 `resultMasks`: one for the central lower node and one for each of its 26 neighbors [S1, unofficial].

4.  **Global Atomic Merging:**
    Commit the 27 resulting neighbor masks to global scratchpads [S1, unofficial].
    - For any `resultMask` containing active bits, the thread probes the `dilatedRoot` to find the target tile [S1, unofficial].
    - Use `atomicOr` to update `upperMasks` and `lowerMasks` in the global scratchpads. This "blackboard" approach allows thousands of threads to concurrently contribute to the new topology, which is then finalized via a prefix-sum pipeline [S1, unofficial].

5.  **Voxel Mask Reconstruction:**
    After the topology is established, reconstruct the active voxel masks [S1, unofficial].
    - Every leaf node composes its `valueMask` (a bit-encoded `Mask<3>`) by fetching the `valueMasks` of neighboring leaf nodes from the source topology and combining them with bit-parallel shifts [S1, unofficial].

**Formula:**
For a standard $3 \times 3 \times 3$ box dilation, the 27-bit influence mask $M_{\text{leaf}}$ is computed as:
$$M_{\text{leaf}} = \bigvee_{s \in \text{slices}} (M_{\text{leaf}}[s] \lor \text{OR\_slice}) \ \& \ \text{FaceMask}_{\text{predetermined}}$$
where $M_{\text{leaf}}[s]$ are the eight `uint64_t` words of `Mask<3>`, $\lor$ denotes bitwise OR, $\&$ denotes bitwise AND, and $\text{FaceMask}_{\text{predetermined}}$ isolates the boundary faces of the $8 \times 8 \times 8$ volume [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_leaf_influence_mask(leaf_mask: list[int]) -> int:
    # leaf_mask: Mask<3>, 8x8x8 voxel occupancy packed into eight uint64_t variables [S1, unofficial].
    # For a standard 3x3x3 box dilation, combine slices via bitwise OR and isolate faces via bitwise AND with predetermined masks to yield a 27-bit influence mask per leaf [S1, unofficial].
    influence = 0
    # Predetermined masks for isolating faces of the 8x8x8 volume [G]
    face_masks = [0] * 27
    for neighbor_idx in range(27):
        # Check if active voxels in the leaf contribute to neighbor_idx
        # This involves shifting and masking the leaf_mask slices according to the 3x3x3 stencil geometry [G]
        if any(leaf_mask[s] & face_masks[neighbor_idx] for s in range(8)):
            influence |= (1 << neighbor_idx)
    return influence

def transpose_and_aggregate(leaf_influence_masks: list[int]) -> list[int]:
    # Transpose leaf-major influence stencils to tap-major offset masks in shared memory [S1, unofficial].
    # Each leaf thread updates 27 taps (neighbor offsets) in leaf-major scatter [S1, unofficial].
    # Transpose into a stencil-of-grids (tap-major) where each grid is encoded as a Mask<4> [S1, unofficial].
    # At warp level, aggregate influence bits across lanes, tallying votes of 32 leaves into a single bit-parallel write to produce offsetMasks [S1, unofficial].
    offset_masks = [0] * 27
    for leaf_idx, influence in enumerate(leaf_influence_masks):
        for tap_idx in range(27):
            tap_bit = (influence >> tap_idx) & 1
            # Simulate warp-level reduction across 32 leaves
            offset_masks[tap_idx] |= (tap_bit << (leaf_idx % 32))
    return offset_masks

def warp_collective_stencil_convolution(offset_masks: list[int]) -> list[int]:
    # Combine 27 offsetMask bitmaps to compute active leaf nodes [S1, unofficial].
    # Use a warp-level operator MaskShift: a 3-dimensional bit shift on a Mask<4> with compile-time signed shift distances using shuffle/rotation [S1, unofficial].
    result_masks = [0] * 27
    # Tap offsets for 3x3x3 stencil: (-1,-1,-1) to (1,1,1) [G]
    tap_offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for tap_idx, (dx, dy, dz) in enumerate(tap_offsets):
        # Shift each offsetMask by its tap offset and combine with bitwise OR [S1, unofficial].
        # MaskShift performs 3D bit shift on Mask<4> [G]
        shifted = mask_shift(offset_masks[tap_idx], dx, dy, dz)
        # Bits displaced past the 16^3 extent of the lower node are accumulated into the mask of the corresponding neighboring lower node [S1, unofficial].
        for neighbor_idx in range(27):
            neighbor_bits = extract_neighbor_bits(shifted, neighbor_idx)
            result_masks[neighbor_idx] |= neighbor_bits
    return result_masks

def mask_shift(mask: int, dx: int, dy: int, dz: int) -> int:
    # 3-dimensional bit shift on Mask<4> with compile-time signed shift distances [S1, unofficial].
    # Uses warp-level shuffle and rotation instructions to exploit bit-level parallelism [S1, unofficial].
    # Implemented here as a logical shift for clarity [G]
    shift_amount = (dx * 16 * 16 + dy * 16 + dz)
    return (mask << shift_amount) if shift_amount >= 0 else (mask >> -shift_amount)

def extract_neighbor_bits(mask: int, neighbor_idx: int) -> int:
    # Extract bits corresponding to the neighbor_idx slot from the shifted mask [G]
    slot_size = 16 * 16 * 16
    return (mask >> (neighbor_idx * slot_size)) & ((1 << slot_size) - 1)

def global_atomic_merging(result_masks: list[int], dilated_root: object, scratchpads: dict) -> None:
    # Commit the 27 resulting neighbor masks to global scratchpads [S1, unofficial].
    for neighbor_idx, result_mask in enumerate(result_masks):
        if result_mask != 0:
            # For any mask with active bits, probe the dilatedRoot to find the target tile [S1, unofficial].
            target_tile = find_target_tile(dilated_root, neighbor_idx) # Not given in sources [G]
            # Use atomicOr to update upperMasks and lowerMasks [S1, unofficial].
            scratchpads[target_tile].upperMasks |= result_mask
            scratchpads[target_tile].lowerMasks |= result_mask

def voxel_mask_reconstruction(source_grid: object, dilated_topology: object) -> object:
    # Voxel mask reconstruction: every leaf node composes its valueMask (bit-encoded Mask<3>) by fetching valueMasks of neighboring leaf nodes from the source topology and combining them with bit-parallel shifts [S1, unofficial].
    for leaf in dilated_topology.leaves():
        neighbor_masks = fetch_neighbor_value_masks(source_grid, leaf) # Not given in sources [G]
        leaf.value_mask = combine_value_masks(neighbor_masks) # Not given in sources [G]
    return dilated_topology
```

**Parameters:**
- Dilation radius $r$: Typically 1 ($3 \times 3 \times 3$ stencil). For $r \le 8$, influence is confined to immediate $3 \times 3 \times 3$ leaf neighbors [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Bit-packing relies on exact `uint64_t` alignment and shift operations [S1, unofficial].
- Boundaries: Bits displaced past the $16^3$ extent of a lower node must be correctly accumulated into the mask of the corresponding neighboring lower node [S1, unofficial].

## Subtopics

### [Sparse Filtering (Smooth, Correlate, Morphology)](20129-sparse-filtering-smooth-correlate-morphology.md)
General sparse filtering operations. Choose when you need smoothing or correlation, not just topological dilation.

### [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md)
General sparse morphological operations. Choose this as the parent method; this article is a specific GPU-optimized implementation of dilation within that framework.

## Operating characteristics
- **Time Complexity:** Dominated by the leaf-level influence computation and the global atomic merging. The bit-parallel nature reduces the constant factor significantly compared to tree traversals [S1, unofficial].
- **Memory Complexity:** Requires scratchpads for `upperMasks` and `lowerMasks` during the atomic merging phase. The `offsetMasks` and `resultMasks` are held in shared memory or registers during warp-level processing [S1, unofficial].
- **Measured Performance:** Topological updates typically complete in less time than streaming the data payload through memory, allowing for a separate sidecar update operator [S1, unofficial].
- **Strengths:** Avoids expensive tree traversals for neighbor access. Decouples topology from voxel population. Efficient use of GPU parallelism via warp-level operations [S1, unofficial].
- **Limitations:** Requires significant shared memory for the transposition step. Atomic operations can cause contention if not managed carefully (mitigated by the tap-major transposition) [S1, unofficial].
- **When to use:** When performing morphological dilation on large sparse voxel grids on a GPU, especially when the dilation radius is small ($r \le 8$) [S1, unofficial].
- **When not to use:** For dense grids (use dense convolution), or for very large dilation radii where the influence extends beyond immediate leaf neighbors (requires different handling) [S1, unofficial].

## Background
This method was introduced in the context of dynamic GPU sparse grids and voxel-sequential processing, specifically for the NanoVDB specification [S1, unofficial]. It addresses the challenge of expanding sparse grid topology efficiently on GPUs by leveraging bit-parallel operations and hierarchical processing [S1, unofficial]. The GPU-optimized implementation separates topological updates from data payload streaming [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
