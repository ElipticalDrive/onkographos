# HDDA Iterator Reorganization
Also called: HDDAActiveValueIterator, HDDAIterators, HDDALeafVoxelIterator

## Overview
A reorganization of Hierarchical Data-Driven Approach (HDDA) iterators that separates the traversal of all active values from the traversal of only leaf voxels, enabling tile-skipping for leaf-specific operations [S1, unofficial]. It sets itself apart from its parent [VolumeHDDA](2353-volumehdda.md) by providing a specialized leaf-only traversal path that avoids processing active coarse tiles, addressing the latent mis-indexing bugs that occurred when callers assumed the previous single iterator yielded only leaf voxels [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A hierarchical grid structure containing active values at various node levels (coarse tiles and leaf voxels) [S1, unofficial].
- Output: A sequence of coordinates and values. `HDDAActiveValueIterator` yields all active values (tiles and leaves); `HDDALeafVoxelIterator` yields only active leaf voxels [S1, unofficial].

**Data Structures:**
Both iterators are aliases over a single implementation class: `HDDAValueIteratorImpl<AccT, ScalarT, bool LeafOnly>` [S1, unofficial].
- `AccT`: Accessor type.
- `ScalarT`: Scalar value type.
- `LeafOnly`: A compile-time boolean gate [S1, unofficial]. When `LeafOnly` is `false`, the iterator yields all active values (including coarse tiles) [S1, unofficial]. When `LeafOnly` is `true`, the iterator skips active tiles [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** Create an instance of `HDDAValueIteratorImpl` with `LeafOnly` set to `false` for `HDDAActiveValueIterator` or `true` for `HDDALeafVoxelIterator` [S1, unofficial].
2. **Traversal Loop:** The core advancement uses a bounded `for (pass < 3)` level-realign loop instead of three unrolled `getDim`/level-update passes, collapsing to a single descent in the common level-aligned case [S1, unofficial].
3. **Segment Advancement (`nextSegment`):** Uses predicated `TimeSpan` setters instead of an `if/else` ladder; only the "active region ended" break remains a real branch, reducing warp divergence [S1, unofficial].
4. **Yielding:** If `LeafOnly` is `true`, the iterator skips active coarse tiles (`getDim > 1`) in a single coarse HDDA step, yielding only leaf voxels (`getDim == 1`) [S1, unofficial]. If `LeafOnly` is `false`, it yields every active value node; callers must branch on `getDim()` to distinguish tiles from leaves [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- `LeafOnly`: Compile-time boolean. `true` for leaf-only traversal, `false` for all active values [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Mis-indexing on tile-bearing grids:** Previously, callers indexing per-leaf-voxel buffers (like `gridScalars`) walked tiles they never needed, causing latent mis-indexing [S1, unofficial]. The leaf iterator fixes this by skipping tiles entirely [S1, unofficial].
- **Warp Divergence:** The `nextSegment` optimization reduces divergence by using predicated setters, but the "active region ended" break remains a branch [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class HDDAValueIteratorImpl:
    def __init__(self, grid, leaf_only: bool):
        self.grid = grid
        self.leaf_only = leaf_only
        self.current_node = grid.begin_active_value()  # [G] Standard iterator initialization
        self.pass_count = 0

    def __iter__(self):
        return self

    def __next__(self):
        while self.current_node is not None:
            # nextVoxel optimization: bounded level-realign loop
            self.pass_count = 0
            while self.pass_count < 3:
                if self.current_node.level_is_aligned():  # [G] Checks if current node level matches expected traversal level
                    break
                self.current_node.realign_level()  # [G] Moves up or down the tree to align levels
                self.pass_count += 1

            current_dim = self.current_node.getDim()

            # LeafOnly gate: skips active coarse tiles in a single coarse HDDA step
            if self.leaf_only and current_dim > 1:
                self.current_node = self.current_node.next()  # [G] Advances to next active value
                continue

            # Yield active value (tile or leaf)
            yield self.current_node.getCoord(), self.current_node.getValue()

            # nextSegment optimization: predicated TimeSpan setters
            # Only "active region ended" remains a real branch
            self.current_node = self.current_node.next()  # [G] Advances to next segment/voxel
```

## Subtopics

### OpenVDB Tree vs Value Iteration
OpenVDB provides two distinct iterators: one for traversing tree topology nodes (`cbeginNode`) and one for traversing all value-carrying elements (`cbeginValueAll`) [S2, unofficial]. The node traversal initializes with `grid->tree().cbeginNode()`, loops while valid, extracts bounding box, world center, and depth, and uses `nodeDepth` (0=Root/Red, 1=Level1/Green, 2=Level2/Blue, 3=Leaf/White) for visualization coloring [S2, unofficial]. The value traversal initializes with `grid->cbeginValueAll()`, loops while valid, extracts world coordinates, and checks `iter.isValueOn()` [S2, unofficial]. Using `cbeginValueAll` for visualization renders all implicitly allocated tile nodes, not just active voxels, leading to dense point clouds that misrepresent the actual sparse data density [S2, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Performance:** The leaf-only iterator is the single biggest performance lever for ray-marching kernels like `ray_implicit_intersection` by skipping active coarse tiles [S1, unofficial].
- **Strengths:** Eliminates latent mis-indexing on tile-bearing grids; reduces warp divergence via predicated setters; simplifies caller code by separating tile and leaf traversal [S1, unofficial].
- **Limitations:** Requires compile-time specialization; not suitable for operations that need to process coarse tiles (e.g., `VoxelsAlongRays` intentionally walks all active values) [S1, unofficial].
- **Blast Radius:** The iterators are public API reached by `ray_implicit_intersection`, `uniform_ray_samples`, `voxels_along_rays`, and `segments_along_rays` [S1, unofficial].

## Background
The reorganization was inspired by Efty's 'branchless getValue' work in NanoVDB and aimed to apply similar principles to the ray-marching kernels in OpenVDB [S1, unofficial]. It was introduced in the `ray_implicit_intersection` improvements PR [S1, unofficial]. The change addresses issues where the previous `HDDAVoxelIterator` yielded active values at any node level, forcing callers to branch on `getDim()` to distinguish between tiles and leaves, which led to inefficiencies and bugs [S1, unofficial].

## Sources
[S1] `ray_implicit_intersection` improvements, https://github.com/openvdb/fvdb-core/pull/663, fetched 2026-10-25 (unofficial)
[S2] Question/doubt about VDB allocation, https://github.com/fzi-forschungszentrum-informatik/vdb_mapping/issues/2, fetched 2026-10-27 (unofficial)
