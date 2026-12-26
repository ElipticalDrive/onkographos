# VolumeHDDA

Also called: Hierarchical DDA for Generic Volumes, Hierarchical Digital Differential Analyzer for Volume, Volume Hierarchical DDA (VolumeHDDA), VolumeHDDA (Hierarchical DDA for Volumes), VolumeHDDA< TreeT, RayT, 0 >, ChildLevel>, ChildNodeLevel>

## Overview
VolumeHDDA is a specialized Hierarchical Digital Differential Analyzer for traversing generic volume trees to find active ray segments (time spans) along a ray [S1, S2, unofficial]. It builds on [Hierarchical DDA Traversal](17026-hierarchical-dda-traversal.md) by templating the traversal depth and providing a unified interface for single-segment discovery (`march`) and multi-segment collection (`hits`) [S1, S2, unofficial]. Unlike [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md) which is often specialized for level sets, VolumeHDDA operates on generic tree structures using an accessor to probe node existence and tile activity [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A `RayT` object (providing `valid()`, `setTimes()`, `time()`, `next()`, `maxTime()`), an `AccessorT` (providing `probeConstNode<NodeT>()` and `isValueOn()`), and a `TimeSpanT` object `t` initialized to `(-1, -1)` to track the current active segment [S1, S2, unofficial].
- **Output:** For `march`, a `TimeSpanT` representing the first active segment or `(-1, -1)` if none [S1, S2, unofficial]. For `hits`, `void` that populates a `ListT` container with `TimeSpanT` objects for all active segments [S1, S2, unofficial].

**Data Structures:**
The class `VolumeHDDA<TreeT, RayT, int ChildNodeLevel>` contains:
- `math::DDA<RayT, NodeT::TOTAL> mDDA`: The underlying DDA state for the current node level [S1, S2, unofficial].
- `VolumeHDDA<TreeT, RayT, ChildNodeLevel-1> mHDDA`: The recursive child traverser [S1, S2, unofficial].
- `NodeT`: Defined as `typename ChainT::template Get<ChildNodeLevel>`, where `ChainT` is `typename TreeT::RootNodeType::NodeChainType` [S1, S2, unofficial].
- `LeafT`: Defined as `typename TreeT::LeafNodeType` (used only in the base specialization) [S1, S2, unofficial].
- `TimeSpanT`: Defined as `typename RayT::TimeSpan` [S1, S2, unofficial].

**Parameters:**
- `ChildNodeLevel`: Template argument specifying the entry upper node level for hierarchical ray-marching. The traversal proceeds down to level 0 (leaf level) [S1, S2, unofficial].

**Algorithm:**
The traversal uses a DDA loop to step through nodes [S2, unofficial]. At each step, it checks for child nodes or active tiles [S1, S2, unofficial].
1. **Initialization:** Call `mDDA.init(ray)` [S1, S2, unofficial].
2. **Loop:** Execute `do { ... } while (mDDA.step());` [S1, S2, unofficial].
   a. **Child Node Check:** If `acc.probeConstNode<NodeT>(mDDA.voxel())` is not null:
      - Update ray times: `ray.setTimes(mDDA.time(), mDDA.next())` [S1, S2, unofficial].
      - Recursively call the child HDDA (`mHDDA.march` or `mHDDA.hits`) with the updated ray [S1, S2, unofficial].
      - If `march` returns true, return true immediately [S1, S2, unofficial].
      - If `hits` is used, the child call populates the `times` list [S1, S2, unofficial].
   b. **Active Tile Check:** Else if `acc.isValueOn(mDDA.voxel())` is true:
      - If `t.t0 < 0` (start of new segment), set `t.t0 = mDDA.time()` [S1, S2, unofficial].
   c. **Inactive Tile Check:** Else if `t.t0 >= 0` (end of active segment):
      - Set `t.t1 = mDDA.time()` [S1, S2, unofficial].
      - If `t.valid()` (both `t0` and `t1` are set):
        - For `march`: Return `true` [S1, S2, unofficial].
        - For `hits`: Push `t` to `times` list [S1, S2, unofficial].
      - Reset `t.set(-1, -1)` [S1, S2, unofficial].
3. **Finalization:** After the loop, if `t.t0 >= 0` (ray ended inside an active segment), set `t.t1 = mDDA.maxTime()` [S1, S2, unofficial].
4. **Return:** For `march`, return the `TimeSpanT` object `t` [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class DDA:
    """Minimal DDA state matching the OpenVDB interface [G]."""
    def __init__(self, ray, log2dim):
        self.ray = ray
        self.log2dim = log2dim
        self.voxel = None
        self.t = 0.0
        self.t_next = 0.0
        self.t_max = ray.maxTime()

    def init(self, ray):
        self.ray = ray
        self.voxel = ray.origin() // (1 << self.log2dim)
        self.t = 0.0
        self.t_next = 0.0
        self.step_dir = [1, 1, 1]
        self.delta = [1.0 / abs(ray.dir()[i]) if ray.dir()[i] != 0 else float('inf') for i in range(3)]
        self._advance()

    def _advance(self):
        min_t = float('inf')
        for i in range(3):
            if self.delta[i] != float('inf'):
                t = self.t + self.delta[i]
                if t < min_t:
                    min_t = t
        self.t_next = min_t

    def step(self):
        if self.t_next >= self.t_max:
            return False
        self.t = self.t_next
        self._advance()
        return True

    def voxel(self): return self.voxel
    def time(self): return self.t
    def next(self): return self.t_next
    def maxTime(self): return self.t_max

class TimeSpan:
    def __init__(self, t0, t1):
        self.t0 = t0
        self.t1 = t1
    def valid(self): return self.t0 >= 0 and self.t1 >= 0
    def set(self, t0, t1):
        self.t0 = t0
        self.t1 = t1

class VolumeHDDA:
    def __init__(self, ChildNodeLevel, NodeT):
        self.ChildNodeLevel = ChildNodeLevel
        self.NodeT = NodeT
        if ChildNodeLevel > 0:
            self.mHDDA = VolumeHDDA(ChildNodeLevel - 1, None)
        self.mDDA = DDA(None, 0)

    def init(self, ray):
        self.mDDA.init(ray)

    def step(self):
        return self.mDDA.step()

    def voxel(self):
        return self.mDDA.voxel()

    def time(self):
        return self.mDDA.time()

    def next(self):
        return self.mDDA.next()

    def maxTime(self):
        return self.mDDA.maxTime()

    def march(self, ray, acc, t):
        self.init(ray)
        while True:
            if not self.step():
                break
            if acc.probeConstNode(self.voxel(), self.NodeT) is not None:
                ray.setTimes(self.time(), self.next())
                if self.mHDDA.march(ray, acc, t):
                    return t
            elif acc.isValueOn(self.voxel()):
                if t.t0 < 0:
                    t.t0 = self.time()
            elif t.t0 >= 0:
                t.t1 = self.time()
                if t.valid():
                    return t
                t.set(-1, -1)
        if t.t0 >= 0:
            t.t1 = self.maxTime()
        return t

    def hits(self, ray, acc, times, t):
        self.init(ray)
        while True:
            if not self.step():
                break
            if acc.probeConstNode(self.voxel(), self.NodeT) is not None:
                ray.setTimes(self.time(), self.next())
                self.mHDDA.hits(ray, acc, times, t)
            elif acc.isValueOn(self.voxel()):
                if t.t0 < 0:
                    t.t0 = self.time()
            elif t.t0 >= 0:
                t.t1 = self.time()
                if t.valid():
                    times.push_back(t)
                t.set(-1, -1)
        if t.t0 >= 0:
            t.t1 = self.maxTime()

class VolumeHDDALeaf(VolumeHDDA):
    """Specialization for ChildNodeLevel = 0 [S1, S2, unofficial]."""
    def __init__(self):
        super().__init__(0, None)

    def march(self, ray, acc, t):
        self.init(ray)
        while True:
            if not self.step():
                break
            if acc.probeConstNode(self.voxel(), 0) is not None or acc.isValueOn(self.voxel()):
                if t.t0 < 0:
                    t.t0 = self.time()
            elif t.t0 >= 0:
                t.t1 = self.time()
                if t.valid():
                    return t
                t.set(-1, -1)
        if t.t0 >= 0:
            t.t1 = self.maxTime()
        return t

    def hits(self, ray, acc, times, t):
        self.init(ray)
        while True:
            if not self.step():
                break
            if acc.probeConstNode(self.voxel(), 0) is not None or acc.isValueOn(self.voxel()):
                if t.t0 < 0:
                    t.t0 = self.time()
            elif t.t0 >= 0:
                t.t1 = self.time()
                if t.valid():
                    times.push_back(t)
                t.set(-1, -1)
        if t.t0 >= 0:
            t.t1 = self.maxTime()
```

**Edge Cases and Pitfalls:**
- **Time Span Management:** The `TimeSpanT` `t` is initialized to `(-1, -1)`. `t.t0` marks the start of an active segment, `t.t1` marks the end. If an inactive tile is hit after an active segment, the segment is closed. If the ray ends while still in an active segment (`t.t0 >= 0` after loop), `t.t1` is set to `maxTime()` [S1, S2, unofficial].
- **Ray Validity:** The public `march` method checks `ray.valid()` before calling the internal recursive `march` [S1, S2, unofficial].
- **Base Case:** The specialization for `ChildNodeLevel = 0` treats leaf nodes and active tiles as the termination condition for recursion, stepping through leaf voxels directly [S1, S2, unofficial].

## Subtopics

### [HDDA Iterator Reorganization](5239-hdda-iterator-reorganization.md)
A reorganization of Hierarchical Data-Driven Approach (HDDA) iterators that separates the traversal of all active values from the traversal of only leaf voxels, enabling tile-skipping for leaf-specific operations. It sets itself apart from its parent [VolumeHDDA](2353-volumehdda.md) by providing a specialized leaf-only traversal path that avoids processing active coarse tiles, addressing the latent mis-indexing bugs that occurred when callers assumed the previous single iterator yielded only leaf voxels.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficiently handles sparse volumes by skipping empty coarse nodes. Provides a generic interface for any tree structure [S1, S2, unofficial].
- **Limitations:** Requires a compatible `AccessorT` and `RayT` interface. The recursion depth is limited by the tree hierarchy [S1, S2, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
VolumeHDDA is part of the OpenVDB library, specifically in the `openvdb::math` namespace [S1, S2, S3, unofficial]. It is designed to work with OpenVDB's tree structure, which uses a chain of node types from root to leaf [S1, S2, unofficial]. The class is templated to allow customization of the traversal depth and the underlying tree and ray types [S1, S2, unofficial]. It is used for ray intersection tests against generic volumes, finding active tiles or leaf nodes along a ray [S1, S2, S3, unofficial].

## Sources
[S1] OpenVDB: openvdb/math/DDA.h Source File, https://academysoftwarefoundation.github.io/openvdb/DDA_8h_source.html, fetched 2026-10-24 (unofficial)
[S2] OpenVDB: openvdb/math/DDA.h Source File, https://www.openvdb.org/documentation/doxygen/DDA_8h_source.html, fetched 2026-10-26 (unofficial)
[S3] GitHub - openvdbdev/openvdb, https://github.com/openvdbdev/openvdb, fetched 2026-10-27 (unofficial)
