# Point Generation from Voxel Grid

Also called: PointGenerator, Voxel to Point Conversion

## Overview
This method converts active voxels from a voxel tree into a discrete set of 3D points for rendering or simulation [S1, unofficial]. It differs from full active-voxel iteration by implementing a subsampling strategy when the number of active voxels in a leaf node exceeds a specified limit, ensuring bounded output size per leaf [S1, unofficial].

## How it works
**Inputs:**
*   Voxel tree structure with leaf nodes and active voxel iterators [S1, unofficial].
*   Coordinate transform object mapping voxel indices to world coordinates [S1, unofficial].
*   `voxelsPerLeaf`: The maximum number of points to generate per leaf node, defaulting to `TreeType::LeafNodeType::NUM_VOXELS` [S1, unofficial].

**Outputs:**
*   `mPoints`: A flat array storing interleaved XYZ coordinates, with size $N \times 3$ where $N$ is the total number of generated points [S1, unofficial].
*   `mIndices`: An array storing point indices, with size equal to the number of generated points [S1, unofficial].

**Data Structures:**
*   `std::vector<GLfloat> mPoints`: Stores point positions [S1, unofficial].
*   `std::vector<GLuint> mIndices`: Stores point indices [S1, unofficial].
*   `std::vector<openvdb::Coord> coords`: Temporary buffer for collecting voxel coordinates within a leaf [S1, unofficial].

**Steps:**
1. Iterate over leaf nodes in parallel [S1, unofficial].
2. For each leaf node, retrieve the leaf and its active voxel iterator, then obtain the active voxel count (`activeVoxels`) [S1, unofficial].
3. If `activeVoxels <= voxelsPerLeaf`, iterate through all active voxels, transform their indices to world space, and insert each as a point [S1, unofficial].
4. If `activeVoxels > voxelsPerLeaf` and `voxelsPerLeaf == 1`, insert only the position of the first active voxel [S1, unofficial].
5. If `activeVoxels > voxelsPerLeaf` and `voxelsPerLeaf > 1`, collect all active voxel coordinates into a vector [S1, unofficial]. Insert the first and last coordinates [S1, unofficial]. Calculate the sampling stride $r = \lfloor \text{voxelsPerLeaf} / \text{activeVoxels} \rfloor$ [S1, unofficial]. Iterate $i$ from $1$ to $\text{voxelsPerLeaf}-3$ (matching the source loop bound $i < \text{voxelsPerLeaf}-2$), inserting coordinates at index $i \times r$ [S1, unofficial].

**Formulas:**
$r = \lfloor \text{voxelsPerLeaf} / \text{activeVoxels} \rfloor$, where $r$ is the sampling stride, $\text{voxelsPerLeaf}$ is the maximum points per leaf, and $\text{activeVoxels}$ is the count of active voxels in the current leaf [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_points(tree, transform, voxels_per_leaf):
    mPoints = []
    mIndices = []
    for leaf in tree.leaf_nodes():
        active_count = leaf.on_voxel_count()
        index = 0
        it = leaf.active_voxel_iterator()

        if active_count <= voxels_per_leaf:
            while it.has_next():
                pos = transform.indexToWorld(it.get_coord())
                mPoints.extend(pos)
                mIndices.append(index)
                index += 1
                it.next()
        elif voxels_per_leaf == 1:
            pos = transform.indexToWorld(it.get_coord())
            mPoints.extend(pos)
            mIndices.append(index)
            index += 1
        else:
            coords = []
            while it.has_next():
                coords.append(it.get_coord())
                it.next()

            pos = transform.indexToWorld(coords[0])
            mPoints.extend(pos)
            mIndices.append(index)
            index += 1

            pos = transform.indexToWorld(coords[active_count - 1])
            mPoints.extend(pos)
            mIndices.append(index)
            index += 1

            stride = voxels_per_leaf // active_count
            for i in range(1, voxels_per_leaf - 2):
                idx = i * stride
                pos = transform.indexToWorld(coords[idx])
                mPoints.extend(pos)
                mIndices.append(index)
                index += 1
    return mPoints, mIndices
```

**Parameters:**
*   `voxelsPerLeaf`: Default value is `TreeType::LeafNodeType::NUM_VOXELS` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stride Zero/One:** When `activeVoxels > voxelsPerLeaf`, the sampling uses the first, last, and regularly spaced intermediate points [S1, unofficial]. If `activeVoxels` is small relative to `voxelsPerLeaf`, the stride $r$ might be 0 or 1, potentially causing duplicate points or insufficient coverage, though the loop bounds mitigate some issues [S1, unofficial].

## Operating characteristics
*   **Parallelization:** Leaf iteration is parallelized using `tbb::parallel_for` [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] AcademySoftwareFoundation/openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
