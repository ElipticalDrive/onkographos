# Leaf Consideration (Occlusion and Hit Recording)

Also called: LeafNode.IsCompletelyOccluded, Sub-node Iteration and AABB Construction, Voxel Hit Detection in Leaf Nodes

## Overview
This method processes a leaf node intersected by a ray during sparse voxel octree traversal [S1, unofficial]. It handles two structural cases: a pure leaf node with no further subdivision, and a leaf node containing 64 sub-nodes [S1, unofficial]. The method determines occlusion status, records the closest hit point and normal, and optionally counts all occluded voxels within the node's extent [S1, unofficial]. It serves as the termination condition for the ray traversal, providing the precise intersection data required for shading or pathfinding logic [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
- `LeafNode`: The current leaf node being processed, containing bounds, address, and flags [S1, unofficial].
- `RayState`: Contains `RayOrigin`, `OriginalRayDirection`, and `RaySize` [S1, unofficial].
- `OutHit`: An output structure accumulating hit information [S1, unofficial].
- `bCountAllOccludedVoxels`: A boolean flag determining whether to stop at the first hit or continue to count all occluded voxels in the leaf [S1, unofficial].

**Outputs:**
- `OutHit`: Updated with the closest hit information if a hit is found [S1, unofficial].
- Return value: `bool` indicating whether a hit was recorded (`true`) or not (`false`) [S1, unofficial].

### Data Structures
- **HitCandidate**: Implicitly represented by `OutHit` [S1, unofficial].
- **AABB (Axis-Aligned Bounding Box)**: Defined by `Min` and `Max` vectors [S1, unofficial].
- **SubNodeOffset**: Precomputed offsets for the 64 sub-nodes of a leaf, derived from `LeafCenter` and `LeafExtent` [S1, unofficial].

### Steps

1. **Complete Occlusion Check**: Call `LeafNode.IsCompletelyOccluded()` [S1, unofficial]. If true, increment `OutHit.OccludedVoxelCount` and return `true` immediately [S1, unofficial].
2. **Pure Leaf Node Handling**: If the leaf has no sub-nodes, calculate the intersection distance $T_{min}$ with the leaf's AABB [G]. If $T_{min} < OutHit.Distance$ (or if `OutHit.bBlockingHit` is false), record the impact point, normal, distance, and node address in `OutHit`, and set `bBlockingHit` to true [S1, unofficial]. If `bCountAllOccludedVoxels` is false, return `true` [S1, unofficial]. Otherwise, return `true` to end traversal [S1, unofficial].
3. **Sub-node Iteration**: If the leaf has sub-nodes, initialize `bHit = false`, `ClosestHit = MAX_float`, `ClosestSubNode = NodeAddress`, `OccludedSubNodes = 0`, and `IntersectingSubNodes = 0` [S1, unofficial]. Iterate through 64 sub-nodes (`SubIdx` from 0 to 63) [S1, unofficial]. Skip if `IsSubNodeOccluded(SubIdx)` is false [S1, unofficial]. Calculate `SubNodePos = LeafCenter + GetSubNodeOffset(SubIdx, LeafExtent)` and `SubNodeExtent = LeafExtent * 0.25` [S1, unofficial]. Build `SubNodeBox` AABB [S1, unofficial]. Test ray-box intersection to get `SubTMin` and `SubTMax` [S1, unofficial]. If intersecting, increment `IntersectingSubNodes` and `OutHit.OccludedVoxelCount` [S1, unofficial]. Set `bHit = true` [S1, unofficial]. If `SubTMin < ClosestHit`, update `ClosestHit`, set `ClosestSubNode.SubNodeIndex = SubIdx`, and update `OutHit` fields if it's the first or closest hit [S1, unofficial]. If `bCountAllOccludedVoxels` is false, return `true` immediately [S1, unofficial]. Otherwise, continue to the next sub-node [S1, unofficial]. Return `bHit` after checking all sub-nodes [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def LeafConsiderationOcclusionAndHitRecording(LeafNode, RayState, OutHit, bCountAllOccludedVoxels):
    # Step 1: Check for complete occlusion
    if LeafNode.IsCompletelyOccluded():
        OutHit.OccludedVoxelCount += 1
        return True

    # Step 2: Handle pure leaf nodes (no sub-nodes)
    if not LeafNode.HasSubNodes():
        SubTMin, SubTMax = RayBoxIntersection(LeafNode.AABB, RayState.RayOrigin, RayState.OriginalRayDirection, RayState.RaySize)
        if SubTMin is not None:
            if not OutHit.bBlockingHit or SubTMin < OutHit.Distance:
                OutHit.Distance = SubTMin
                OutHit.ImpactPoint = RayState.RayOrigin + RayState.OriginalRayDirection * SubTMin
                OutHit.ImpactNormal = CalculateNormal(LeafNode.AABB, OutHit.ImpactPoint)
                OutHit.NodeAddress = LeafNode.Address
                OutHit.bBlockingHit = True
            if not bCountAllOccludedVoxels:
                return True
            return True

    # Step 3: Handle leaf nodes with sub-nodes
    bHit = False
    ClosestHit = float('inf')
    ClosestSubNode = {'Address': LeafNode.Address, 'SubNodeIndex': -1}
    OccludedSubNodes = 0
    IntersectingSubNodes = 0

    LeafCenter = LeafNode.Center
    LeafExtent = LeafNode.Extent

    for SubIdx in range(64):
        # Skip if sub-node is not occluded
        if not IsSubNodeOccluded(LeafNode, SubIdx):
            continue

        # Calculate sub-node AABB
        SubNodePos = LeafCenter + GetSubNodeOffset(SubIdx, LeafExtent)
        SubNodeExtent = LeafExtent * 0.25
        SubNodeBox = BuildAABB(SubNodePos, SubNodeExtent)

        # Test ray-box intersection
        SubTMin, SubTMax = RayBoxIntersection(SubNodeBox, RayState.RayOrigin, RayState.OriginalRayDirection, RayState.RaySize)

        if SubTMin is not None:
            IntersectingSubNodes += 1
            OutHit.OccludedVoxelCount += 1
            bHit = True

            if SubTMin < ClosestHit:
                ClosestHit = SubTMin
                ClosestSubNode['SubNodeIndex'] = SubIdx
                OutHit.Distance = SubTMin
                OutHit.ImpactPoint = RayState.RayOrigin + RayState.OriginalRayDirection * SubTMin
                OutHit.ImpactNormal = CalculateNormal(SubNodeBox, OutHit.ImpactPoint)
                OutHit.NodeAddress = LeafNode.Address
                OutHit.bBlockingHit = True

                if not bCountAllOccludedVoxels:
                    return True

    return bHit

# Standard helper definitions for self-contained implementation
def RayBoxIntersection(Box, Origin, Direction, RaySize):
    # Standard slab method for AABB intersection [G]
    tmin = -float('inf')
    tmax = float('inf')
    for i in range(3):
        if abs(Direction[i]) < 1e-8:
            if Origin[i] < Box['Min'][i] or Origin[i] > Box['Max'][i]:
                return None, None
        else:
            t1 = (Box['Min'][i] - Origin[i]) / Direction[i]
            t2 = (Box['Max'][i] - Origin[i]) / Direction[i]
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
    if tmax < tmin or tmin > RaySize:
        return None, None
    return tmin, tmax

def BuildAABB(Center, Extent):
    # Standard AABB construction from center and half-extent [G]
    return {'Min': [Center[i] - Extent for i in range(3)], 'Max': [Center[i] + Extent for i in range(3)]}

def GetSubNodeOffset(SubIdx, LeafExtent):
    # Standard octree sub-node offset calculation [G]
    dx, dy, dz = LeafExtent * 0.25, LeafExtent * 0.25, LeafExtent * 0.25
    x = (SubIdx & 1) * dx
    y = ((SubIdx >> 1) & 1) * dy
    z = ((SubIdx >> 2) & 1) * dz
    return [x, y, z]

def CalculateNormal(Box, Point):
    # Standard AABB face normal calculation [G]
    normal = [0.0, 0.0, 0.0]
    for i in range(3):
        if abs(Point[i] - Box['Min'][i]) < 1e-6:
            normal[i] = -1.0
        elif abs(Point[i] - Box['Max'][i]) < 1e-6:
            normal[i] = 1.0
    return normal

# Helper not defined in the sources.
def IsSubNodeOccluded(LeafNode, SubIdx):
    # Not defined in the sources.
    return False
```

### Parameters and Edge Cases
- **`bCountAllOccludedVoxels`**: If `false`, the method returns early upon finding the first hit, optimizing for performance [S1, unofficial]. If `true`, it continues to count all occluded voxels, useful for statistics or volumetric analysis [S1, unofficial].
- **Precision**: Ray-box intersection tests are sensitive to floating-point precision [G]. Use robust intersection algorithms to avoid missed hits due to epsilon errors [G].
- **Degenerate Input**: If `RayState.OriginalRayDirection` is zero or `LeafExtent` is zero, handle gracefully (return no hit or error) [G].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Performance and Scaling
Not given in the sources.

### Strengths and Limitations
Not given in the sources.

### When to Use
Not given in the sources.

## Background

### Origin and History
Not given in the sources.

### Usage
Not given in the sources.

## Sources

[S1] darbycostello/Nav3D, https://github.com/darbycostello/Nav3D, fetched 2026-10-26 (unofficial)
