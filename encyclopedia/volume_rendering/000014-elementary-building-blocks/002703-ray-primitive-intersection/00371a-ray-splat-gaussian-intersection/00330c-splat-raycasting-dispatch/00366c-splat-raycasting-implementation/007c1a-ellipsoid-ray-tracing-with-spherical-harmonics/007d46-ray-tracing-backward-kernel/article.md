# Ray Tracing Backward Kernel

Also called: traceRaysBackward

## Overview
The Ray Tracing Backward Kernel is a CUDA kernel that computes gradients during the optimization of 3D Gaussian Splatting via ray tracing [S1, unofficial]. It performs the backward pass of the forward ray-tracing method, calculating partial derivatives of the loss function with respect to the Gaussian parameters (Spherical Harmonics coefficients, means, scales, and rotations) for each pixel [S1, unofficial].

## How it works
**Inputs:**
- `dL_dpixels`: Gradient of the loss with respect to the output pixel colors (float array, size `width * height`) [S1, unofficial].
- `means3D`: 3D centers of Gaussians (float3 array) [S1, unofficial].
- `scales`: 3D scales of Gaussians (float3 array) [S1, unofficial].
- `rotations`: 4D quaternions representing Gaussian rotations (float4 array) [S1, unofficial].
- `ellipsoidRadii`: Pre-computed radii for ellipsoid intersection tests (float3 array) [S1, unofficial].
- `scale_modifier`: A scalar multiplier applied to scales during rendering [S1, unofficial].
- `grid`: Acceleration structure containing grid cells and indices of ellipsoids within them [S1, unofficial].
- `gridMin`, `cellSize`, `cellsPerAxis`: Parameters defining the spatial grid bounds and resolution [S1, unofficial].
- `width`, `height`: Image dimensions [S1, unofficial].
- `tan_fovx`, `tan_fovy`: Tangents of the horizontal and vertical field of view [S1, unofficial].

**Outputs:**
- `dL_dshs`: Gradient of the loss with respect to Spherical Harmonics coefficients (float array) [S1, unofficial].
- `dL_dmeans`: Gradient of the loss with respect to Gaussian means (float3 array) [S1, unofficial].
- `dL_dscales`: Gradient of the loss with respect to Gaussian scales (float3 array) [S1, unofficial].
- `dL_drots`: Gradient of the loss with respect to Gaussian rotations (float4 array) [S1, unofficial].

**Data Structures:**
- `GridCell<MAX_POINTS>`: Contains `pointCount` (int) and `point_idx[MAX_POINTS]` (int array) storing indices of ellipsoids intersecting the cell [S1, unofficial].
- `AccelerationGrid`: Manages the device memory for `GridCell` arrays and provides traversal logic [S1, unofficial].

**Steps:**
1. **Thread Indexing:** Calculate pixel coordinates `x` and `y` from the block and thread indices. Return immediately if the coordinates are out of bounds (>= width or >= height) [S1, unofficial].
2. **Ray Construction:** Compute the ray direction `rayDir` in camera space:
   $$ u = \left( \frac{2.0 \cdot (x + 0.5)}{width} - 1.0 \right) \cdot \tan\_fovx $$
   $$ v = \left( 1.0 - \frac{2.0 \cdot (y + 0.5)}{height} \right) \cdot \tan\_fovy $$
   $$ rayDir = \text{normalize}((u, v, 1.0)) $$
   The ray origin is set to the camera position in camera space [G].
3. **Grid Bounds:** Calculate the ray-box intersection bounds `tMin`, `tMax`, `tEnter`, `tExit` for the grid volume defined by `gridMin`, `cellSize`, and `cellsPerAxis`. Determine `tStart` and `tEnd` for the valid ray segment within the grid [S1, unofficial].
4. **Traversal Initialization:** Initialize grid traversal state: `step` direction based on the signs of `rayDir`, `gridIndex` at `tStart`, `nextBoundary` distance to the next grid boundary crossing, and `deltaT` for slab crossing distances [S1, unofficial].
5. **Grid Traversal & Intersection:** Traverse the grid using a while loop until `tEnd` is reached [S1, unofficial]. For each cell, iterate through `cell.pointCount` ellipsoids [S1, unofficial]. Check intersection with `rayIntersectsEllipsoid` [S1, unofficial]. Update `tMinHit` and `hitEllipsoidIdx` if a closer hit is found [S1, unofficial].
6. **Gradient Computation (if hit):** If an ellipsoid was hit, compute the inverse rotation: `inverseRotation = make_float4(-rotation.x, -rotation.y, -rotation.z, rotation.w)` [S1, unofficial].
7. **Scale Gradient:** Calculate `localHit = hitPoint - ellipsoidCenters[hitEllipsoidIdx]`, `localHitScaled` by dividing by `ellipsoidRadii * scale_modifier` [S1, unofficial]. Compute gradient: `dL_dscale.x = -2.0 * localHitScaled.x * localHitScaled.x * scale.x` [S1, unofficial].
8. **Accumulation:** Accumulate scale gradients into `dL_dscales` using `atomicAdd`, scaled by `scale_modifier` [S1, unofficial].
9. **Rotation Gradient:** Initialize rotation gradient to zero and accumulate (placeholder implementation in code) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rayIntersectsEllipsoid(rayOrigin, rayDir, center, radii):
    oc = (rayOrigin.x - center.x, rayOrigin.y - center.y, rayOrigin.z - center.z)
    invRadii = (1.0 / radii.x, 1.0 / radii.y, 1.0 / radii.z)
    oc_scaled = (oc.x * invRadii.x, oc.y * invRadii.y, oc.z * invRadii.z)
    dir_scaled = (rayDir.x * invRadii.x, rayDir.y * invRadii.y, rayDir.z * invRadii.z)
    a = dir_scaled.x * dir_scaled.x + dir_scaled.y * dir_scaled.y + dir_scaled.z * dir_scaled.z
    b = 2.0 * (oc_scaled.x * dir_scaled.x + oc_scaled.y * dir_scaled.y + oc_scaled.z * dir_scaled.z)
    c = oc_scaled.x * oc_scaled.x + oc_scaled.y * oc_scaled.y + oc_scaled.z * oc_scaled.z - 1.0
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    sqrtD = discriminant ** 0.5
    t1 = (-b - sqrtD) / (2.0 * a)
    t2 = (-b + sqrtD) / (2.0 * a)
    if t2 < 0.0:
        return None
    return t1 if t1 > 0.0 else t2

def traceRaysBackward(dL_dpixels, means3D, scales, rotations, ellipsoidRadii, scale_modifier, grid, gridMin, cellSize, cellsPerAxis, width, height, tan_fovx, tan_fovy, dL_dshs, dL_dmeans, dL_dscales, dL_drots):
    x = blockIdx.x * blockDim.x + threadIdx.x
    y = blockIdx.y * blockDim.y + threadIdx.y
    if x >= width or y >= height:
        return

    u = (2.0 * (x + 0.5) / width - 1.0) * tan_fovx
    v = (1.0 - 2.0 * (y + 0.5) / height) * tan_fovy
    rayDir = normalize((u, v, 1.0))
    rayOrigin = (0.0, 0.0, 0.0)

    gridMax = (gridMin.x + cellsPerAxis * cellSize.x, gridMin.y + cellsPerAxis * cellSize.y, gridMin.z + cellsPerAxis * cellSize.z)
    tMin = ((gridMin.x - rayOrigin.x) / rayDir.x, (gridMin.y - rayOrigin.y) / rayDir.y, (gridMin.z - rayOrigin.z) / rayDir.z)
    tMax = ((gridMax.x - rayOrigin.x) / rayDir.x, (gridMax.y - rayOrigin.y) / rayDir.y, (gridMax.z - rayOrigin.z) / rayDir.z)
    if tMin.x > tMax.x: tMin.x, tMax.x = tMax.x, tMin.x
    if tMin.y > tMax.y: tMin.y, tMax.y = tMax.y, tMin.y
    if tMin.z > tMax.z: tMin.z, tMax.z = tMax.z, tMin.z
    tEnter = max(tMin.x, tMin.y, tMin.z)
    tExit = min(tMax.x, tMax.y, tMax.z)
    tStart = max(tEnter, 0.0)
    tEnd = tExit
    if tStart >= tEnd:
        return

    step = (1 if rayDir.x > 0 else -1, 1 if rayDir.y > 0 else -1, 1 if rayDir.z > 0 else -1)
    posAtStart = (rayOrigin.x + tStart * rayDir.x, rayOrigin.y + tStart * rayDir.y, rayOrigin.z + tStart * rayDir.z)
    gridIndex = (int((posAtStart.x - gridMin.x) / cellSize.x), int((posAtStart.y - gridMin.y) / cellSize.y), int((posAtStart.z - gridMin.z) / cellSize.z))
    invCellSize = (1.0 / cellSize.x, 1.0 / cellSize.y, 1.0 / cellSize.z)
    tDelta = (step.x * invCellSize.x / abs(rayDir.x), step.y * invCellSize.y / abs(rayDir.y), step.z * invCellSize.z / abs(rayDir.z))
    nextBoundary = ((gridMin.x + (gridIndex.x + step.x) * cellSize.x - posAtStart.x) / rayDir.x, (gridMin.y + (gridIndex.y + step.y) * cellSize.y - posAtStart.y) / rayDir.y, (gridMin.z + (gridIndex.z + step.z) * cellSize.z - posAtStart.z) / rayDir.z)
    tCurrent = tStart
    tMinHit = float('inf')
    hitEllipsoidIdx = -1

    while tCurrent < tEnd:
        if not (0 <= gridIndex.x < cellsPerAxis and 0 <= gridIndex.y < cellsPerAxis and 0 <= gridIndex.z < cellsPerAxis):
            break
        cellIdx = gridIndex.x + gridIndex.y * cellsPerAxis + gridIndex.z * cellsPerAxis * cellsPerAxis
        cell = grid[cellIdx]
        for i in range(cell.pointCount):
            idx = cell.point_idx[i]
            tNear = rayIntersectsEllipsoid(rayOrigin, rayDir, means3D[idx], ellipsoidRadii[idx])
            if tNear is not None and tNear < tMinHit:
                tMinHit = tNear
                hitEllipsoidIdx = idx
        if nextBoundary.x < nextBoundary.y:
            if nextBoundary.x < nextBoundary.z:
                tCurrent += nextBoundary.x
                gridIndex.x += step.x
                nextBoundary.x += tDelta.x
            else:
                tCurrent += nextBoundary.z
                gridIndex.z += step.z
                nextBoundary.z += tDelta.z
        else:
            if nextBoundary.y < nextBoundary.z:
                tCurrent += nextBoundary.y
                gridIndex.y += step.y
                nextBoundary.y += tDelta.y
            else:
                tCurrent += nextBoundary.z
                gridIndex.z += step.z
                nextBoundary.z += tDelta.z

    if hitEllipsoidIdx != -1:
        hitPoint = (rayOrigin.x + tMinHit * rayDir.x, rayOrigin.y + tMinHit * rayDir.y, rayOrigin.z + tMinHit * rayDir.z)
        center = means3D[hitEllipsoidIdx]
        radii = ellipsoidRadii[hitEllipsoidIdx]
        scale = scales[hitEllipsoidIdx]
        rotation = rotations[hitEllipsoidIdx]
        inverseRotation = (-rotation.x, -rotation.y, -rotation.z, rotation.w)
        localHit = (hitPoint.x - center.x, hitPoint.y - center.y, hitPoint.z - center.z)
        localHitScaled = (localHit.x / (radii.x * scale_modifier), localHit.y / (radii.y * scale_modifier), localHit.z / (radii.z * scale_modifier))
        dL_dscale_x = -2.0 * localHitScaled.x * localHitScaled.x * scale.x
        dL_dscale_y = -2.0 * localHitScaled.y * localHitScaled.y * scale.y
        dL_dscale_z = -2.0 * localHitScaled.z * localHitScaled.z * scale.z
        atomicAdd(&dL_dscales[hitEllipsoidIdx].x, dL_dscale_x * scale_modifier)
        atomicAdd(&dL_dscales[hitEllipsoidIdx].y, dL_dscale_y * scale_modifier)
        atomicAdd(&dL_dscales[hitEllipsoidIdx].z, dL_dscale_z * scale_modifier)
        # Rotation gradient computation not provided in sources [S1, unofficial]
        # Mean and SH gradients computed but formulas not provided in sources [S1, unofficial]
```

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels and the average number of ellipsoids per traversed cell [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of Gaussians for parameter storage and linear with respect to the grid size for the acceleration structure [S1, unofficial].
- **Performance:** Depends heavily on the density of Gaussians and the efficiency of the grid traversal [S1, unofficial]. The use of `atomicAdd` for gradient accumulation can cause contention on high-density scenes [S1, unofficial].
- **Strengths:** Enables end-to-end differentiable rendering of 3D Gaussians via ray tracing, allowing for optimization of Gaussian parameters directly from image gradients [S1, unofficial].
- **Limitations:** The backward pass is computationally intensive due to the need to re-trace rays and compute complex gradients [S1, unofficial]. The placeholder implementation for rotation gradients suggests incomplete optimization in the source [S1, unofficial].

## Background
The Ray Tracing Backward Kernel is part of the `gsplat_raytracer` project by Yener I. [S1, unofficial]. It implements the backward pass for a CUDA-based ray tracer for 3D Gaussian Splatting, building on the forward ray-tracing method described in [Ellipsoid Ray Tracing with Spherical Harmonics](24767-ellipsoid-ray-tracing-with-spherical-harmonics.md) [S1, unofficial]. The method allows for the optimization of Gaussian splats using gradient descent based on rendered image errors [S1, unofficial].

## Sources
[S1] yeneride/gsplat_raytracer, https://github.com/yeneride/gsplat_raytracer, fetched 2026-11-03 (unofficial)
