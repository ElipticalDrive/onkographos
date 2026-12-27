# Froxel Light Assignment

Also called: Directional Light Injection Pipeline, Light Slot Promotion with Hysteresis

## Overview
Froxel Light Assignment maps scene light emitters to a 3D grid of frustum voxels (froxels) to enable efficient volumetric light scattering for local lights [S3, unofficial]. It partitions the camera frustum and assigns lights to froxels using compute shaders [S3, unofficial]. It differs from sibling methods by focusing on the spatial assignment and buffer population logic rather than the grid geometry construction itself [S3, unofficial].

## How it works
The method defines two pipelines for assigning lights to froxels: a spatial assignment pipeline for point and spot lights, and a directional light injection pipeline [S3, unofficial][S2, unofficial]. The reference implementation currently only dispatches the light counting pass, while the offset and assignment passes are defined but commented out in the main execution loop [S3, unofficial].

### Inputs and Outputs
**Inputs:**
*   List of candidate light emitters filtered by frustum intersection [S3, unofficial].
*   Camera frustum parameters including near and far clipping planes in centimeters, and view/projection matrices [S3, unofficial].
*   Froxel grid dimensions ($G_X, G_Y, G_Z$) [S3, unofficial].

**Outputs:**
*   `FFroxelLists`: A set of GPU buffers containing:
    *   `Counts`: `uint` array of size $G_X \times G_Y \times G_Z$, storing the number of lights per froxel [S3, unofficial].
    *   `Offsets`: `uint` array of size $G_X \times G_Y \times G_Z$, storing the starting index in the global light index list [S3, unofficial].
    *   `TotalIndices`: `uint`, single value, total number of light assignments [S3, unofficial].
    *   `LightIndices`: `uint` array of size equal to `TotalIndices`, storing the light IDs [S3, unofficial].
    *   `FroxelCount`: `uint32`, total number of froxels [S3, unofficial].

### Data Structures
**FFroxelUniformParameters** [S3, unofficial]:
*   `GridSize`: `FIntVector4` ($NumX, NumY, NumZ, NumFroxels$)
*   `ViewportSize`: `FIntPoint`
*   `ViewRectMinPx`: `FIntPoint`
*   `TileSizePx`: `FIntPoint`
*   `InvTilePx`: `FVector2f`
*   `ViewMatrix`: `FMatrix44f`
*   `ProjectionMatrix`: `FMatrix44f`
*   `NearCm`: `float`
*   `FarCm`: `float`
*   `NumLights`: `uint32`
*   `MaxLightsPerFroxel`: `uint32`

**FFroxelLightData** [S3, unofficial]:
*   Specific fields are not explicitly documented in the sources [S3, unofficial].

### Algorithm Steps

#### 1. Light Counting
For each light in the scene, determine which froxels it affects and increment a counter [S3, unofficial].
1. Clear `FroxelLists.Counts` to 0 [S3, unofficial].
2. Dispatch compute shader `FFroxelCountCS` with group count $\lceil NumLights / 64 \rceil$ [S3, unofficial].
3. The shader iterates over lights, calculates affected froxels using frustum intersection or bounding boxes, and atomically increments `FroxelLightCounts` [S3, unofficial].

#### 2. Offset Computation (Blelloch Scan)
Compute the starting index for each froxel's light list in the global `LightIndices` buffer using a 3-pass Blelloch scan [S3, unofficial].
**Parameters:**
*   $G_X, G_Y, G_Z$: Grid dimensions [S3, unofficial].
*   $ZSliceSize = G_X \times G_Y$ [S3, unofficial].
**Buffers:**
*   `ZSliceTotals`: `uint32` buffer of size $G_Z$ [S3, unofficial].
*   `ZSliceOffsets`: `uint32` buffer of size $G_Z$ [S3, unofficial].
*   `FroxelLightOffsets`: `uint32` buffer of size $G_X \times G_Y \times G_Z$ [S3, unofficial].
**Steps:**
1. **Pass A**: Clear `ZSliceTotals` and `FroxelLightOffsets` to 0 [S3, unofficial]. Dispatch `FFroxelOffsetPassACS` with group count $\lceil ZSliceSize / 256 \rceil$ [S3, unofficial]. This pass sums light counts per Z-slice into `ZSliceTotals` and initializes offsets [S3, unofficial].
2. **Pass B**: Clear `ZSliceOffsets` to 0 [S3, unofficial]. Dispatch `FFroxelOffsetPassBCS` with group count $\lceil G_Z / 1024 \rceil$ [S3, unofficial]. This pass performs a prefix sum on `ZSliceTotals` to compute cumulative Z-slice offsets [S3, unofficial].
3. **Pass C**: Dispatch `FFroxelOffsetPassCCS` with group count $\lceil ZSliceSize / 1024 \rceil$ [S3, unofficial]. This pass adds the Z-slice group sums to each froxel's offset to get absolute indices [S3, unofficial].

#### 3. Light Assignment (Atomic Write)
Write light indices into the froxel lists [S3, unofficial].
1. Clear `FroxelLists.LightIndices` or ensure it is large enough [G].
2. Dispatch compute shader to iterate over lights and froxels [S3, unofficial].
3. For each light-froxel pair, use atomic operations to write the light index into `FroxelLists.LightIndices` at the position determined by `FroxelLists.Counts` and `FroxelLists.Offsets` [S3, unofficial].
4. Update `TotalIndices` with the final count [S3, unofficial].

#### 4. Directional Light Injection
Renders depth maps for directional lights and injects data into voxel textures [S2, unofficial].
1. For each active directional light:
    *   Bind depth FBO with `m_DirectionalDepthMap[i]` as depth attachment, set draw/read buffers to `GL_NONE` [S2, unofficial].
    *   Compute light-space bounding box via `LightSpaceBBox(dir_light, min, max)` [S2, unofficial].
    *   Compute orthographic projection matrix: `glm::ortho(min.x, max.x, min.y, max.y, -max.z, -min.z)` [S2, unofficial].
    *   Update light projection matrix and upload light matrix, projection matrix, and padding to uniform buffer [S2, unofficial].
    *   Clear depth buffer and render scene for `kDirLightInjection` pass [S2, unofficial].
    *   Bind voxel textures as image units: albedo and normal as `GL_READ_ONLY`, radiance as `GL_R32UI` with `GL_READ_WRITE` [S2, unofficial].
    *   Bind directional depth map to texture unit 0 and set uniforms for light matrices, direction, color, and light pass index [S2, unofficial].
    *   Update voxel camera matrix for reconstruction, dispatch compute shader with group size `m_LightInjectionGroupSize`, and apply shader image access barrier [S2, unofficial].

### Parameters
*   `r.Froxel.GridX`: Froxel grid dimension X. Default: 16 [S3, unofficial].
*   `r.Froxel.GridY`: Froxel grid dimension Y. Default: 16 [S3, unofficial].
*   `r.Froxel.GridZ`: Froxel grid dimension Z. Default: 16 [S3, unofficial].
*   `r.Froxel.MaxLightsPerFroxel`: Maximum number of lights that can be assigned to a single froxel. Default: 32 [S3, unofficial].
*   `r.Froxel.FarClipCm`: Froxel grid far clipping plane in cm. Default: 100000 [S3, unofficial].
*   `r.Froxel.ZMode`: Froxel grid Z distribution mode. 0: linear, 1: logarithmic. Default: 1 [S3, unofficial].
*   `r.Froxel.Visualize`: Visualize Froxel grid. 0: off, 1: heatmap, 2: hash pattern. Default: 0 [S3, unofficial].
*   `r.Froxel.DebugOpacity`: Overlay opacity when compositing on SceneColor. Default: 0.5f [S3, unofficial].

### Edge Cases and Pitfalls
*   **Race Conditions**: Light assignment requires atomic operations to safely write light indices into the froxel's light list [S3, unofficial].
*   **Frustum Culling**: Lights must be filtered to those intersecting the view frustum before assignment to avoid unnecessary computation [S3, unofficial].
*   **Implementation Status**: The offset computation and light assignment passes are defined in the reference implementation but are currently commented out in the main dispatch loop [S3, unofficial].

## Subtopics

### [Froxel Light List Buffer Creation](13196-froxel-light-list-buffer-creation.md)
This method allocates and populates the GPU buffers that store variable-length light lists for each froxel after spatial assignment. It prepares the `Counts`, `Offsets`, `TotalIndices`, and `LightIndices` buffers required for subsequent volumetric rendering passes.

### Froxel Offset Computation
Computes the offsets into the global light index list for each froxel using a 3-pass Blelloch scan approach [S3, unofficial]. Results are stored in `FroxelLightOffsetsUAV` [S3, unofficial]. It is chosen when a compact, contiguous light index list is required for efficient rendering [G].

### Froxel Light Counting
A compute shader pass that counts the number of lights affecting each froxel in the grid [S3, unofficial]. The result is stored in the `FroxelLightCountsUAV` buffer [S3, unofficial]. It is chosen as the first step in the assignment pipeline to determine buffer sizes and offsets [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Depends on the number of lights and froxels [S3, unofficial]. The use of compute shaders and atomic operations allows for parallel processing [S3, unofficial].
*   **Strengths**: Efficiently maps lights to spatial regions, enabling localized volumetric lighting calculations [S3, unofficial].
*   **Limitations**: Atomic operations can cause contention in high-density light scenarios [S3, unofficial].

## Background
The method originates from implementations in Unreal Engine 5, as seen in the `ue5-froxel-lighting` repository [S3, unofficial]. The directional injection variant is present in the `HarshLight` engine [S2, unofficial].

## Sources
[S1] Wildforge, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
[S2] HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
[S3] ue5-froxel-lighting, https://github.com/ArminTajik/ue5-froxel-lighting, fetched 2026-10-27 (unofficial)
