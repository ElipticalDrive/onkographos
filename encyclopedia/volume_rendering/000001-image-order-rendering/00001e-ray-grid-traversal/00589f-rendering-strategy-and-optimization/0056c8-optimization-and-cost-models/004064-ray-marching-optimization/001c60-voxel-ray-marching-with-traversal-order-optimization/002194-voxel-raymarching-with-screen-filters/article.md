# Voxel Raymarching with Screen Filters

Also called: Voxel Transparency Shader

## Overview
Voxel Raymarching with Screen Filters is a fragment shader technique for rendering transparent voxels that combines ray-marched lighting with post-process screen-space effects and velocity/depth buffer generation [S2, unofficial]. It differs from its parent, [Voxel Ray Marching with Traversal Order Optimization](1251-voxel-ray-marching-with-traversal-order-optimization.md), by extending the basic traversal loop with complex lighting calculations (specular, diffuse, emissive) and explicit screen-space filtering passes [S1, unofficial]. Unlike [Voxel Visualization Ray Marcher](3432-voxel-visualization-ray-marcher.md), which uses fixed-step marching and pre-computed origins, this method dynamically computes ray directions and applies screen filters based on hit status [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin, ray direction, scene data (world width, time, screen filter ID, tonemap mode), camera data (previous position/rotation), previous depth texture, color texture.
*   **Outputs:** Final color (written to `colorTexture`), velocity vector (written to `velocityTexture`), depth value (written to `currentDepthTexture`), world position (written to `positionTexture` if no filter).

**Data Structures:**
*   `RayHit`: Struct containing `status` (int: 0=empty, 2=world hit, 3=out of bounds), `position` (vec3<f32>), `normal` (vec3<f32>), `uv` (vec2<f32>), `worldUV` (vec2<f32>), `voxelData` (u32), `iterations` (u32).
*   `VoxelData` (u32): Packed 32-bit integer. Bits 7–4 store `albedoIndex` (4 bits, 0-15). Bits 3–0 store `materialIndex` (4 bits, 0-15).
*   `SceneData`: Contains `worldWidth` (f32), `time` (f32), `screenFilter` (int), `tonemap` (int).
*   `CameraData`: Contains `position` (vec3<f32>), `prevPosition` (vec3<f32>), `prevRotation` (mat4<f32>).
*   `Material`: Struct with `emissive` (bool), `specular` (f32).
*   `COLORS`: Array of 16 `vec3<f32>` albedos.
*   `MATERIALS`: Array of 16 `Material` structs.

**Steps:**

1.  **Ray Marching:**
    *   Initialize `rayPos = floor(rayOrigin)`.
    *   Compute `rayStep = sign(rayDir)`.
    *   Compute `maxTranslation = ((0.5 + rayPos) + 0.5 * rayStep - rayOrigin) / rayDir`.
    *   Compute `deltaTranslation = rayStep / rayDir`.
    *   Loop `steps` from 0 to `maxSteps`:
        *   Sample `voxelData = GetVoxel(vec3<u32>(rayPos))`.
        *   If `voxelData != 0`:
            *   Compute intersection depth with voxel box `[rayPos, rayPos + 1.0]` using `RayBoxIntersect`.
            *   Compute `intersectionPosition = rayOrigin + rayDir * intersectionDepth`.
            *   Compute `direction = intersectionPosition - (rayPos + 0.5)`.
            *   Compute `absoluteDirection = abs(direction)`.
            *   Determine `intersectionNormal` and `uv` based on dominant axis of `absoluteDirection`:
                *   If `absoluteDirection.y` is max: `normal = (0, sign(direction.y), 0)`, `uv = (fract(intersectionPosition.x), fract(intersectionPosition.z))`.
                *   Else: `normal = (0, 0, sign(direction.z))`, `uv = (fract(intersectionPosition.x), fract(intersectionPosition.y))`.
            *   Set `result` with `status=2`, `position=intersectionPosition`, `normal`, `uv`, `worldUV`, `voxelData`, `iterations=steps`. Return `result`.
        *   Advance ray:
            *   `rayAdvanceMask = maxTranslation.xyz <= min(maxTranslation.yzx, maxTranslation.zxy)`.
            *   `maxTranslation += rayAdvanceMask * deltaTranslation`.
            *   `rayPos += rayAdvanceMask * rayStep`.
            *   `steps += 1`.
            *   Check bounds: If `rayPos` out of `[0, worldSize)`, set `status=3`, return.
    *   If loop finishes without hit, set `status=0`, compute final position via `RayBoxIntersect`, return.

2.  **Hit Processing:**
    *   Let `hitWorld = (result.status == 2)`.
    *   If `hitWorld`:
        *   Extract `albedoIndex = (result.voxelData >> 4) & 0xF`.
        *   Extract `materialIndex = result.voxelData & 0xF`.
        *   `albedo = COLORS[albedoIndex]`.
        *   `material = MATERIALS[materialIndex]`.
        *   Initialize `color = vec3<f32>(0.0)`, `throughput = vec3<f32>(1.0)`, `bounceCount = 0`.
        *   **Lighting Loop (Single Bounce in Source):**
            *   Compute `seed = (result.position + vec3<f32>(sceneData.time * 17.0, sceneData.time * 29.0, sceneData.time * 41.0)) * f32(pixelPos.x) / f32(pixelPos.y)`.
            *   Compute `specularDir = reflect(rayDir, result.normal)`.
            *   Compute `diffuseDir = normalize(result.normal + RandomDirection(seed))`.
            *   If `material.emissive`: `color += throughput * albedo`; break loop.
            *   If `material.specular > 0.0`: `bounceCount += 1`; `throughput *= (1.0 - material.specular * 0.1)`.
            *   Compute `sunContribution = Sunlight(result.position, result.normal)`.
            *   `color += throughput * (albedo * sunContribution) * (1.0 - material.specular)`.
            *   `throughput *= albedo`.
            *   Update `rayDir = mix(diffuseDir, specularDir, material.specular)`.
            *   Update `rayPos = result.position - 0.001 * rayDir`.
        *   If skybox hit (else branch of world hit, i.e., `status != 2`): `color += throughput * Skybox(rayDir)`.
    *   **Screen Filters:**
        *   If `hitWorld && sceneData.screenFilter != 0`:
            *   Filter 1 (Normal): `color = (result.normal / 2.0) + 0.5`.
            *   Filter 2 (Position): `color = result.position / f32(sceneData.worldWidth)`.
            *   Filter 3 (Iterations): `color = vec3<f32>(1.0 - (f32(result.iterations) / 50.0))`.
            *   Filter 4 (Flat color): `norm = (result.normal / 2.0) + 0.5`; `brightness = norm.x * 0.2 + norm.y * 0.4 + norm.z * 0.6`; `color = albedo * brightness`.
            *   Filter 5 (Depth): `depth = distance(cameraData.position, result.position)`; `color = vec3<f32>(1.0 - depth / f32(sceneData.worldWidth) * 2.0)`.
            *   Filter 6 (Toon):
                *   Sample `d0` from `previousDeptTexture` at `pixelPos`.
                *   Sample `d1` at `pixelPos + (1,0)`.
                *   Sample `d2` at `pixelPos + (0,1)`.
                *   Sample `d3` at `pixelPos + (1,1)`.
                *   `mean = (d0 + d1 + d2 + d3) / 4.0`.
                *   `variance = (pow(d0 - mean, 2.0) + pow(d1 - mean, 2.0) + pow(d2 - mean, 2.0) + pow(d3 - mean, 2.0)) / 4.0`.
                *   `color = (vec3<f32>(1.0) - vec3<f32>(variance)) * albedo`.
        *   Else (No Filter):
            *   Write `result.position` to `positionTexture`.
            *   Apply Tonemapping: If `sceneData.tonemap == 0`, `color = tonemapACES(color)`. If `sceneData.tonemap == 1`, `color = tonemapReinhard(color)`.
    *   **Post-Processing:**
        *   `color = gammaCorrect(color)`.
        *   Write `color` to `colorTexture`.

3.  **Velocity and Depth Buffer Writing:**
    *   If `!hitWorld`:
        *   Write `vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0)` to `velocityTexture`.
        *   Write `vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0)` to `currentDepthTexture`.
    *   Else:
        *   `prevPixelPos = WorldToClipSpace(result.position, cameraData.prevPosition, cameraData.prevRotation)`.
        *   `pixelVelocity = vec2<f32>(pixelPos) - prevPixelPos`.
        *   Write `pixelVelocity` to `velocityTexture`.
        *   `depth = distance(cameraData.position, result.position)`.
        *   Write `depth` to `currentDepthTexture`.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
fn VoxelRaymarchingWithScreenFilters(pixelPos: vec2<u32>, rayOrigin: vec3<f32>, rayDir: vec3<f32>, sceneData: SceneData, cameraData: CameraData, previousDeptTexture: Texture2D) -> void:
    # 1. Ray Marching
    worldSize = f32(sceneData.worldWidth)
    rayPos = floor(rayOrigin)
    rayStep = sign(rayDir)
    maxTranslation = ((0.5 + rayPos) + 0.5 * rayStep - rayOrigin) / rayDir
    deltaTranslation = rayStep / rayDir
    steps = 0
    maxSteps = 50 # Typical value from Filter 3 denominator
    
    result = RayHit()
    result.status = 0
    result.iterations = maxSteps
    
    while steps < maxSteps:
        voxelData = GetVoxel(vec3<u32>(rayPos))
        
        if voxelData != 0:
            intersectionDepth = 0.0
            RayBoxIntersect(rayOrigin, rayDir, rayPos, rayPos + vec3<f32>(1.0), &intersectionDepth)
            intersectionPosition = rayOrigin + rayDir * intersectionDepth
            
            direction = intersectionPosition - (rayPos + vec3<f32>(0.5))
            absoluteDirection = abs(direction)
            
            if absoluteDirection.y > absoluteDirection.x and absoluteDirection.y > absoluteDirection.z:
                intersectionNormal = vec3<f32>(0.0, sign(direction.y), 0.0)
                result.uv = vec2<f32>(fract(intersectionPosition.x), fract(intersectionPosition.z))
                result.worldUV = vec2<f32>(intersectionPosition.x / worldSize, intersectionPosition.z / worldSize)
            else:
                intersectionNormal = vec3<f32>(0.0, 0.0, sign(direction.z))
                result.uv = vec2<f32>(fract(intersectionPosition.x), fract(intersectionPosition.y))
                result.worldUV = vec2<f32>(intersectionPosition.x / worldSize, intersectionPosition.y / worldSize)
                
            result.normal = intersectionNormal
            result.status = 2
            result.voxelData = voxelData
            result.position = intersectionPosition
            result.iterations = u32(steps)
            break
            
        rayAdvanceMask = maxTranslation.xyz <= min(maxTranslation.yzx, maxTranslation.zxy)
        maxTranslation = maxTranslation + vec3<f32>(rayAdvanceMask) * deltaTranslation
        rayPos = rayPos + vec3<f32>(vec3<i32>(rayAdvanceMask)) * rayStep
        steps += 1
        
        if rayPos.x >= worldSize or rayPos.x < 0.0 or rayPos.y >= worldSize or rayPos.y < 0.0 or rayPos.z >= worldSize or rayPos.z < 0.0:
            result.status = 3
            break
            
    if result.status == 0:
        intersectionDepth = 0.0
        RayBoxIntersect(rayOrigin, rayDir, rayPos, rayPos + vec3<f32>(1.0), &intersectionDepth)
        result.position = rayOrigin + rayDir * intersectionDepth

    # 2. Hit Processing
    hitWorld = (result.status == 2)
    color = vec3<f32>(0.0)
    
    if hitWorld:
        albedoIndex = (result.voxelData >> 4) & 0xF
        materialIndex = result.voxelData & 0xF
        albedo = COLORS[albedoIndex]
        material = MATERIALS[materialIndex]
        
        seed = (result.position + vec3<f32>(sceneData.time * 17.0, sceneData.time * 29.0, sceneData.time * 41.0)) * f32(pixelPos.x) / f32(pixelPos.y)
        specularDir = reflect(rayDir, result.normal)
        diffuseDir = normalize(result.normal + RandomDirection(seed))
        
        throughput = vec3<f32>(1.0)
        
        if material.emissive:
            color += throughput * albedo
        else:
            if material.specular > 0.0:
                throughput *= (1.0 - material.specular * 0.1)
            
            sunContribution = Sunlight(result.position, result.normal)
            color += throughput * (albedo * sunContribution) * (1.0 - material.specular)
            throughput *= albedo
            
            # Note: Source updates rayDir and rayPos but does not loop for multiple bounces in the provided snippet
            # rayDir = mix(diffuseDir, specularDir, material.specular)
            # rayPos = result.position - 0.001 * rayDir
            
    else:
        color += throughput * Skybox(rayDir) # throughput assumed 1.0 if no hit
        
    # Screen Filters
    if hitWorld and sceneData.screenFilter != 0:
        filterId = sceneData.screenFilter
        if filterId == 1:
            color = (result.normal / 2.0) + 0.5
        elif filterId == 2:
            color = result.position / worldSize
        elif filterId == 3:
            color = vec3<f32>(1.0 - (f32(result.iterations) / 50.0))
        elif filterId == 4:
            norm = (result.normal / 2.0) + 0.5
            brightness = norm.x * 0.2 + norm.y * 0.4 + norm.z * 0.6
            color = albedo * brightness
        elif filterId == 5:
            depth = distance(cameraData.position, result.position)
            color = vec3<f32>(1.0 - depth / worldSize * 2.0)
        elif filterId == 6:
            d0 = previousDeptTexture.Sample(pixelPos)
            d1 = previousDeptTexture.Sample(pixelPos + vec2<u32>(1, 0))
            d2 = previousDeptTexture.Sample(pixelPos + vec2<u32>(0, 1))
            d3 = previousDeptTexture.Sample(pixelPos + vec2<u32>(1, 1))
            mean = (d0 + d1 + d2 + d3) / 4.0
            variance = (pow(d0 - mean, 2.0) + pow(d1 - mean, 2.0) + pow(d2 - mean, 2.0) + pow(d3 - mean, 2.0)) / 4.0
            color = (vec3<f32>(1.0) - vec3<f32>(variance)) * albedo
            
    else:
        # Write position if no filter
        positionTexture.Write(pixelPos, result.position)
        
        # Tonemapping
        if sceneData.tonemap == 0:
            color = tonemapACES(color)
        elif sceneData.tonemap == 1:
            color = tonemapReinhard(color)
            
    # Gamma Correction
    color = gammaCorrect(color)
    colorTexture.Write(pixelPos, color)
    
    # Velocity and Depth
    if not hitWorld:
        velocityTexture.Write(pixelPos, vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0))
        currentDepthTexture.Write(pixelPos, vec4<f32>(1000000000.0, 1000000000.0, 0.0, 0.0))
    else:
        prevPixelPos = WorldToClipSpace(result.position, cameraData.prevPosition, cameraData.prevRotation)
        pixelVelocity = vec2<f32>(pixelPos) - prevPixelPos
        velocityTexture.Write(pixelPos, vec4<f32>(pixelVelocity.x, pixelVelocity.y, 0.0, 0.0))
        
        depth = distance(cameraData.position, result.position)
        currentDepthTexture.Write(pixelPos, vec4<f32>(depth, depth, 0.0, 0.0))

fn RayBoxIntersect(rayOrigin: vec3<f32>, rayDir: vec3<f32>, boxMin: vec3<f32>, boxMax: vec3<f32>, intersectionDepth: &f32) -> bool:
    originToBoxMaximumVector = (boxMax - rayOrigin) / rayDir
    originToBoxMinimumVector = (boxMin - rayOrigin) / rayDir
    
    maximumVector = max(originToBoxMaximumVector, originToBoxMinimumVector)
    minimumVector = min(originToBoxMaximumVector, originToBoxMinimumVector)
    
    backIntersectionDepth = min(maximumVector.x, min(maximumVector.y, maximumVector.z))
    *intersectionDepth = max(max(minimumVector.x, 0.0), max(minimumVector.y, minimumVector.z))
    
    return backIntersectionDepth > *intersectionDepth
```

**Parameters:**
*   `maxSteps`: 50 (inferred from Filter 3 normalization).
*   `worldWidth`: Scene-dependent.
*   `screenFilter`: 0-6.
*   `tonemap`: 0 (ACES) or 1 (Reinhard).

**Edge Cases and Pitfalls:**
*   Division by zero in seed calculation if `pixelPos.y` is 0 [S1, unofficial].
*   Transparency falls back to grayscale when used outside the same voxel volume due to alpha channel limitations [S2, unofficial].
*   Transparency is not tested in the current project [S2, unofficial].
*   Typo in source variable name `previousDeptTexture` [S1, unofficial].

## Subtopics

### Exit Face Culling in Voxel Raymarching
A rendering optimization that prevents visual artifacts by skipping the drawing of voxel exit faces, only rendering the entry face [S3, unofficial]. During ray traversal, when the ray exits a voxel, immediately skip rendering that face. Only process and render the face where the ray initially entered the voxel [S3, unofficial]. This ensures the "exit" should never ever happen if the ray travels to the next voxel [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps (`maxSteps`) per pixel. Each step involves a voxel lookup and potential intersection calculation.
*   **Memory Complexity:** Constant per pixel for registers, plus storage for textures (`colorTexture`, `velocityTexture`, `currentDepthTexture`, `positionTexture`, `previousDeptTexture`).
*   **Performance:** Dependent on `worldWidth` and `maxSteps`. The use of screen filters adds minimal overhead compared to the ray marching itself, except for Filter 6 (Toon) which requires 4 texture samples.
*   **Strengths:** Supports complex lighting (specular, diffuse, emissive) and various visual styles via screen filters. Generates velocity and depth buffers for post-processing.
*   **Limitations:** Transparency handling is limited and untested [S2, unofficial]. Single-bounce lighting in the provided snippet may not support full path tracing.
*   **When to use:** When visual style (filters) and basic lighting are required for voxel data, and velocity/depth buffers are needed.
*   **When not to use:** When high-fidelity global illumination or tested transparency is required.

## Background
Originating from unofficial WebGPU voxel raymarching implementations [S1, unofficial] and Godot voxel plugins [S2, unofficial], this method combines ray marching with screen-space effects. The exit face culling variant was discussed in the context of smooth terrain generation [S3, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] viktor-ferenczi/godot-voxel, https://github.com/viktor-ferenczi/godot-voxel, fetched 2026-10-24 (unofficial)
[S3] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
