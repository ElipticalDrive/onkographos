# Voxel Ray Tracing with Deferred Lighting

Also called: Ray Marched Voxel Rendering, WebGL2 Voxel Engine

## Overview
A real-time voxel rendering technique that traces primary rays through a voxel world to find surface intersections, then applies lighting models including diffuse sun/moon, shadows, dynamic spotlights (lantern/orbs), and distance fog [S1, unofficial]. It differs from standard ray casting by using a hierarchical brick-based data structure for efficient voxel access and computes lighting contributions in a deferred-style fragment shader after the primary intersection is found, allowing for multiple light sources without additional ray traces per light [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Camera State:** Position (`u_cameraPos`), forward direction (`u_cameraDir`), right vector (`u_cameraRight`), up vector (`u_cameraUp`), field of view in radians (`fovRad`), and aspect ratio (`aspectRatio`) [S1, unofficial].
*   **Lighting Parameters:**
    *   Sun/Moon direction (`u_lightDir`) [S1, unofficial].
    *   Lantern position (`u_lanternPos`), direction (`u_lanternDir`), intensity (`u_lanternIntensity`), and cone half-angle (`u_lanternConeAngle`) [S1, unofficial].
    *   Up to 16 Orb lights, each with position (`u_orbPositions[i]`), direction (`u_orbDirections[i]`), color (`u_orbColors[i]`), and global intensity multiplier (`u_orbIntensity`) [S1, unofficial].
    *   Number of active orb lights (`u_numOrbLights`) [S1, unofficial].
*   **Environment:** Sky top color (`u_skyColorTop`), sky bottom color (`u_skyColorBottom`), fog density (`u_fogDensity`), and world dimensions (`worldSize`) [S1, unofficial].
*   **Flags:** `u_enableShadows` (1/0), `u_showNormals` (1/0) [S1, unofficial].
*   **Voxel Data:** A `BrickMapWorld` structure consisting of a coarse grid and brick data (see Data Structures) [S1, unofficial].
*   **Fragment Input:** UV coordinates (`v_uv`) from the vertex shader [S1, unofficial].

**Outputs:**
*   Final fragment color (`fragColor`) with alpha 1.0 [S1, unofficial].

### Data Structures

**BrickMapWorld:**
*   `coarseSize`: Integer defining the resolution of the coarse grid in each dimension.
*   `brickSize`: Integer, typically 8. The side length of a voxel brick [S1, unofficial].
*   `worldSize`: Integer, computed as `coarseSize * brickSize`. The total voxel resolution [S1, unofficial].
*   `coarseGrid`: `Uint32Array` of size `coarseSize^3`. Stores brick indices. Index 0 indicates an empty brick; indices > 0 point to a brick in the `bricks` map [S1, unofficial].
*   `bricks`: `Map<brickIndex, Uint8Array>`. Maps brick indices to their data [S1, unofficial].
*   `nextBrickIndex`: Integer, starts at 1. Used to allocate new brick indices [S1, unofficial].
*   `dirtyBricks`: `Set<brickIndex>`. Tracks bricks modified since the last upload [S1, unofficial].
*   `atlasSize`: Integer, typically 96. Defines the capacity of the texture atlas [S1, unofficial].
*   `brickAtlasData`: `Uint8Array` or null. The packed 3D texture data for GPU upload [S1, unofficial].
*   `voxelCount`: Integer. Total number of non-empty voxels [S1, unofficial].
*   `brickCount`: Integer. Total number of allocated bricks [S1, unofficial].

**Brick Data Layout:**
*   Each brick is a `Uint8Array` of size `brickSize^3 * 4` bytes.
*   Stores RGBA values (8-bit per channel).
*   Order is row-major: x is fastest, then y, then z [S1, unofficial].
*   Local index calculation for coordinates `(lx, ly, lz)` within a brick:
    $$ \text{idx} = (lx + ly \cdot \text{brickSize} + lz \cdot \text{brickSize}^2) \cdot 4 $$

**Atlas Data Layout:**
*   A `Uint8Array` of size `(atlasSize \cdot \text{brickSize})^3 \cdot 4` bytes.
*   Bricks are packed into a 3D grid. Brick index `i` maps to atlas coordinates:
    $$ x = i \pmod{\text{atlasSize}} $$
    $$ y = \lfloor i / \text{atlasSize} \rfloor \pmod{\text{atlasSize}} $$
    $$ z = \lfloor i / (\text{atlasSize}^2) \rfloor $$
*   Pitfall: If `brickCount` exceeds `atlasSize^3` (e.g., $96^3 = 884,736$), bricks are skipped during atlas build, causing voxels to be invisible [S1, unofficial].

### Numbered Steps

1.  **Ray Direction Computation:**
    *   Calculate half-height: `halfHeight = tan(fovRad / 2.0)` [S1, unofficial].
    *   Calculate half-width: `halfWidth = aspectRatio * halfHeight` [S1, unofficial].
    *   Convert UV to NDC: `ndc = v_uv * 2.0 - 1.0` [S1, unofficial].
    *   Compute ray direction: `rayDir = normalize(u_cameraDir + u_cameraRight * ndc.x * halfWidth + u_cameraUp * ndc.y * halfHeight)` [S1, unofficial].

2.  **Primary Ray Tracing:**
    *   Trace primary ray from camera position: `hit = traceRay(u_cameraPos, rayDir)` [S1, unofficial].
    *   The `traceRay` function iterates through the voxel world, checking for non-empty voxels. It returns a `HitResult` containing:
        *   `hit`: Boolean indicating if a surface was found.
        *   `pos`: World position of the hit voxel.
        *   `normal`: Surface normal at the hit point.
        *   `color`: RGBA color of the hit voxel.
        *   `distance`: Distance from camera to hit point.

3.  **Shading:**
    *   If `hit.hit` is false:
        *   Set sky color: `color = mix(u_skyColorTop, u_skyColorBottom, v_uv.y)` [S1, unofficial].
    *   If `hit.hit` is true:
        *   If `u_showNormals == 1`:
            *   `color = hit.normal * 0.5 + 0.5` [S1, unofficial].
        *   Otherwise:
            *   Retrieve base color: `baseColor = hit.color.rgb` [S1, unofficial].
            *   Compute diffuse lighting: `diffuse = max(0.3, dot(hit.normal, u_lightDir))` [S1, unofficial].
            *   Compute shadow:
                *   Initialize `shadow = 1.0` [S1, unofficial].
                *   If `u_enableShadows == 1`:
                    *   Offset shadow origin to prevent self-intersection: `shadowOrigin = hit.pos + hit.normal * 0.5 + vec3(0.5)` [S1, unofficial].
                    *   `shadow = traceShadow(shadowOrigin, u_lightDir)` [S1, unofficial].
            *   Compute initial color: `color = baseColor * diffuse * shadow` [S1, unofficial].
            *   Compute Lantern Contribution (if `u_lanternEnabled == 1`):
                *   Get world position: `hitWorldPos = hit.pos + vec3(0.5)` [S1, unofficial].
                *   Vector to hit: `toHit = hitWorldPos - u_lanternPos` [S1, unofficial].
                *   Distance: `distToHit = length(toHit)` [S1, unofficial].
                *   Direction: `toHitDir = toHit / distToHit` [S1, unofficial].
                *   Cosine of angle: `cosAngle = dot(toHitDir, u_lanternDir)` [S1, unofficial].
                *   Cone angles: `cosConeAngle = cos(u_lanternConeAngle)`, `cosOuterCone = cos(u_lanternConeAngle * 1.4)` [S1, unofficial].
                *   If `cosAngle > cosOuterCone`:
                    *   Spot effect: `spotEffect = smoothstep(cosOuterCone, cosConeAngle, cosAngle)` [S1, unofficial].
                    *   Attenuation: `attenuation = 1.0 / (1.0 + 0.02 * distToHit + 0.001 * distToHit * distToHit)` [S1, unofficial].
                    *   Lantern diffuse: `lanternDiffuse = max(0.0, dot(hit.normal, -toHitDir))` [S1, unofficial].
                    *   Lantern color: `lanternColor = vec3(1.0, 0.85, 0.6) * u_lanternIntensity` [S1, unofficial].
                    *   Add to color: `color += baseColor * lanternColor * lanternDiffuse * spotEffect * attenuation` [S1, unofficial].
            *   Compute Orb Lights (loop `i` from 0 to 15, break if `i >= u_numOrbLights`):
                *   Vector to hit: `toHit = hitWorldPos - u_orbPositions[i]` [S1, unofficial].
                *   Distance: `distToHit = length(toHit)` [S1, unofficial].
                *   Direction: `toHitDir = toHit / distToHit` [S1, unofficial].
                *   Cosine of angle: `cosAngle = dot(toHitDir, u_orbDirections[i])` [S1, unofficial].
                *   Cone angles: `cosConeAngle = cos(0.52)` (~30 deg), `cosOuterCone = cos(0.78)` (~45 deg) [S1, unofficial].
                *   Spot effect: `spotEffect = smoothstep(cosOuterCone, cosConeAngle, cosAngle)` [S1, unofficial].
                *   Ambient glow: `ambientGlow = 0.3` [S1, unofficial].
                *   Attenuation: `attenuation = 1.0 / (1.0 + 0.03 * distToHit + 0.002 * distToHit * distToHit)` [S1, unofficial].
                *   Orb diffuse: `orbDiffuse = max(0.0, dot(hit.normal, -toHitDir))` [S1, unofficial].
                *   Light factor: `lightFactor = (spotEffect * 0.7 + ambientGlow) * orbDiffuse * attenuation` [S1, unofficial].
                *   Add to color: `color += baseColor * u_orbColors[i] * u_orbIntensity * lightFactor` [S1, unofficial].
            *   Apply Distance Fog:
                *   Fog factor: `fog = clamp(hit.distance * u_fogDensity / worldSize.x, 0.0, 1.0)` [S1, unofficial].
                *   Fog color: `fogColor = mix(u_skyColorTop, u_skyColorBottom, 0.5)` [S1, unofficial].
                *   Mix color: `color = mix(color, fogColor, fog * 0.8)` [S1, unofficial].

4.  **Output:**
    *   `fragColor = vec4(color, 1.0)` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment Shader Logic
def fragment_shader(v_uv, u_cameraPos, u_cameraDir, u_cameraRight, u_cameraUp, 
                    u_lightDir, u_lanternPos, u_lanternDir, u_lanternIntensity, 
                    u_lanternConeAngle, u_lanternEnabled, u_orbPositions, u_orbDirections, 
                    u_orbColors, u_orbIntensity, u_numOrbLights, u_skyColorTop, 
                    u_skyColorBottom, u_fogDensity, worldSize, u_enableShadows, 
                    u_showNormals, fovRad, aspectRatio):
    
    # 1. Ray Direction
    halfHeight = tan(fovRad / 2.0)
    halfWidth = aspectRatio * halfHeight
    ndc = v_uv * 2.0 - 1.0
    rayDir = normalize(u_cameraDir + u_cameraRight * ndc.x * halfWidth + u_cameraUp * ndc.y * halfHeight)
    
    # 2. Primary Ray Trace
    hit = trace_ray(u_cameraPos, rayDir)
    
    if not hit.hit:
        return mix(u_skyColorTop, u_skyColorBottom, v_uv.y)
    
    if u_showNormals == 1:
        return hit.normal * 0.5 + 0.5
    
    baseColor = hit.color.rgb
    hitWorldPos = hit.pos + vec3(0.5)
    
    # 3. Diffuse Lighting
    diffuse = max(0.3, dot(hit.normal, u_lightDir))
    
    # 4. Shadow
    shadow = 1.0
    if u_enableShadows == 1:
        shadowOrigin = hit.pos + hit.normal * 0.5 + vec3(0.5)
        shadow = trace_shadow(shadowOrigin, u_lightDir)
    
    color = baseColor * diffuse * shadow
    
    # 5. Lantern
    if u_lanternEnabled == 1:
        toHit = hitWorldPos - u_lanternPos
        distToHit = length(toHit)
        toHitDir = toHit / distToHit
        cosAngle = dot(toHitDir, u_lanternDir)
        cosConeAngle = cos(u_lanternConeAngle)
        cosOuterCone = cos(u_lanternConeAngle * 1.4)
        
        if cosAngle > cosOuterCone:
            spotEffect = smoothstep(cosOuterCone, cosConeAngle, cosAngle)
            attenuation = 1.0 / (1.0 + 0.02 * distToHit + 0.001 * distToHit * distToHit)
            lanternDiffuse = max(0.0, dot(hit.normal, -toHitDir))
            lanternColor = vec3(1.0, 0.85, 0.6) * u_lanternIntensity
            color += baseColor * lanternColor * lanternDiffuse * spotEffect * attenuation
    
    # 6. Orb Lights
    for i in range(16):
        if i >= u_numOrbLights:
            break
        
        toHit = hitWorldPos - u_orbPositions[i]
        distToHit = length(toHit)
        toHitDir = toHit / distToHit
        cosAngle = dot(toHitDir, u_orbDirections[i])
        cosConeAngle = cos(0.52)
        cosOuterCone = cos(0.78)
        
        spotEffect = smoothstep(cosOuterCone, cosConeAngle, cosAngle)
        ambientGlow = 0.3
        attenuation = 1.0 / (1.0 + 0.03 * distToHit + 0.002 * distToHit * distToHit)
        orbDiffuse = max(0.0, dot(hit.normal, -toHitDir))
        lightFactor = (spotEffect * 0.7 + ambientGlow) * orbDiffuse * attenuation
        
        color += baseColor * u_orbColors[i] * u_orbIntensity * lightFactor
    
    # 7. Fog
    fog = clamp(hit.distance * u_fogDensity / worldSize.x, 0.0, 1.0)
    fogColor = mix(u_skyColorTop, u_skyColorBottom, 0.5)
    color = mix(color, fogColor, fog * 0.8)
    
    return color

# Voxel Access Helper
def get_voxel(brickMapWorld, x, y, z):
    if x < 0 or x >= brickMapWorld.worldSize or \
       y < 0 or y >= brickMapWorld.worldSize or \
       z < 0 or z >= brickMapWorld.worldSize:
        return None
    
    cx = floor(x / brickMapWorld.brickSize)
    cy = floor(y / brickMapWorld.brickSize)
    cz = floor(z / brickMapWorld.brickSize)
    
    coarseIdx = cx + cy * brickMapWorld.coarseSize + cz * brickMapWorld.coarseSize * brickMapWorld.coarseSize
    if coarseIdx < 0 or coarseIdx >= len(brickMapWorld.coarseGrid):
        return None
        
    brickIndex = brickMapWorld.coarseGrid[coarseIdx]
    if brickIndex == 0:
        return {'r': 0, 'g': 0, 'b': 0, 'a': 0}
    
    brick = brickMapWorld.bricks.get(brickIndex)
    if not brick:
        return None
    
    lx = x % brickMapWorld.brickSize
    ly = y % brickMapWorld.brickSize
    lz = z % brickMapWorld.brickSize
    
    idx = (lx + ly * brickMapWorld.brickSize + lz * brickMapWorld.brickSize * brickMapWorld.brickSize) * 4
    return {
        'r': brick[idx],
        'g': brick[idx + 1],
        'b': brick[idx + 2],
        'a': brick[idx + 3]
    }
```

### Parameters
*   `u_lanternConeAngle`: Half-angle of the lantern spotlight cone in radians. Outer cone is 1.4x this angle [S1, unofficial].
*   `u_orbDirections`: Array of 16 directional vectors for orb lights [S1, unofficial].
*   `u_orbPositions`: Array of 16 position vectors for orb lights [S1, unofficial].
*   `u_orbColors`: Array of 16 color vectors for orb lights [S1, unofficial].
*   `u_orbIntensity`: Scalar intensity multiplier for all orb lights [S1, unofficial].
*   `u_numOrbLights`: Integer count of active orb lights (max 16) [S1, unofficial].
*   `u_fogDensity`: Scalar controlling fog density, normalized by world size [S1, unofficial].
*   `u_skyColorTop`: Vector color for the top of the sky gradient [S1, unofficial].
*   `u_skyColorBottom`: Vector color for the bottom of the sky gradient [S1, unofficial].
*   `u_lanternPos`: Position vector of the lantern light source [S1, unofficial].
*   `u_lanternDir`: Direction vector of the lantern light source [S1, unofficial].
*   `u_lanternIntensity`: Scalar intensity multiplier for the lantern [S1, unofficial].
*   `u_enableShadows`: Boolean flag (1 or 0) to enable shadow casting [S1, unofficial].
*   `u_showNormals`: Boolean flag (1 or 0) to visualize normals instead of lighting [S1, unofficial].
*   `u_lightDir`: Direction vector of the sun/moon light source [S1, unofficial].
*   `u_cameraPos`: Position vector of the camera [S1, unofficial].
*   `u_cameraDir`: Direction vector of the camera forward axis [S1, unofficial].
*   `u_cameraRight`: Direction vector of the camera right axis [S1, unofficial].
*   `u_cameraUp`: Direction vector of the camera up axis [S1, unofficial].
*   `worldSize`: Vector containing the dimensions of the voxel world, used to normalize fog density [S1, unofficial].
*   `v_uv`: Input UV coordinates from vertex shader, range [0,1] [S1, unofficial].
*   `fovRad`: Field of view in radians [S1, unofficial].
*   `aspectRatio`: Camera aspect ratio (width/height) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Brick Index Overflow:** If `brickCount` exceeds `atlasSize^3` (e.g., $96^3 = 884,736$), bricks are skipped during atlas build, causing voxels to be invisible. A warning is logged [S1, unofficial].
*   **Pitch Clamping:** Camera pitch is clamped to `[-PI/2 + 0.01, PI/2 - 0.01]` to prevent gimbal lock or flipping at vertical extremes [S1, unofficial].
*   **Shadow Origin Offset:** Shadow ray origin is offset by `hit.normal * 0.5 + vec3(0.5)` to prevent self-intersection artifacts (shadow acne) [S1, unofficial].
*   **World Bounds Checking:** `setVoxel` and `getVoxel` return false/null if coordinates are outside `[0, worldSize)` to prevent out-of-bounds access [S1, unofficial].
*   **Empty Brick Handling:** `getVoxel` returns `{r:0, g:0, b:0, a:0}` if the coarse grid index is 0 (empty), and `null` if the brick data is missing [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** The primary ray trace complexity depends on the voxel density and the efficiency of the brick traversal. Each fragment requires one primary trace. Lighting calculations are constant time per light source (1 sun, 1 lantern, up to 16 orbs), making the shading phase $O(L)$ where $L$ is the number of lights.
*   **Memory Complexity:** The memory usage is dominated by the `BrickMapWorld` structure. The coarse grid is $O(C^3)$ where $C$ is `coarseSize`. The brick data is $O(B \cdot S^3)$ where $B$ is the number of bricks and $S$ is `brickSize`. The atlas data is $O(A^3 \cdot S^3)$ where $A$ is `atlasSize`.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method scales with the number of voxels and lights. The brick-based structure allows for sparse voxel worlds, but the atlas size limits the maximum number of bricks that can be efficiently uploaded to the GPU.
*   **Strengths:** Real-time performance on WebGL2 hardware. Efficient handling of sparse voxel data. Support for multiple dynamic light sources.
*   **Limitations:** Limited to 16 orb lights. Atlas size limits world size. No indirect lighting or global illumination.
*   **When to use:** Real-time voxel rendering in web browsers or constrained environments.
*   **When not to use:** High-fidelity offline rendering, scenes requiring global illumination, or worlds exceeding the atlas capacity.

## Background

*   **Origin:** This method is implemented in the `voxel-engine-webgl2` repository by chris-redfield [S1, unofficial].
*   **History:** The technique is an adaptation of voxel ray tracing for WebGL2, leveraging modern GPU capabilities for real-time rendering.
*   **Usage:** Used in web-based voxel games and applications [S1, unofficial].

## Sources

[S1] chris-redfield/voxel-engine-webgl2, https://github.com/chris-redfield/voxel-engine-webgl2, fetched 2026-11-05 (unofficial)
