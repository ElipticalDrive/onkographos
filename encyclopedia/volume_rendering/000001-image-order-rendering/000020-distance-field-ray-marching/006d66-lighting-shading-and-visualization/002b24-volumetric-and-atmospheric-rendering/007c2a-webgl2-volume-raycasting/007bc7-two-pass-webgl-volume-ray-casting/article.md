# Two-Pass WebGL Volume Ray Casting

Also called: Volume Ray Casting with Two-Pass WebGL, WebGL Volume Ray Casting

## Overview
Two-Pass WebGL Volume Ray Casting renders 3D scalar fields as 2D images by casting rays through a volume using a two-pass rendering approach [S1, unofficial]. It solves WebGL's lack of native 3D texture support by storing world-space coordinates of a bounding box's back faces in the first pass and performing ray marching and alpha compositing on the front faces in the second pass [S1, unofficial]. It sets itself apart from [WebGL2 Volume Raycasting](15994-webgl2-volume-raycasting.md) by explicitly separating coordinate generation and ray marching into two distinct render passes to handle WebGL's texture limitations [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Raw voxel intensity files containing 8-bit or 16-bit intensity values ordered by X, Y, and Z, with no headers or metadata [S1, unofficial].
- **Output:** A 2D image where each pixel represents the accumulated color and alpha of the ray passing through the volume [S1, unofficial].

**Data Structures:**
- **Texture Storage:** Since WebGL does not support 3D textures natively, the volume is stored as a 2D PNG image mosaic where Z slices are arranged sequentially [S1, unofficial]. Intensity is encoded in the Alpha channel (ideally A8 format) [S1, unofficial]. A custom sampling function interprets this 2D texture as 3D [S1, unofficial].
- **Render Target 1 (Pass 1):** A texture storing the world-space coordinates (x, y, z) of the back faces of the bounding box, encoded as RGB float values [S1, unofficial].

**Parameters:**
- `steps`: The number of ray marching steps per ray, used to calculate the step size delta [S1, unofficial].
- `MAX_STEPS`: A constant integer defining the maximum number of iterations for the ray marching loop [S1, unofficial].
- `alphaCorrection`: A customizable float parameter used to scale the alpha value of the sampled voxel before compositing [S1, unofficial].

**Steps:**
1. **Pass 1: Generate Back Face Coordinates**
    - **Vertex Shader:** Calculate world-space coordinates for back faces by adding `(0.5, 0.5, 0.5)` to the position (shifting from `[-0.5, 0.5]` to `[0, 1]`) and output as `worldSpaceCoords` [S1, unofficial]. Compute `gl_Position` using `projectionMatrix * modelViewMatrix` [S1, unofficial].
    - **Fragment Shader:** Output the `worldSpaceCoords` as the fragment color `gl_FragColor` [S1, unofficial].
2. **Pass 2: Ray Marching and Compositing**
    - **Vertex Shader:** Calculate `worldSpaceCoords` for front faces by transforming `position + vec3(0.5, 0.5, 0.5)` with `modelMatrix` [S1, unofficial]. Calculate `projectedCoords` using `projectionMatrix * modelViewMatrix` [S1, unofficial].
    - **Fragment Shader Part 1:** Convert `projectedCoords` to NDC by dividing by W, then to UV coordinates in `[0, 1]` range [S1, unofficial]. Sample the texture from Pass 1 using these UVs to get `backPos` [S1, unofficial]. Set `frontPos` to `worldSpaceCoords` [S1, unofficial]. Calculate ray direction `dir = backPos - frontPos` and `rayLength = length(dir)` [S1, unofficial].
    - **Fragment Shader Part 2:** Calculate step size `delta = rayLength / steps` (corrected from the source's `1.0 / steps` to match arbitrary ray lengths) [G]. Calculate `deltaDirection = normalize(dir) * delta` [S1, unofficial]. Initialize `currentPosition = frontPos`, `accumulatedColor = vec4(0.0)`, `accumulatedAlpha = 0.0`, and `accumulatedLength = 0.0` [S1, unofficial].
    - **Fragment Shader Part 3 (Loop):** Sample the volume at `currentPosition` to get `colorSample` [S1, unofficial]. Apply alpha correction: `alphaSample = colorSample.a * alphaCorrection` [S1, unofficial]. Accumulate color: $C_{new} = C_{old} + (1 - \alpha_{old}) \times C_{sample} \times \alpha_{sample}$, where $C$ is color and $\alpha$ is alpha [S1, unofficial]. Accumulate alpha: $\alpha_{new} = \alpha_{old} + \alpha_{sample}$ [S1, unofficial]. Advance ray: `currentPosition += deltaDirection`, `accumulatedLength += length(deltaDirection)` [S1, unofficial]. Terminate if `accumulatedLength >= rayLength` or `accumulatedAlpha >= 1.0` or `i >= MAX_STEPS` [S1, unofficial].
    - **Fragment Shader Part 3 (End):** Output `accumulatedColor` as `gl_FragColor` [S1, unofficial].

**Formulas:**
- Accumulate color: $C_{new} = C_{old} + (1 - \alpha_{old}) \times C_{sample} \times \alpha_{sample}$, where $C$ is color and $\alpha$ is alpha [S1, unofficial].
- Accumulate alpha: $\alpha_{new} = \alpha_{old} + \alpha_{sample}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pass 1 Vertex Shader
def pass1_vertex_shader(position, projectionMatrix, modelViewMatrix):
    worldSpaceCoords = position + vec3(0.5, 0.5, 0.5)
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0)
    return worldSpaceCoords

# Pass 1 Fragment Shader
def pass1_fragment_shader(worldSpaceCoords):
    gl_FragColor = vec4(worldSpaceCoords.x, worldSpaceCoords.y, worldSpaceCoords.z, 1.0)

# Pass 2 Vertex Shader
def pass2_vertex_shader(position, modelMatrix, projectionMatrix, modelViewMatrix):
    worldSpaceCoords = (modelMatrix * vec4(position + vec3(0.5, 0.5, 0.5), 1.0)).xyz
    projectedCoords = projectionMatrix * modelViewMatrix * vec4(position, 1.0)
    return worldSpaceCoords, projectedCoords

# Pass 2 Fragment Shader
def pass2_fragment_shader(worldSpaceCoords, projectedCoords, tex, steps, MAX_STEPS, alphaCorrection, texW, texH, sliceH):
    # Convert projectedCoords to NDC and then to UV coordinates
    texc = vec2(
        ((projectedCoords.x / projectedCoords.w) + 1.0) / 2.0,
        ((projectedCoords.y / projectedCoords.w) + 1.0) / 2.0
    )
    
    # Get back position from Pass 1 texture
    backPos = sample_2d_texture(tex, texc).xyz
    
    # Front position is the world space position of the second render pass
    frontPos = worldSpaceCoords
    
    # Calculate ray direction and length
    dir = backPos - frontPos
    rayLength = length(dir)
    
    # Calculate step size and direction
    delta = rayLength / steps
    deltaDirection = normalize(dir) * delta
    deltaDirectionLength = length(deltaDirection)
    
    # Initialize accumulators
    currentPosition = frontPos
    accumulatedColor = vec4(0.0)
    accumulatedAlpha = 0.0
    accumulatedLength = 0.0
    
    # Ray marching loop
    for i in range(MAX_STEPS):
        # Sample the 3D texture (2D mosaic interpretation)
        colorSample = sample_as_3d_texture(currentPosition, tex, texW, texH, sliceH)
        
        # Apply alpha correction
        alphaSample = colorSample.a * alphaCorrection
        
        # Accumulate color and alpha
        accumulatedColor += (1.0 - accumulatedAlpha) * colorSample * alphaSample
        accumulatedAlpha += alphaSample
        
        # Advance the ray
        currentPosition += deltaDirection
        accumulatedLength += deltaDirectionLength
        
        # Termination conditions
        if accumulatedLength >= rayLength or accumulatedAlpha >= 1.0:
            break
            
    gl_FragColor = accumulatedColor

# Helper: Standard 2D texture sampling
def sample_2d_texture(tex, uv):
    return tex.sample(uv)

# Helper: 2D-to-3D mosaic sampler [G]
def sample_as_3d_texture(pos, tex, texW, texH, sliceH):
    # Maps 3D position to 2D UV coordinates for the Z-slice mosaic layout.
    # Assumes slices are stacked vertically in the 2D texture.
    u = (pos.x + 0.5) / texW
    v = (int(pos.z) * sliceH + pos.y + 0.5) / texH
    return tex.sample(vec2(u, v))
```

**Edge Cases and Pitfalls:**
- **WebGL Limitation:** WebGL does not support 3D textures natively, requiring the 2D mosaic workaround and custom sampling function [S1, unofficial].
- **Precision:** World-space coordinates are stored as RGB float values, which may have precision limitations depending on the hardware [S1, unofficial].
- **Boundary Conditions:** The ray marching loop terminates if the accumulated length exceeds the ray length, the accumulated alpha reaches 1.0, or the maximum number of steps is reached [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Scaling:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to Use:** Not given in the sources. [S1, unofficial]
- **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
- **Origin:** The method is described in "体渲染原理及WebGL实现【Volume Rendering】" by 新缸中之脑 (2023) [S1, unofficial].
- **History and Development:** The article provides a Three.js implementation of volume rendering, highlighting the differences between traditional triangle-based rendering and volume ray casting [S1, unofficial].
- **Where it is Used:** Used in web-based volumetric data exploration, particularly in scenarios where 3D texture support is limited [S1, unofficial].

## Sources
[S1] 体渲染原理及WebGL实现【Volume Rendering】 - 技术栈, https://jishuzhan.net/article/1690897296377516033, fetched 2026-10-30 (unofficial)
