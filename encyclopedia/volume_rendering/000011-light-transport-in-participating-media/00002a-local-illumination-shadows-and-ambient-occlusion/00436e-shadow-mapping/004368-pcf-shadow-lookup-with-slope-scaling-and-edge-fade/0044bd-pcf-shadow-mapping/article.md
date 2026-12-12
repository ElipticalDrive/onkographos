# PCF Shadow Mapping

Also called: Percentage-Closer Filtering Shadows, Soft Shadow Mapping

## Overview
PCF Shadow Mapping renders shadows by comparing a fragment's depth in light space to a pre-rendered depth texture, using a 3x3 sampling grid with Percentage-Closer Filtering (PCF) to produce soft shadow edges [S1, unofficial]. It differs from basic shadow mapping by replacing the binary shadow test with a spatial average of multiple samples to smooth the light-to-shadow transition [S1, unofficial]. It builds on [PCF Shadow Lookup with Slope Scaling and Edge Fade](10994-pcf-shadow-lookup-with-slope-scaling-and-edge-fade.md), which provides the foundational depth comparison and biasing logic, while PCF Shadow Mapping specifically implements the multi-tap filtering kernel to achieve the softening effect [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Fragment world position (`FragPos`), light space transformation matrix (`lightSpaceMatrix`), shadow map texture (`shadowMap`), bias value (`bias`), and shadow map resolution [S1, unofficial].
*   **Output:** A float shadow factor (`shadow`) in the range [0.0, 1.0], where 0.0 represents fully lit and 1.0 represents fully shadowed [S1, unofficial].

**Data Structures:**
*   `shadowMap`: A 2D depth texture configured at a resolution of 4096 × 4096 [S1, unofficial].
*   `lightSpaceMatrix`: A 4x4 matrix transforming world coordinates to the light's clip space [S1, unofficial].

**Parameters:**
*   `bias`: A hardcoded offset of 0.001 to prevent self-shadowing artifacts [S1, unofficial].
*   `shadowMap resolution`: 4096 × 4096 [S1, unofficial].

**Steps:**
1. Transform the fragment's world position to light space:
   $$ \text{fragPosLightSpace} = \text{lightSpaceMatrix} \times \begin{bmatrix} \text{FragPos} \\ 1.0 \end{bmatrix} $$
2. Perform perspective division to obtain normalized device coordinates (NDC):
   $$ \text{projCoords} = \frac{\text{fragPosLightSpace}.xyz}{\text{fragPosLightSpace}.w} $$
3. Map coordinates from the NDC range $[-1, 1]$ to the texture coordinate range $[0, 1]$:
   $$ \text{projCoords} = \text{projCoords} \times 0.5 + 0.5 $$
4. Fetch the closest depth value from the shadow map at the projected 2D coordinates:
   $$ \text{closestDepth} = \text{texture}(\text{shadowMap}, \text{projCoords}.xy).r $$
5. Extract the current fragment's depth from light space:
   $$ \text{currentDepth} = \text{projCoords}.z $$
6. Compute the texel size for filtering based on the shadow map resolution:
   $$ \text{texelSize} = \frac{1.0}{\text{textureSize}(\text{shadowMap}, 0)} $$
7. Initialize the shadow accumulator to 0.0 [S1, unofficial].
8. Loop through a 3x3 grid of offsets ($x$ from -1 to 1, $y$ from -1 to 1):
   *   Sample the shadow map at the offset position:
       $$ \text{pcfDepth} = \text{texture}(\text{shadowMap}, \text{projCoords}.xy + \text{vec2}(x, y) \times \text{texelSize}).r $$
   *   Compare the fragment's depth against the sampled depth, applying the bias:
       $$ \text{isShadow} = \begin{cases} 1.0 & \text{if } \text{currentDepth} - \text{bias} > \text{pcfDepth} \\ 0.0 & \text{otherwise} \end{cases} $$
   *   Add the result to the accumulator [S1, unofficial].
9. Average the 9 samples by dividing the accumulator by 15.0 [S1, unofficial].
10. If the fragment depth exceeds 1.0 (indicating the fragment is outside the light's view frustum), force the shadow to 0.0 (fully lit) to avoid sampling undefined depth values [S1, unofficial].

**Formula:**
$$ \text{shadow} = \frac{1}{15} \sum_{x=-1}^{1} \sum_{y=-1}^{1} \text{step}(\text{pcfDepth}, \text{currentDepth} - \text{bias}) $$
where $\text{pcfDepth}$ is the sampled shadow map depth, $\text{currentDepth}$ is the fragment's light-space depth, and $\text{bias}$ prevents self-shadowing artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_size(tex, level):
    # Returns (width, height) of the texture
    return (4096, 4096)

def pcf_shadow_mapping(FragPos, lightSpaceMatrix, shadowMap, bias=0.001):
    # 1. Transform to light space
    fragPosLightSpace = lightSpaceMatrix * vec4(FragPos, 1.0)
    
    # 2. Perspective divide
    projCoords = fragPosLightSpace.xyz / fragPosLightSpace.w
    
    # 3. Map to [0, 1]
    projCoords = projCoords * 0.5 + 0.5
    
    # 4. Fetch closest depth
    closestDepth = texture(shadowMap, projCoords.xy).r
    
    # 5. Current depth
    currentDepth = projCoords.z
    
    # 6. Texel size
    width, height = texture_size(shadowMap, 0)
    texelSize = vec2(1.0 / width, 1.0 / height)
    
    # 7. Initialize accumulator
    shadow = 0.0
    
    # 8. Loop 3x3 grid
    for x in range(-1, 2):
        for y in range(-1, 2):
            pcfDepth = texture(shadowMap, projCoords.xy + vec2(x, y) * texelSize).r
            if currentDepth - bias > pcfDepth:
                shadow += 1.0
            else:
                shadow += 0.0
                
    # 9. Average
    shadow /= 15.0
    
    # 10. Out-of-frustum check
    if projCoords.z > 1.0:
        shadow = 0.0
        
    return shadow
```

**Edge Cases and Pitfalls:**
*   **Shadow Acne vs. Peter-Panning:** The fixed bias of 0.001 mitigates shadow acne but may cause peter-panning if set too large, or fail to prevent acne if too small [S1, unofficial].
*   **Out-of-Frustum Sampling:** Fragments with depth > 1.0 in light space are outside the light's frustum [S1, unofficial]. Sampling these coordinates from the shadow map may yield undefined values [S1, unofficial]. The method explicitly forces these to 0.0 (fully lit) [S1, unofficial].

## Subtopics

### Large Kernel PCF for Shadow Maps
A variant that uses a 5x5 grid pattern instead of the standard 3x3 to soften volumetric shadows [S2, unofficial]. It increases frame time from 3.24 ms/frame to 7.63 ms/frame in default configurations and scales with particle count and step count [S2, unofficial]. It is not recommended because increasing the Simpson's rule step count provides better shadow softening at a lower cost [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method performs a fixed number of texture samples (9 for 3x3, 25 for 5x5 large kernel) [S2, unofficial]. The source notes that adding PCF increases frame time from 3.24 ms/frame to 7.63 ms/frame in the context of volumetric particle rendering [S2, unofficial].
*   **Memory Complexity:** Depends on the shadow map resolution [S1, unofficial]. The source specifies a 4096 × 4096 shadow map [S1, unofficial].
*   **Strengths:** Produces soft, anti-aliased shadow edges compared to hard-edged basic shadow mapping [S1, unofficial].
*   **Limitations:** Performance cost increases with kernel size [S2, unofficial]. Large kernels (5x5) are computationally expensive and may be less efficient than other softening techniques like increasing integration steps in volumetric rendering [S2, unofficial].
*   **When to use:** When soft shadow edges are desired and performance allows for multiple texture samples per fragment [S1, unofficial].
*   **When not to use:** When performance is critical and the visual benefit of soft shadows is outweighed by the cost, or when other methods (like step count increases in volumetric rendering) provide better softening at lower cost [S2, unofficial].

## Background
PCF Shadow Mapping is a standard technique in real-time rendering to soften shadow boundaries [S1, unofficial]. The specific implementation details (3x3 grid, bias of 0.001, division by 15.0) are documented in the VoxelEngine project [S1, unofficial]. The concept of large kernel PCF for shadow maps references Reeves, Salesin, and Cook (1987) [S2, unofficial].

## Sources
[S1] GitHub Repo for VoxelEngine, https://github.com/TheSlabby/VoxelEngine, fetched 2026-10-29 (unofficial)
[S2] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
