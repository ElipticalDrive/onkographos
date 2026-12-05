# 3D Box Blur
Also called: blurFragShader

## Overview
A post-processing blur filter that samples a 3D volume at the 8 corners of a small box centered on the current coordinate and averages them [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (`intensityVol`) and uniform parameters defining the sampling geometry [S1, unofficial].
*   **Output:** A blurred color value (`FragColor`) for the current fragment [S1, unofficial].

**Data Structures and Uniforms:**
The method relies on the following GLSL uniforms:
*   `highp sampler3D intensityVol`: The 3D volume texture to sample [S1, unofficial].
*   `float coordZ`: The Z-coordinate of the current sample point in volume space [S1, unofficial].
*   `float dX`: The half-width of the box in the X dimension [S1, unofficial].
*   `float dY`: The half-width of the box in the Y dimension [S1, unofficial].
*   `float dZ`: The half-width of the box in the Z dimension [S1, unofficial].

**Algorithm Steps:**
1.  **Construct Coordinate:** Form the 3D sampling coordinate `vx` using the fragment's texture coordinates (`TexCoord.xy`) and the provided Z-coordinate [S1, unofficial].
    $$ vx = (TexCoord.x, TexCoord.y, coordZ) $$
2.  **Define Offsets:** The box corners are defined by the combinations of offsets $\pm dX, \pm dY, \pm dZ$ [S1, unofficial].
3.  **Sample Corners:** Sample the `intensityVol` at each of the 8 corner coordinates [S1, unofficial].
4.  **Average:** Sum the 8 sampled values and multiply by 0.125 to produce the final color [S1, unofficial].
    $$ FragColor = \left( \sum_{i=1}^{8} sample_i \right) \times 0.125 $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_3d_box_blur(TexCoord, coordZ, dX, dY, dZ, intensityVol):
    # 1. Construct 3D coordinate
    vx = vec3(TexCoord.x, TexCoord.y, coordZ)
    
    # 2. Define the 8 corner offsets
    offsets = [
        vec3(-dX, -dY, -dZ), vec3(-dX, -dY,  dZ),
        vec3(-dX,  dY, -dZ), vec3(-dX,  dY,  dZ),
        vec3( dX, -dY, -dZ), vec3( dX, -dY,  dZ),
        vec3( dX,  dY, -dZ), vec3( dX,  dY,  dZ)
    ]
    
    # 3. Sample and sum
    samp = vec4(0.0)
    for offset in offsets:
        sample_pos = vx + offset
        samp += texture(intensityVol, sample_pos)
        
    # 4. Average
    FragColor = samp * 0.125
    
    return FragColor
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the box extends outside the volume bounds, texture sampling behavior (clamp, repeat, or border color) affects the result [G].
*   **Degenerate Input:** If `dX`, `dY`, or `dZ` are zero, the box collapses to a line or point, effectively becoming a lower-dimensional blur or a single sample [G].

## Subtopics

### Box Blur
A 12-tap box blur that samples along a line with varying weights based on alpha and distance [S2, unofficial]. It differs from the standard 8-tap box blur by using a weighted accumulation rather than a simple average, and by operating along a 1D line segment rather than a 3D cube [S2, unofficial]. Choose this when alpha-based weighting is required for specific visual effects [S2, unofficial].

**Definition:** A 12-tap box blur that samples along a line with varying weights based on alpha and distance [S2, unofficial].

**Steps:**
1.  **Initialize:** Start with the center tap [S2, unofficial].
2.  **Set Count and Sum:** Set `sampleCount` to the alpha of the center tap, and `sum` to the center tap multiplied by its alpha [S2, unofficial].
    $$ sampleCount = centerTap.a $$
    $$ sum = centerTap \times sampleCount $$
3.  **Calculate Step:** Determine the step size for the taps based on the center tap's alpha and the number of taps (`TAPS`) [S2, unofficial].
    $$ lenStep = centerTap.aa \times \left( \frac{1.0}{TAPS - 1.0} \right) $$
4.  **Loop and Sample:** Iterate `TAPS - 1` times [S2, unofficial].
5.  **Sample Points:** In each iteration, sample two points along the step vector [S2, unofficial].
    $$ sampleUV = i.uv1.xyxy + steps \times l $$
6.  **Calculate Weights:** Use `smoothstep` to determine weights based on the difference between the alpha and the step distance `r` [S2, unofficial].
    $$ weight01 = smoothstep(vec2(-0.4, -0.4), vec2(0.0, 0.0), maxLen01 - r) $$
7.  **Accumulate:** Add the weighted samples to the sum and the weights to the sample count [S2, unofficial].
    $$ sum += sample0 \times weight01.x + sample1 \times weight01.y $$
    $$ sampleCount += dot(weight01, vec2(1.0)) $$
8.  **Normalize:** Divide the sum by the total weight (sample count) plus a small epsilon to avoid division by zero [S2, unofficial].
    $$ returnValue = \frac{sum}{1e-5f + sampleCount} $$

**Parameters:**
*   `TAPS`: Number of taps [S2, unofficial]. The source states "12-tap" but describes a loop running `TAPS-1` times sampling two points per iteration, which the source notes as ambiguous [S2, unofficial].

**Edge Cases:**
*   **Division by Zero:** The epsilon `1e-5f` prevents NaN results if `sampleCount` is zero [S2, unofficial].
*   **Alpha Dependency:** The weights depend heavily on the alpha value of the center tap, making this method sensitive to the input volume's alpha channel [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment, as it performs a fixed number of texture lookups [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory, only requiring uniforms and local variables [G].
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.

## Background
*   **Origin:** Not given in the sources.
*   **History and Development:** Not given in the sources.
*   **Usage:** Not given in the sources.

## Sources
[S1] rordenlab/MRIcroWeb, https://github.com/rordenlab/MRIcroWeb, fetched 2026-10-26 (unofficial)
[S2] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
