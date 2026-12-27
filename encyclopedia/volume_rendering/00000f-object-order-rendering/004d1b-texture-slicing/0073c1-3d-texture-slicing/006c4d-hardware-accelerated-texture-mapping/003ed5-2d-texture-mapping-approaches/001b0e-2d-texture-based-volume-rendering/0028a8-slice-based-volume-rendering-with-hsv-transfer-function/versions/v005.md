# Slice-Based Volume Rendering with HSV Transfer Function

Also called: Slice-Based Volume Rendering, Texture Array Volume Rendering

## Overview
Slice-Based Volume Rendering with HSV Transfer Function is a GPU-accelerated object-order technique that renders volumetric data by projecting a series of 2D slices onto the image plane and mapping scalar values to color using a Hue-Saturation-Value (HSV) transfer function [S1, unofficial][S2, unofficial]. It differs from standard 2D texture-based volume rendering by explicitly managing a 2D texture array (sprite sheet) to simulate 3D trilinear filtering via slice indexing, and by computing color in HSV space rather than using a pre-baked 1D RGB texture lookup [S1, unofficial]. It differs from its sibling [Novel Sampling Scheme for Slice Based Volume Rendering](953-novel-sampling-scheme-for-slice-based-volume-rendering.md) by relying on fixed sprite-sheet indexing rather than a novel sampling distribution, and from [Multi-Texture Interpolation](2089-multi-texture-interpolation.md) by using a single texture array with calculated intra-slice coordinates instead of blending multiple distinct texture units [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset stored as a 2D texture array (sprite sheet), camera parameters, and HSV transfer function parameters (`darkness`, `l`, `s`, `hMin`, `hMax`) [S1, unofficial].
*   **Output:** Final RGB color per fragment [S1, unofficial].

**Data Structures:**
*   **Volume Texture:** A 2D texture array or a single large 2D texture acting as a sprite sheet [S1, unofficial].
    *   Layout: Slices are arranged in a grid with `uSlicesOverX` slices arranged horizontally per sprite sheet row [S1, unofficial].
    *   Fields: `uNumberOfSlices` (total slices), `slicesPerSprite` (slices per texture unit), `uSlicesOverX`, `uSlicesOverY` [S1, unofficial].
*   **Vertex Buffers:**
    *   Attribute 0: `Vector3f` (3 floats) for position [S2, unofficial].
    *   Attribute 1: `Vector2f` (2 floats) for UVs (optional) [S2, unofficial].
    *   Attribute 2: `Vector3f` (3 floats) for normals (optional) [S2, unofficial].
*   **Transfer Function Parameters:**
    *   `darkness`: Global brightness/darkness multiplier [S1, unofficial].
    *   `l`: Lightness scaling factor [S1, unofficial].
    *   `s`: Saturation scaling factor [S1, unofficial].
    *   `hMin`, `hMax`: Minimum and maximum hue values [S1, unofficial].
    *   `minSos`, `minRefl`, `minAtten`, `maxSos`, `maxRefl`, `maxAtten`: Threshold parameters for slice selection or filtering (exact usage not detailed) [S1, unofficial].

**Numbered Steps:**
1.  **Geometry Setup:** Bind vertex buffers for position, UVs, and normals, and bind the volume texture to texture unit 0 [S2, unofficial].
2.  **Slice Loop:** Iterate through each slice index `i` from 0 to `numberOfSlices - 1` [S2, unofficial]. Calculate normalized slice position `slicePos = (i / numberOfSlices) - 0.5` and total slice parameter `totalSlices = (0.5 + i) / numberOfSlices` [S2, unofficial]. Pass these as shader uniforms `sliceNumber` and `totalSlices` [S2, unofficial]. Draw the slice geometry using `glDrawElements` [S2, unofficial].
3.  **Fragment Shader - Texture Indexing:** Compute the 3D volume position `volpos` [S1, unofficial]. Calculate `s1Original = floor(volpos.z * uNumberOfSlices)` [S1, unofficial]. Determine texture array index `tex1Index = int(floor(s1Original / slicesPerSprite))` [S1, unofficial]. Compute intra-slice coordinates `s1 = mod(s1Original, slicesPerSprite)`, `dx1 = fract(s1 / uSlicesOverX)`, `dy1 = floor(s1 / uSlicesOverY) / uSlicesOverY` [S1, unofficial]. Compute normalized texture coordinates `texpos1.x = dx1 + (volpos.x / uSlicesOverX)` and `texpos1.y = dy1 + (volpos.y / uSlicesOverY)` [S1, unofficial]. Sample the volume value using `tex1Index` and `texpos1` with trilinear filtering [S1, unofficial].
4.  **Fragment Shader - HSV Transfer Function:** Map the sampled scalar value to HSV space [S1, unofficial]. Apply scaling: `H = map(value, hMin, hMax)`, `S = value * s`, `V = value * l * darkness` [S1, unofficial]. Convert HSV to RGB: normalize hue `hue /= 60.0`, determine sector `i = int(hue)`, fractional part `ff = hue - float(i)`, calculate `p = V * (1.0 - S)`, `q = V * (1.0 - (S * ff))`, `t = V * (1.0 - (S * (1.0 - ff)))` [S1, unofficial]. Assign RGB based on sector `i` using piecewise linear interpolation [S1, unofficial].
5.  **Output:** Return the final RGB color [S1, unofficial].

**Pseudocode:**
```python
import math

def fract(x):
    return x - math.floor(x)

def hsv_to_rgb(h, s, v):
    hue_norm = h / 60.0
    sector = int(hue_norm)
    ff = hue_norm - float(sector)
    p = v * (1.0 - s)
    q = v * (1.0 - (s * ff))
    t = v * (1.0 - (s * (1.0 - ff)))
    if sector == 0: return (v, t, p)
    elif sector == 1: return (q, v, p)
    elif sector == 2: return (p, v, t)
    elif sector == 3: return (p, q, v)
    elif sector == 4: return (t, p, v)
    elif sector == 5: return (v, p, q)
    else: return (0.0, 0.0, 0.0)

def render_slices(numberOfSlices, uNumberOfSlices, uSlicesOverX, uSlicesOverY, slicesPerSprite, darkness, lightness, saturation, hMin, hMax, volume_texture, slice_quads):
    # Guard against division by zero [G]
    if uSlicesOverX == 0 or uSlicesOverY == 0:
        raise ValueError("uSlicesOverX and uSlicesOverY must be non-zero")
        
    for i in range(numberOfSlices):
        slicePos = (i / numberOfSlices) - 0.5
        totalSlices = (0.5 + i) / numberOfSlices
        # Set shader uniforms: sliceNumber = slicePos, totalSlices = totalSlices [S2, unofficial]
        # Bind vertex buffers (pos, UVs, normals) and draw slice geometry [S2, unofficial]

        for volpos in slice_quads:
            # 1. Texture Array Indexing [S1, unofficial]
            s1Original = math.floor(volpos.z * uNumberOfSlices)
            tex1Index = int(math.floor(s1Original / slicesPerSprite))
            s1 = math.fmod(s1Original, slicesPerSprite)
            dx1 = fract(s1 / uSlicesOverX)
            dy1 = math.floor(s1 / uSlicesOverY) / uSlicesOverY
            texpos1_x = dx1 + (volpos.x / uSlicesOverX)
            texpos1_y = dy1 + (volpos.y / uSlicesOverY)

            # 2. Sample volume value using tex1Index and texpos1 with trilinear filtering [S1, unofficial]
            volumeValue = volume_texture.sample(tex1Index, texpos1_x, texpos1_y)

            # 3. HSV Transfer Function [S1, unofficial]
            hue = hMin + (hMax - hMin) * volumeValue
            sat = volumeValue * saturation
            val = volumeValue * lightness * darkness

            # 4. Convert HSV to RGB [S1, unofficial]
            rgb = hsv_to_rgb(hue, sat, val)
            
            # 5. Return final RGB color [S1, unofficial]
            yield rgb
```

**Edge Cases and Pitfalls:**
*   **Texture Array Indexing:** Miscalculation of `tex1Index` or intra-slice coordinates (`dx1`, `dy1`) leads to incorrect slice selection or coordinate wrapping artifacts [S1, unofficial].
*   **Precision:** Floating-point precision in `floor` and `mod` operations can cause slice boundary artifacts if not handled carefully [S1, unofficial].

## Subtopics

### [Slice-based Volume Rendering using Pixel Bender](5445-slice-based-volume-rendering-using-pixel-bender.md)
A real-time volume rendering technique that uses view-aligned slices and a static set of cross sections, implemented via Pixel Bender shaders. It renders volume data directly without building an isosurface, allowing translucent cross-sections and per-slice visibility toggling, unlike surface rendering methods such as marching cubes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Simple implementation, leverages GPU texture filtering, flexible color mapping via HSV [S1, unofficial].
*   **Limitations:** Slice alignment artifacts, potential for z-fighting if slices are too thin, overhead of loop management [S2, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The method is derived from general slice-based volume rendering techniques, adapted for GPU implementation with HSV transfer functions [S1, unofficial][S2, unofficial].
*   **History:** Developed as part of various unofficial implementations for real-time volume rendering, leveraging OpenGL and shader programming [S1, unofficial][S2, unofficial].
*   **Usage:** Not given in the sources.

## Sources
[S1] levl-dev/VolumeRayCasting_0, https://github.com/levl-dev/VolumeRayCasting_0, fetched 2026-10-26 (unofficial)
[S2] abhishektrip/SliceBasedVolumeRendering, https://github.com/abhishektrip/SliceBasedVolumeRendering, fetched 2026-10-27 (unofficial)
