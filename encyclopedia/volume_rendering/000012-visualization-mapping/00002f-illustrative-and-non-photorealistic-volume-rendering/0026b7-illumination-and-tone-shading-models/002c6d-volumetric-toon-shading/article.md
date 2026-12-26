# Volumetric Toon Shading

Also called: Fragment Shader Toon-Shading for Volumes, Interactive volume cartoon shading, Toon-Shading for Volumes, Toon-shading via 3D normal map

## Overview
Volumetric Toon Shading is a non-photorealistic rendering technique that simulates cel shading for volumetric datasets without requiring explicit surface vertices or mesh extraction [S1, unofficial]. It operates directly on fragment-level data using a 3D normal map, allowing for interactive rendering of stylized volumes where features are defined by local gradient properties rather than discrete geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (volume data), a parallel light direction vector $L$, a threshold value, an optional offset, and two user-specified tone values [S1, unofficial].
*   **Output:** A 2D image with discrete tonal shading [S1, unofficial].

**Data Structures:**
1.  **3D Normal Map:** A 3D texture storing gray-scale gradients of the volume data in its RGB components [S1, unofficial].
2.  **Tone Registers:** Two registers holding the user-specified colors for the illuminated and shadowed regions [S1, unofficial].

**Numbered Steps:**
1.  Render a three-dimensional normal map storing gray-scale gradients in the RGB components [S1, unofficial].
2.  Issue the parallel light vector $L$ as a constant value [S1, unofficial].
3.  For each fragment, look up the normal vector $N$ from the 3D normal map and compute the dot product $D = L \cdot N$ using per-fragment arithmetic [S1, unofficial].
4.  Add an optional offset to $D$ before comparison [S1, unofficial].
5.  Use the resulting value to trigger a multiplexer in the texture combiner stage [S1, unofficial].
6.  If the value is greater than $0.5$, the multiplexer outputs the first register; otherwise, it outputs the second register [S1, unofficial].
7.  Write user-specified tones to the two registers to define the final rendered shades [S1, unofficial].

**Formulas:**
*   Normal lookup: $N(x, y, z) = \text{sample}(\text{NormalMap}, (x, y, z))$ [S1, unofficial]
*   Dot product: $D = L \cdot N = L_x N_x + L_y N_y + L_z N_z$ [S1, unofficial]
*   Adjusted value: $D' = D + \text{offset}$ [S1, unofficial]
*   Selection: $\text{color} = \begin{cases} \text{tone}_1 & \text{if } D' > 0.5 \\ \text{tone}_2 & \text{otherwise} \end{cases}$ [S1, unofficial]

**Parameters:**
*   **Threshold:** Fixed at $0.5$ in the source, separating illuminated points from shadow points [S1, unofficial].
*   **Offset:** An additive constant applied to $D'$ before comparison, allowing arbitrary mapping of shades to tones [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def sample_3d_texture(tex, pos):
    # Nearest-neighbor lookup for a 3D array/texel
    ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
    return tex[ix, iy, iz]

def volumetric_toon_shading(fragment_pos, normal_map_3d, light_dir, 
                            tone_1, tone_2, threshold=0.5, offset=0.0):
    # 1. Look up normal from 3D normal map (RGB stores gray-scale gradients)
    N = sample_3d_texture(normal_map_3d, fragment_pos)
    
    # 2. Compute dot product with light direction (constant vector)
    D = dot(N, light_dir)
    
    # 3. Apply offset for arbitrary tone mapping
    D_adjusted = D + offset
    
    # 4. Trigger multiplexer logic based on threshold
    if D_adjusted > threshold:
        return tone_1
    else:
        return tone_2
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Requires storage for the 3D normal map at volume resolution and two tone registers [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Interactive performance due to hardware-accelerated fragment shading and texture combiners; avoids the need for explicit surface vertices [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** When interactive stylized volume rendering is required without mesh extraction [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method adapts polygonal toon-shading techniques to volumetric data, where the general idea was originally described for polygonal objects [S1, unofficial]. It replaces vertex-based normal interpolation with per-fragment gradient lookup via a 3D normal map [S1, unofficial]. The approach integrates directly with direct volume rendering algorithms via 3D texture maps and can be combined with hatch-based rendering methods [S1, unofficial].

## Sources
[S1] Interactive volume illustration, https://openalex.org/W2147354080, fetched 2026-10-27 (unofficial)
