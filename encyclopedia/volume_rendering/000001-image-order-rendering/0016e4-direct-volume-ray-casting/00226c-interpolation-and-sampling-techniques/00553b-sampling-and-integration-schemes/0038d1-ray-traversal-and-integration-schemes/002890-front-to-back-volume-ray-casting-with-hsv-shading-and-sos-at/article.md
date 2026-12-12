# Front-to-Back Volume Ray Casting with HSV Shading and SOS/Attenuation/Reflection Filtering

Also called: Front-to-Back Volume Ray Casting

## Overview
This method is a direct volume rendering technique that casts rays from the camera through each pixel into a 3D volume, samples voxel values along the ray, and composites the result using front-to-back alpha blending [S1, unofficial]. It distinguishes itself from standard ray casting by applying filtering based on Scalar Output Scalar (SOS), Attenuation, and Reflection values, converting volume data to RGB using HSV color space, and using a fixed-step traversal with early termination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `uBackCoord`: A 2D texture storing the exit point coordinates (RGB) for each pixel [S1, unofficial].
    *   `uSliceMaps`: An array of 2D textures storing the volume slices, arranged in a sprite sheet layout [S1, unofficial].
    *   `frontColor`: Varying vector from the vertex shader containing the entry point coordinates (RGB) [S1, unofficial].
    *   `uStepsI`: Integer constant for the number of steps per ray (typically 144) [S1, unofficial].
    *   `uOpacityVal`: Uniform float controlling opacity scaling [S1, unofficial].
    *   `uSlicesOverX`, `uSlicesOverY`: Uniform floats defining the sprite sheet grid dimensions [S1, unofficial].
    *   `uNumberOfSlices`: Uniform float defining the total number of slices in the volume [S1, unofficial].
    *   `minSos`, `maxSos`: Thresholds for the first component (SOS) of the volume value [S1, unofficial].
    *   `minAtten`, `maxAtten`: Thresholds for the second component (Attenuation) of the volume value [S1, unofficial].
    *   `minRefl`, `maxRefl`: Thresholds for the third component (Reflection) of the volume value [S1, unofficial].
*   **Outputs:**
    *   `gl_FragColor`: The final composited color and alpha for the pixel [S1, unofficial].

**Data Structures:**
*   **Volume Storage:** The 3D volume is stored as a series of 2D textures (`uSliceMaps`) arranged in a sprite sheet [S1, unofficial]. The Z-dimension is mapped to the sprite sheet index, while the X and Y dimensions are mapped to the texture coordinates within the sprite [S1, unofficial].
*   **Ray Endpoints:** Entry and exit points are stored in 2D textures (`uBackCoord` for exit, `frontColor` varying for entry) to avoid recomputing ray intersections in the fragment shader [S1, unofficial].

**Numbered Steps:**
1.  **Calculate Texture Coordinates:** Compute normalized texture coordinates `texC` from the fragment position `pos`:
    $$ texC = \frac{(pos.xy / pos.w) + 1.0}{2.0} $$
2.  **Retrieve Exit Point:** Sample the exit point from the `uBackCoord` texture:
    $$ backColor = texture2D(uBackCoord, texC) $$
3.  **Compute Ray Direction:** Calculate the direction vector `dir` by subtracting the entry point (`frontColor.rgb`) from the exit point (`backColor.rgb`):
    $$ dir = backColor.rgb - frontColor.rgb $$
4.  **Initialize Position:** Set the current volume position `vpos` to the entry point:
    $$ vpos = frontColor $$
5.  **Compute Step Vector:** Calculate the step size vector `Step`:
    $$ Step = \frac{dir}{uStepsF} $$
    where `uStepsF = float(uStepsI)` [S1, unofficial].
6.  **Initialize Accumulators:** Initialize the accumulation buffer `accum` and sample buffer `sample` to zero:
    $$ accum = vec4(0, 0, 0, 0) $$
    $$ sample = vec4(0, 0, 0, 0) $$
7.  **Ray Marching Loop:** Loop `i` from 0 to `uStepsI - 1`:
    a.  **Sample Volume:** Get the volume value at `vpos.xyz` using `getVolumeValue`. This function returns a `vec3` representing SOS, Attenuation, and Reflection values [S1, unofficial].
    b.  **Filtering:** If the sampled value fails any threshold check, set `colorValue` to `vec4(0.0)` and skip shading:
        *   If `gray_val.z < 0.05` OR `gray_val.x < minSos` OR `gray_val.x > maxSos` OR `gray_val.y < minAtten` OR `gray_val.y > maxAtten` OR `gray_val.z < minRefl` OR `gray_val.z > maxRefl`, then discard sample [S1, unofficial].
    c.  **Compute Color Value:** If the sample passes filtering, compute `colorValue`:
        $$ colorValue.x = gray\_val.x $$
        $$ colorValue.y = 1.0 - \frac{gray\_val.y}{0.6} $$
        $$ colorValue.z = gray\_val.z $$
        $$ colorValue.w = 0.1 $$
    d.  **Compute Sample Alpha:** Calculate the alpha for the current sample:
        $$ sample.a = colorValue.w \times uOpacityVal \times \left(\frac{1.0}{uStepsF}\right) $$
    e.  **Compute Sample RGB:** Convert HSV to RGB and blend with background:
        $$ sample.rgb = (1.0 - accum.a) \times hsv2rgb(colorValue.rgb) \times sample.a $$
    f.  **Accumulate:** Add the sample to the accumulator:
        $$ accum += sample $$
    g.  **Early Termination (Opacity):** If `accum.a >= 1.0`, break the loop [S1, unofficial].
    h.  **Advance Position:** Update the volume position:
        $$ vpos.xyz += Step $$
    i.  **Boundary Check:** If `vpos.x`, `vpos.y`, or `vpos.z` is outside the range `[0.0, 1.0]`, break the loop [S1, unofficial].
8.  **Output:** Write `accum` to `gl_FragColor` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec4:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=0.0):
        self.x, self.y, self.z, self.w = x, y, z, w
    @property
    def rgb(self):
        return (self.x, self.y, self.z)
    @property
    def xyz(self):
        return (self.x, self.y, self.z)
    def __iadd__(self, other):
        self.x += other.x; self.y += other.y; self.z += other.z; self.w += other.w
        return self

def texture2D(tex_array, uv):
    # Simulates GLSL texture2D lookup on a 2D array
    h, w = len(tex_array), len(tex_array[0])
    u, v = uv[0], uv[1]
    col = int(u * (w - 1))
    row = int(v * (h - 1))
    val = tex_array[row][col]
    return Vec4(val[0], val[1], val[2], val[3] if len(val) > 3 else 0.0)

def hsv2rgb(h, s, v):
    if s == 0.0:
        return (v, v, v)
    h_prime = h * 6.0
    sector = int(h_prime)
    f = h_prime - sector
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    if sector == 0: return (v, t, p)
    elif sector == 1: return (q, v, p)
    elif sector == 2: return (p, v, t)
    elif sector == 3: return (p, q, v)
    elif sector == 4: return (t, p, v)
    else: return (v, p, q)

def get_volume_value(volpos, uSliceMaps, uSlicesOverX, uSlicesOverY, uNumberOfSlices):
    slices_per_sprite = uSlicesOverX * uSlicesOverY
    s1_original = int(volpos.z * uNumberOfSlices)
    tex1_index = int(s1_original / slices_per_sprite)
    s1 = s1_original % slices_per_sprite
    dx1 = (s1 / uSlicesOverX) - int(s1 / uSlicesOverX)
    dy1 = int(s1 / uSlicesOverY) / uSlicesOverY
    texpos1_x = dx1 + (volpos[0] / uSlicesOverX)
    texpos1_y = dy1 + (volpos[1] / uSlicesOverY)
    val = texture2D(uSliceMaps[tex1_index], (texpos1_x, texpos1_y))
    return (val.x, val.y, val.z)

def ray_casting(pos, frontColor, uBackCoord, uSliceMaps, uStepsI, uOpacityVal, 
                uSlicesOverX, uSlicesOverY, uNumberOfSlices, minSos, maxSos, 
                minAtten, maxAtten, minRefl, maxRefl):
    texC = ((pos[0] / pos[3] + 1.0) / 2.0, (pos[1] / pos[3] + 1.0) / 2.0)
    backColor = texture2D(uBackCoord, texC)
    dir_vec = (backColor.x - frontColor.x, backColor.y - frontColor.y, backColor.z - frontColor.z)
    vpos = frontColor.xyz
    uStepsF = float(uStepsI)
    Step = (dir_vec[0]/uStepsF, dir_vec[1]/uStepsF, dir_vec[2]/uStepsF)
    accum = Vec4(0.0, 0.0, 0.0, 0.0)
    sample = Vec4(0.0, 0.0, 0.0, 0.0)
    
    for i in range(uStepsI):
        gray_val = get_volume_value(vpos, uSliceMaps, uSlicesOverX, uSlicesOverY, uNumberOfSlices)
        if (gray_val[2] < 0.05 or gray_val[0] < minSos or gray_val[0] > maxSos or
            gray_val[1] < minAtten or gray_val[1] > maxAtten or
            gray_val[2] < minRefl or gray_val[2] > maxRefl):
            colorValue = Vec4(0.0, 0.0, 0.0, 0.0)
        else:
            colorValue = Vec4(gray_val[0], 1.0 - gray_val[1] / 0.6, gray_val[2], 0.1)
        
        sample.w = colorValue.w * uOpacityVal * (1.0 / uStepsF)
        rgb = hsv2rgb(colorValue.x, colorValue.y, colorValue.z)
        sample.x = (1.0 - accum.w) * rgb[0] * sample.w
        sample.y = (1.0 - accum.w) * rgb[1] * sample.w
        sample.z = (1.0 - accum.w) * rgb[2] * sample.w
        
        accum += sample
        if accum.w >= 1.0:
            break
        vpos = (vpos[0] + Step[0], vpos[1] + Step[1], vpos[2] + Step[2])
        if vpos[0] < 0.0 or vpos[0] > 1.0 or vpos[1] < 0.0 or vpos[1] > 1.0 or vpos[2] < 0.0 or vpos[2] > 1.0:
            break
    return accum
```

**Parameters:**
*   `uStepsI`: Integer constant, typically 144 [S1, unofficial].
*   `uOpacityVal`: Float, controls opacity scaling [S1, unofficial].
*   `minSos`, `maxSos`: Floats, thresholds for SOS component [S1, unofficial].
*   `minAtten`, `maxAtten`: Floats, thresholds for Attenuation component [S1, unofficial].
*   `minRefl`, `maxRefl`: Floats, thresholds for Reflection component [S1, unofficial].
*   `uSlicesOverX`, `uSlicesOverY`: Floats, sprite sheet dimensions [S1, unofficial].
*   `uNumberOfSlices`: Float, total number of slices [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds Access:** The loop breaks if `vpos` goes outside `[0, 1]` to prevent memory access errors [S1, unofficial].
*   **Opacity Saturation:** The loop breaks if `accum.a >= 1.0` to save computation [S1, unofficial].
*   **Alpha Clamping:** Accumulated alpha can exceed 1.0 due to floating-point precision; it should be clamped to 1.0 [S1, unofficial].
*   **Ray Length:** The method uses a fixed number of steps rather than checking ray length against volume bounds, relying on the boundary check of `vpos` [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of steps per ray (fixed at 144) [S1, unofficial]. Early termination can reduce the average number of steps [S1, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the size of the volume data stored in 2D textures [S1, unofficial].
*   **Performance:** The fixed step size simplifies the loop but may lead to aliasing or inefficiency if the step size is not appropriate for the volume density [S1, unofficial]. The method is efficient due to early termination and fixed iteration count [S1, unofficial].
*   **Strengths:** Simple implementation, fast due to fixed steps and early termination, effective filtering of irrelevant data [S1, unofficial].
*   **Limitations:** Fixed step size may not adapt to varying density, potentially leading to visual artifacts in sparse or dense regions [S1, unofficial]. The HSV shading model may not accurately represent physical light transport [S1, unofficial].
*   **When to Use:** Suitable for real-time visualization where performance is critical and the volume data has distinct SOS, Attenuation, and Reflection characteristics that can be filtered [S1, unofficial].
*   **When Not to Use:** When high accuracy in light transport is required, or when the volume has highly varying density that requires adaptive stepping [S1, unofficial].

## Background
This method originates from a practical implementation of direct volume rendering using OpenGL shaders, focusing on efficient traversal and simple shading models [S1, unofficial]. The use of HSV color space for shading is a common technique in volume rendering to provide intuitive control over color mapping [S1, unofficial]. The filtering based on SOS, Attenuation, and Reflection suggests an application in medical or scientific visualization where these physical properties are relevant [S1, unofficial].

## Sources
[S1] levl-dev/VolumeRayCasting_0, https://github.com/levl-dev/VolumeRayCasting_0, fetched 2026-10-26 (unofficial)
