# Entry Point Adjustment

Also called: Flowing through volume, Inside-volume rendering, Raycasting Volume Rendering with Entry Point Adjustment

## Overview
Entry Point Adjustment is a volume rendering technique where the camera or volume is scaled such that the viewer enters the volume's bounding box [S1, unofficial]. To prevent the view from disappearing when the camera position exceeds the back face of the volume, the ray entry point is dynamically shifted forward along the ray direction based on a scale coefficient [S1, unofficial]. An alternative suggested method to handle visibility through the volume is Plane Clipping [S1, unofficial].

## How it works
The method operates in two rendering passes: a pre-pass to determine exit points and a main pass for ray marching with dynamic entry adjustment [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `VolumeTex`: 3D texture containing volumetric scalar data [S1, unofficial].
    *   `TransferFunc`: 1D texture mapping scalar values to RGBA color/opacity [S1, unofficial].
    *   `ExitPoints`: 2D texture storing exit coordinates of rays passing through the back face [S1, unofficial].
    *   `ScreenSize`: Uniform vector $(W, H)$ representing the framebuffer dimensions [S1, unofficial].
    *   `StepSize`: Uniform float controlling the distance between samples along the ray [S1, unofficial].
    *   `AlphaReduce`: Uniform float multiplier applied to alpha to increase transparency [S1, unofficial].
    *   `scaleCoeff`: Uniform float representing the scaling factor of the volume/camera position [S1, unofficial].
*   **Outputs**:
    *   `FragColor`: Final accumulated color and opacity for each pixel [S1, unofficial].

### Data Structures
1.  **ExitPoints Texture**: A 2D texture where each texel stores a 3D vector $(x, y, z)$ representing the world-space exit coordinate of the ray passing through the back face of the volume bounding box [S1, unofficial].
2.  **Volume Texture**: 3D texture with resolution $(N_x, N_y, N_z)$ storing volumetric data [S1, unofficial].
3.  **Transfer Function**: 1D texture mapping input scalar values to RGBA output [S1, unofficial].

### Numbered Steps

**Pass 1: Back-Face Rasterization**
1.  Bind a Framebuffer Object (FBO) with a 2D color attachment texture (`ExitPoints`) [S1, unofficial].
2.  Render the back face of the volume's bounding box [S1, unofficial].
3.  Store the exit coordinates of rays passing through the back face into the `ExitPoints` texture [S1, unofficial].
4.  Unbind the FBO [S1, unofficial].

**Pass 2: Front-Face Ray Marching with Adjustment**
1.  Render the front face of the volume bounding box to the screen [S1, unofficial].
2.  In the fragment shader, for each pixel:
    a.  Retrieve screen coordinates normalized by `ScreenSize`: $uv = \frac{gl\_FragCoord.xy}{ScreenSize}$ [S1, unofficial].
    b.  Sample the `ExitPoints` texture at $uv$ to get the exit point $\vec{p}_{exit}$ [S1, unofficial].
    c.  Retrieve the entry point $\vec{p}_{entry}$ as an input to the fragment shader (world-space position of the front face vertex) [S1, unofficial].
    d.  **Discard Check**: If $\vec{p}_{entry} == \vec{p}_{exit}$, discard the fragment (ray does not pass through volume or camera is outside) [S1, unofficial].
    e.  **Entry Point Adjustment**:
        i.  If `scaleCoeff` $\ge 2.7$, calculate a temporary shift factor:
            $$ tmp = \min((scaleCoeff - 2.7) \cdot 0.1, 1.0) $$
        ii. Adjust the entry point:
            $$ \vec{p}_{adjusted} = \vec{p}_{entry} + tmp \cdot (\vec{p}_{exit} - \vec{p}_{entry}) $$
        iii. If `scaleCoeff` $< 2.7$, $\vec{p}_{adjusted} = \vec{p}_{entry}$ [S1, unofficial].
    f.  Calculate ray direction: $\vec{d} = \text{normalize}(\vec{p}_{exit} - \vec{p}_{entry})$ [S1, unofficial].
    g.  Calculate total ray length: $L = \|\vec{p}_{exit} - \vec{p}_{entry}\|$ [S1, unofficial].
    h.  Initialize current position $\vec{p} = \vec{p}_{adjusted}$, accumulated color $C_{sum} = (0,0,0,0)$, and accumulated length $L_{sum} = 0$ [S1, unofficial].
    i.  Calculate step vector: $\vec{s} = \vec{d} \cdot StepSize$ [S1, unofficial].
    j.  Calculate step length: $stepLength = \|\vec{s}\|$ (equivalent to $StepSize$ since $\vec{d}$ is normalized) [S1, unofficial].
    k.  **Ray Marching Loop** (up to 16,000 iterations):
        i.  Sample volume: $v = \text{texture}(VolumeTex, \vec{p})$ [S1, unofficial].
        ii. Sample transfer function: $c = \text{texture}(TransferFunc, v.a)$ [S1, unofficial].
        iii. Apply alpha reduction: $c.a = c.a \cdot AlphaReduce$ [S1, unofficial].
        iv. Front-to-back compositing:
            $$ C_{sum} = C_{sum} + (1 - C_{sum}.a) \cdot (c.rgb \cdot c.a, c.a) $$
            *(Matches GLSL: `color.rgb *= color.a; colorSum = (1.0f - colorSum.a) * color + colorSum;`)* [S1, unofficial].
        v.  Update length: $L_{sum} += stepLength$ [S1, unofficial].
        vi. **Early Termination**: If $colorSum.a \ge 0.95$, break [S1, unofficial].
        vii. Advance position: $\vec{p} += \vec{s}$ [S1, unofficial].
        viii. **Boundary Check**: If $L_{sum} \ge L$, break [S1, unofficial].
    l.  Output $C_{sum}$ as `FragColor` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(sum(x*x for x in v))

def normalize(v):
    l = length(v)
    return [x/l for x in v]

def texture_3d(tex, pos):
    # Standard hardware 3D texture sampling [G]
    pass

def texture_1d(tex, coord):
    # Standard hardware 1D texture sampling [G]
    pass

def fragment_shader(EntryPoint, gl_FragCoord, ScreenSize, ExitPoints, VolumeTex, TransferFunc, StepSize, AlphaReduce, scaleCoeff):
    # 1. Retrieve Exit Point
    uv = [gl_FragCoord[0] / ScreenSize[0], gl_FragCoord[1] / ScreenSize[1]]
    exit_point = texture_3d(ExitPoints, uv)  # Standard hardware texture sampling [G]
    
    # 2. Check for valid ray (exact match check per source)
    if EntryPoint == exit_point:
        return [0.0, 0.0, 0.0, 0.0]
        
    # 3. Entry Point Adjustment
    if scaleCoeff >= 2.7:
        tmp = min((scaleCoeff - 2.7) * 0.1, 1.0)
        adjusted_entry = [EntryPoint[i] + tmp * (exit_point[i] - EntryPoint[i]) for i in range(3)]
    else:
        adjusted_entry = list(EntryPoint)
        
    # 4. Ray Setup
    ray_direction = normalize([exit_point[i] - EntryPoint[i] for i in range(3)])
    ray_length = length([exit_point[i] - EntryPoint[i] for i in range(3)])
    step_vector = [ray_direction[i] * StepSize for i in range(3)]
    step_length = length(step_vector)  # Equivalent to StepSize since ray_direction is normalized
    
    current_pos = list(adjusted_entry)
    color_sum = [0.0, 0.0, 0.0, 0.0]
    length_accumulated = 0.0
    
    # 5. Ray Marching
    for i in range(16000):
        # Sample Volume
        value = texture_3d(VolumeTex, current_pos)  # Standard hardware texture sampling [G]
        
        # Sample Transfer Function
        color = texture_1d(TransferFunc, value[3])  # Standard hardware texture sampling [G]
        
        # Reduce Alpha
        color[3] *= AlphaReduce
        
        # Front-to-Back Blending
        blended_color = [color[0] * color[3], color[1] * color[3], color[2] * color[3], color[3]]
        color_sum = [(1.0 - color_sum[3]) * blended_color[j] + color_sum[j] for j in range(4)]
        
        # Accumulate Length
        length_accumulated += step_length
        
        # Early Termination
        if color_sum[3] >= 0.95:
            break
            
        # Advance Position
        current_pos = [current_pos[j] + step_vector[j] for j in range(3)]
        
        # Boundary Check
        if length_accumulated >= ray_length:
            break
            
    return color_sum
```

### Parameters
*   `StepSize`: Uniform float controlling the distance between samples along the ray [S1, unofficial].
*   `AlphaReduce`: Uniform float multiplier applied to alpha to increase transparency [S1, unofficial].
*   `scaleCoeff`: Uniform float representing the scaling factor of the volume/camera position. The adjustment threshold is $2.7$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision**: Floating-point comparison `EntryPoint == exit_point` may fail due to precision errors. A distance tolerance check is required in practice [G].
*   **Degenerate Input**: If the camera is exactly on the boundary, `scaleCoeff` logic must handle the transition smoothly. The threshold $2.7$ is arbitrary and specific to the implementation in [S1, unofficial].
*   **Loop Limit**: The loop limit of $16,000$ is fixed [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Strengths**: Allows seamless camera movement inside the volume without clipping artifacts [S1, unofficial].
*   **Limitations**: The adjustment logic uses a fixed threshold of 2.7 for `scaleCoeff` [S1, unofficial].
*   **When to Use**: When the application requires the user to "fly through" or be inside the volume data [S1, unofficial].
*   **When Not to Use**: When strict physical accuracy of ray origins is required, or when the volume is very large and fixed loop limits cause performance issues [S1, unofficial].

## Background
The method was discussed in the context of OpenGL/GLSL volume rendering implementations, specifically addressing the issue of "flowing through the volume" where the camera moves inside the bounding box [S1, unofficial]. It is based on techniques shared in online forums and code repositories rather than a single peer-reviewed paper [S1, unofficial]. It builds on [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md).

## Sources
[S1] Volume rendering using ray-casting- flowing through the volume, https://stackoverflow.com/questions/36436620/volume-rendering-using-ray-casting-flowing-through-the-volume, fetched 2026-10-26 (unofficial)
