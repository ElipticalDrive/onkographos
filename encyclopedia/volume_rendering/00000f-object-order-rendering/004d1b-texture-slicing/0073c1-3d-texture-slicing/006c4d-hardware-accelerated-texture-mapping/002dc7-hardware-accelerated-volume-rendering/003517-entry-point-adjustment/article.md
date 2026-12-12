# Entry Point Adjustment

Also called: Flowing through volume, Inside-volume rendering, Raycasting Volume Rendering with Entry Point Adjustment

## Overview
Entry Point Adjustment is a hardware-accelerated volume rendering technique that enables the camera to move inside the volume's bounding box without the scene disappearing [S1, unofficial]. It solves the problem of ray origin placement when the viewer penetrates the volume front face by dynamically shifting the ray entry point forward along the ray direction based on a scale coefficient [S1, unofficial]. Unlike standard raycasting where the entry point is fixed at the front face, this method allows for a "flowing through" effect, distinguishing it from sibling methods like [Back-face rasterized volume rendering](1296-back-face-rasterized-volume-rendering.md) which may rely on static geometry intersections or plane clipping [S1, unofficial].

## How it works
The method operates in two rendering passes, leveraging the shared principles of [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md) regarding texture storage and hardware sampling [G].

### Inputs and Outputs
*   **Inputs:**
    *   `VolumeTex`: A 3D texture containing the scalar volume data [S1, unofficial].
    *   `TransferFunc`: A 1D texture mapping scalar values to color/opacity [S1, unofficial].
    *   `ExitPoints`: A 2D texture storing the 3D exit coordinates of rays passing through the back face of the volume bounding box [S1, unofficial].
    *   `ScreenSize`: A uniform vector $(W, H)$ representing the resolution of the viewport [S1, unofficial].
    *   `StepSize`: A uniform float controlling the distance between samples along the ray [S1, unofficial].
    *   `AlphaReduce`: A uniform float multiplier applied to alpha to increase transparency [S1, unofficial].
    *   `scaleCoeff`: A uniform float representing the scaling factor of the volume, used to determine if the camera is inside [S1, unofficial].
*   **Outputs:**
    *   `FragColor`: The final composited color and alpha for each pixel [S1, unofficial].

### Data Structures
1.  **ExitPoints Texture:** A 2D texture where each texel at normalized screen coordinates $(u, v)$ stores a `vec3` representing the 3D world position where the ray exits the volume's back face [S1, unofficial].
2.  **Volume Texture:** A 3D texture where each texel stores a scalar value in its alpha channel, used for transfer function lookup [S1, unofficial].

### Algorithm Steps
1.  **Back-Face Pass:** Render the back face of the volume's bounding box into a framebuffer object bound to the `ExitPoints` 2D texture [S1, unofficial]. The color of each vertex in the back face is set to its 3D world position [S1, unofficial]. This stores the exit coordinates for all rays passing through the volume [S1, unofficial].
2.  **Front-Face Pass:** Render the front face of the volume bounding box to the screen [S1, unofficial]. The vertex shader passes the 3D world position of the front face vertex as `EntryPoint` to the fragment shader [S1, unofficial].
3.  **Fragment Shader Execution:**
    *   Retrieve the exit point from the `ExitPoints` texture using the current fragment's screen coordinates normalized by `ScreenSize`:
        $$ \text{exitPoint} = \text{texture}(\text{ExitPoints}, \frac{\text{gl\_FragCoord}.st}{\text{ScreenSize}}).xyz $$
    *   **Discard Check:** If `EntryPoint` equals `exitPoint`, the ray does not pass through the volume (or the camera is outside the back face relative to the front) [S1, unofficial]. Discard the fragment [S1, unofficial].
    *   **Ray Direction:** Calculate the normalized ray direction:
        $$ \vec{d} = \text{normalize}(\text{exitPoint} - \text{EntryPoint}) $$
    *   **Entry Point Adjustment:** To handle the "flowing through" effect when the camera is inside the volume:
        *   If `scaleCoeff` $\ge 2.7$:
            $$ \text{tmp} = \min((\text{scaleCoeff} - 2.7) \times 0.1, 1.0) $$
            $$ \text{adjustedEntryPoint} = \text{EntryPoint} + \text{tmp} \times (\text{exitPoint} - \text{EntryPoint}) $$
        *   Else:
            $$ \text{adjustedEntryPoint} = \text{EntryPoint} $$
    *   **Initialization:**
        *   Set current position $\vec{p} = \text{adjustedEntryPoint}$ [S1, unofficial].
        *   Initialize accumulated color `colorSum` = $(0, 0, 0, 0)$ [S1, unofficial].
        *   Calculate step vector $\vec{s} = \vec{d} \times \text{StepSize}$ [S1, unofficial].
        *   Calculate total ray length $L = \|\text{exitPoint} - \text{EntryPoint}\|$ [S1, unofficial].
        *   Calculate step length $l_s = \|\vec{s}\|$ [S1, unofficial].
    *   **Ray Marching Loop:** Iterate up to 16,000 times (or until termination conditions are met) [S1, unofficial]:
        1.  Sample volume: $v = \text{texture}(\text{VolumeTex}, \vec{p}).a$ [S1, unofficial].
        2.  Sample transfer function: $c = \text{texture}(\text{TransferFunc}, v)$ [S1, unofficial].
        3.  Adjust alpha: $c.a = c.a \times \text{AlphaReduce}$ [S1, unofficial].
        4.  Front-to-back blending:
            $$ c.rgb = c.rgb \times c.a $$
            $$ \text{colorSum} = (1.0 - \text{colorSum}.a) \times c + \text{colorSum} $$
        5.  Update length: $L_{sum} += l_s$ [S1, unofficial].
        6.  **Termination:**
            *   If $\text{colorSum}.a \ge 0.95$, break loop [S1, unofficial].
            *   If $L_{sum} \ge L$, break loop [S1, unofficial].
        7.  Advance position: $\vec{p} += \vec{s}$ [S1, unofficial].
    *   Output `colorSum` as `FragColor` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment Shader Logic
def fragment_shader(entry_point: vec3, screen_coords: vec2, screen_size: vec2, 
                    exit_points_tex: sampler2D, volume_tex: sampler3D, 
                    transfer_func: sampler1D, step_size: float, 
                    alpha_reduce: float, scale_coeff: float) -> vec4:
    
    # 1. Retrieve exit point from 2D texture
    normalized_coords = screen_coords / screen_size
    exit_point = texture(exit_points_tex, normalized_coords).xyz
    
    # 2. Check if ray passes through volume
    if entry_point == exit_point:
        # Discard fragment (hardware intrinsic)
        pass
        
    # 3. Calculate ray direction
    ray_direction = normalize(exit_point - entry_point)
    
    # 4. Adjust entry point for inside-volume rendering
    if scale_coeff >= 2.7:
        tmp = min((scale_coeff - 2.7) * 0.1, 1.0)
        current_entry = entry_point + tmp * (exit_point - entry_point)
    else:
        current_entry = entry_point
        
    # 5. Initialize variables
    current_pos = current_entry
    color_sum = vec4(0.0, 0.0, 0.0, 0.0)
    step_vector = ray_direction * step_size
    step_length = length(step_vector)
    total_length = length(exit_point - entry_point)
    accumulated_length = 0.0
    
    # 6. Ray marching loop
    for i in range(16000):
        # Sample volume (scalar stored in alpha channel)
        value = texture(volume_tex, current_pos).a 
        # Sample transfer function
        color = texture(transfer_func, value)
        
        # Reduce alpha for transparency
        color.a *= alpha_reduce
        
        # Front-to-back blending
        color.rgb *= color.a
        color_sum = (1.0 - color_sum.a) * color + color_sum
        
        # Update length
        accumulated_length += step_length
        
        # Termination conditions
        if color_sum.a >= 0.95:
            break
        if accumulated_length >= total_length:
            break
            
        # Advance position
        current_pos += step_vector
        
    return color_sum
```

### Parameters and Typical Values
*   `StepSize`: Controls sampling density. Not given in the sources.
*   `AlphaReduce`: Multiplier for alpha. Not given in the sources.
*   `scaleCoeff`: Threshold for adjustment is 2.7. The adjustment factor is 0.1 per unit above 2.7. These values are specific to the implementation in [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** Floating-point equality check `EntryPoint == exitPoint` may fail due to precision errors. A tolerance-based comparison is recommended in practice [G].
*   **Boundary Conditions:** If the camera is completely outside the volume, the back-face pass may not write valid exit points for all pixels, leading to incorrect ray directions or discarded fragments [S1, unofficial].
*   **Degenerate Input:** If the volume bounding box is degenerate (zero volume), the ray length is zero, and the loop terminates immediately [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables seamless camera movement inside the volume without clipping artifacts [S1, unofficial]. Simple to implement on standard graphics hardware [G].
*   **Limitations:** The "flowing through" effect is heuristic-based and may not perfectly simulate being surrounded by the volume [S1, unofficial]. Performance depends heavily on the number of samples and transfer function lookups [G].
*   **When to use:** When interactive exploration inside the volume is required [S1, unofficial].
*   **When not to use:** When high-fidelity optical correctness is required for internal views, or when performance is critical and the volume is large [G].

## Background
The method was discussed in the context of implementing volume rendering using GLSL and OpenTK, specifically to address the issue of the view disappearing when the camera moves inside the volume's bounding box [S1, unofficial]. It was presented as a solution to "flow through" the volume, contrasting with plane clipping approaches [S1, unofficial]. The implementation relies on standard OpenGL features such as framebuffer objects, 3D textures, and fragment shaders [S1, unofficial].

## Sources
[S1] Volume rendering using ray-casting- flowing through the volume, https://stackoverflow.com/questions/36436620/volume-rendering-using-ray-casting-flowing-through-the-volume, fetched 2026-10-26 (unofficial)
