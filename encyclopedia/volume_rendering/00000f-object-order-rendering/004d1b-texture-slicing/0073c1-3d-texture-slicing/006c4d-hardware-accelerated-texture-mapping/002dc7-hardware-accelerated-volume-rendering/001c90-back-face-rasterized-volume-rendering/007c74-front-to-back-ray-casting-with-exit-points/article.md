# Front-to-Back Ray Casting with Exit Points

Also called: Accelerated Volume Rendering, Ray Casting with Backface Culling

## Overview
A GPU-accelerated volume rendering technique that pre-computes entry and exit points for rays passing through a volume's bounding box, storing them in a 2D texture to avoid empty space traversal and backface rasterization overhead. It differs from [Bounding Box Raymarching](2071-bounding-box-raymarching.md) by decoupling ray segment calculation from the fragment shader's main loop, and from [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md) by using a front-to-back compositing order with fixed-step marching rather than back-to-front projection.

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `VolumeTex`: 3D texture containing scalar volume data.
  - `ExitPoints`: 2D texture storing pre-computed exit points for each screen pixel.
  - `TransferFunc`: 1D texture mapping scalar intensity to RGBA color/alpha.
  - `EntryPoint`: Per-fragment input (interpolated from vertex shader) representing the ray start in voxel coordinates.
  - `StepSize`: Uniform float controlling the step length along the ray.
  - `ScreenSize`: Uniform vec2 (window width, height) for normalizing fragment coordinates.
- **Outputs:**
  - `FragColor`: vec4 output containing the final composited color.

**Data Structures:**
- `EntryPoint`: `vec3` in voxel space.
- `ExitPoints`: `sampler2D`, binding 0. Stores `vec3` exit points.
- `VolumeTex`: `sampler3D`, binding 1.
- `TransferFunc`: `sampler1D`, binding 2.

**Algorithm Steps:**
1. **Retrieve Exit Point:** Sample the `ExitPoints` texture using normalized screen coordinates derived from `gl_FragCoord`.
   $$ \text{exitPoint} = \text{texture}(\text{ExitPoints}, \frac{\text{gl\_FragCoord.st}}{\text{ScreenSize}}).\text{xyz} $$
   [S1, unofficial]
2. **Check Validity:** If `EntryPoint` equals `exitPoint`, the ray does not intersect the volume (or intersects at a single point). Discard the fragment. [S1, unofficial]
3. **Initialize Ray:**
   - Calculate direction: $\vec{dir} = \text{exitPoint} - \text{EntryPoint}$.
   - Calculate total length: $len = \|\vec{dir}\|$.
   - Calculate step vector: $\vec{deltaDir} = \frac{\vec{dir}}{\|\vec{dir}\|} \times \text{StepSize}$.
   - Calculate step length: $\text{deltaDirLen} = \|\vec{deltaDir}\|$.
   - Initialize position: $\text{voxelCoord} = \text{EntryPoint}$.
   - Initialize accumulators: $\text{colorAcum} = (0,0,0,0)$, $\text{alphaAcum} = 0$, $\text{lengthAcum} = 0$.
   - Initialize background: $\text{bgColor} = (1,1,1,0)$. [S1, unofficial]
4. **March Loop (max 1600 iterations):**
   a. **Sample Volume:** $I = \text{texture}(\text{VolumeTex}, \text{voxelCoord}).x$. [S1, unofficial]
   b. **Transfer Function:** $\text{colorSample} = \text{texture}(\text{TransferFunc}, I)$. [S1, unofficial]
   c. **Alpha Modulation:** If $\text{colorSample}.a > 0$:
      $$ \text{colorSample}.a = 1.0 - (1.0 - \text{colorSample}.a)^{\text{StepSize} \times 200.0} $$
      This adjusts alpha for variable step sizes, where the base interval is implicitly defined by the factor 200.0. [S1, unofficial]
   d. **Front-to-Back Compositing:**
      $$ \text{colorAcum}.rgb += (1.0 - \text{colorAcum}.a) \times \text{colorSample}.rgb \times \text{colorSample}.a $$
      $$ \text{colorAcum}.a += (1.0 - \text{colorAcum}.a) \times \text{colorSample}.a $$
      [S1, unofficial]
   e. **Advance Ray:**
      $$ \text{voxelCoord} += \vec{deltaDir} $$
      $$ \text{lengthAcum} += \text{deltaDirLen} $$
   f. **Termination Conditions:**
      - If $\text{lengthAcum} \ge len$: Apply background blending and break.
        $$ \text{colorAcum}.rgb = \text{colorAcum}.rgb \times \text{colorAcum}.a + (1 - \text{colorAcum}.a) \times \text{bgColor}.rgb $$
        [S1, unofficial]
      - Else if $\text{colorAcum}.a > 1.0$: Clamp alpha to 1.0 and break. [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment Shader Logic
# Inputs: EntryPoint (vec3), ExitPoints (sampler2D), VolumeTex (sampler3D), 
#         TransferFunc (sampler1D), StepSize (float), ScreenSize (vec2)
# Output: FragColor (vec4)

def main(EntryPoint, ExitPoints, VolumeTex, TransferFunc, StepSize, ScreenSize):
    # 1. Retrieve Exit Point
    # Note: gl_FragCoord is in clip-space/pixel coordinates. 
    # The source divides directly by ScreenSize, implying ScreenSize matches the coordinate space 
    # or the ExitPoints texture was generated with this specific normalization.
    exit_uv = vec2(gl_FragCoord.x, gl_FragCoord.y) / ScreenSize
    exit_point = texture(ExitPoints, exit_uv).xyz
    
    # 2. Check Validity
    if EntryPoint == exit_point:
        discard # No intersection or single point
    
    # 3. Initialize Ray
    dir = exit_point - EntryPoint
    len = length(dir)
    delta_dir = normalize(dir) * StepSize
    delta_dir_len = length(delta_dir)
    voxel_coord = EntryPoint
    color_acum = vec4(0.0)
    alpha_acum = 0.0
    length_acum = 0.0
    bg_color = vec4(1.0, 1.0, 1.0, 0.0)
    
    # 4. March Loop
    for i in range(1600):
        # a. Sample Volume
        intensity = texture(VolumeTex, voxel_coord).x
        
        # b. Transfer Function
        color_sample = texture(TransferFunc, intensity)
        
        # c. Alpha Modulation
        if color_sample.a > 0.0:
            # Accommodate for variable sampling rates
            color_sample.a = 1.0 - pow(1.0 - color_sample.a, StepSize * 200.0)
            
            # d. Front-to-Back Compositing
            color_acum.rgb += (1.0 - color_acum.a) * color_sample.rgb * color_sample.a
            color_acum.a += (1.0 - color_acum.a) * color_sample.a
            
        # e. Advance Ray
        voxel_coord += delta_dir
        length_acum += delta_dir_len
        
        # f. Termination Conditions
        if length_acum >= len:
            # Apply background blending
            color_acum.rgb = color_acum.rgb * color_acum.a + (1.0 - color_acum.a) * bg_color.rgb
            break
        elif color_acum.a > 1.0:
            color_acum.a = 1.0
            break
            
    FragColor = color_acum
```

**Parameters:**
- `StepSize`: Controls the distance between samples. Typical usage scales the transfer function alpha by `StepSize * 200.0`. [S1, unofficial]
- `ScreenSize`: Window width and height. Used to normalize fragment coordinates for exit point lookup. [S1, unofficial]

**Edge Cases and Pitfalls:**
- **Coordinate Space Mismatch:** `gl_FragCoord` provides clip-space coordinates, not normalized device coordinates (NDC). The implementation divides by `ScreenSize` directly. If `ScreenSize` is in pixels, this assumes the `ExitPoints` texture was generated using the same coordinate system. If perspective division is not handled elsewhere, this may lead to incorrect exit point sampling. [S1, unofficial]
- **Single Point Intersection:** If `EntryPoint` equals `exitPoint`, the fragment is discarded. This handles cases where the ray grazes the volume or the pixel is outside the volume's projection. [S1, unofficial]
- **Alpha Clamping:** Alpha is clamped to 1.0 if it exceeds 1.0 to prevent over-saturation and terminate early. [S1, unofficial]

## Operating characteristics
- **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray (max 1600). The number of samples is determined by the ray length and `StepSize`.
- **Memory Complexity:** $O(W \times H)$ for the `ExitPoints` texture, where $W$ and $H$ are screen dimensions. $O(V_x \times V_y \times V_z)$ for `VolumeTex`.
- **Performance:** Accelerates rendering by avoiding empty space traversal and backface rasterization. Performance depends on `StepSize` and volume density. [S1, unofficial]
- **Strengths:** Simple implementation, efficient for dense volumes, avoids complex empty space skipping algorithms. [S1, unofficial]
- **Limitations:** Fixed step size may lead to aliasing or slow convergence in sparse volumes. Pre-computation of exit points requires an additional pass. [S1, unofficial]
- **When to Use:** Real-time volume rendering where the volume is dense and the bounding box is well-defined. [S1, unofficial]
- **When Not to Use:** Sparse volumes with large empty regions, or when high-quality adaptive step sizes are required. [S1, unofficial]

## Background
This technique is presented in the GitHub repository "Accelerated-Volume-Randering" by La-Luna. It is an unofficial implementation demonstrating hardware-accelerated volume rendering using OpenGL shaders. The method leverages pre-computed exit points to optimize the ray marching process. [S1, unofficial]

## Sources
[S1] La-Luna/Accelerated-Volume-Randering, https://github.com/La-Luna/Accelerated-Volume-Randering, fetched 2026-11-02 (unofficial)
