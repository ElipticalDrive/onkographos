# Accumulation Integration

Also called: EAM (Estimated Accumulation Method?) Integration, Frame Blending, ISO Integrate Pass, Temporal Integration

## Overview
Accumulation Integration is a rendering pass that blends a newly rendered frame with a historical accumulator buffer to reduce temporal noise and stabilize the visual output in volume rendering [S1, unofficial][S2, unofficial]. It operates by mixing the current frame's color and depth with the accumulated history using a specific blending factor, which may be a constant mix value or the inverse of the frame number [S1, unofficial][S2, unofficial]. It builds on [Temporal Accumulation (Closest Hit)](2080-temporal-accumulation-closest-hit.md) by explicitly performing a weighted blend to smooth out flickering artifacts over time [S1, unofficial][S2, unofficial].

## How it works
The method takes the current frame's color and depth buffer and a previous frame's accumulator buffer as inputs, and outputs a blended color and depth buffer [S1, unofficial][S2, unofficial].

### Data Structures
Two textures are bound to the fragment shader:
1. `uFrame`: A texture containing the current frame's color (RGB) and depth (W) [S1, unofficial].
2. `uAccumulator`: A texture containing the accumulated history from previous frames [S1, unofficial].
Layout is typically `RGBA32F` or similar floating-point format to preserve precision during blending [S1, unofficial].

### Steps
1. Sample `uFrame` and `uAccumulator` at `vPosition` [S1, unofficial][S2, unofficial].
2. Determine validity of depth components by checking if $w > 0$ for both samples [S1, unofficial].
3. Select the closest depth if both are valid, otherwise use the valid one, or zero if neither is valid [S1, unofficial].
4. Blend the color components using either a constant mix factor or a running average based on the frame count [S1, unofficial][S2, unofficial].
5. Output the blended color and selected depth [S1, unofficial][S2, unofficial].

### Formulas
There are two primary blending strategies described in the sources:

**Constant Mix (Frame Blending / ISO Integrate)**
$$
C_{out} = C_{acc} + (C_{frame} - C_{acc}) \times uMix
$$
Where $C_{out}$ is the output color, $C_{acc}$ is the accumulator color, $C_{frame}$ is the current frame color, and $uMix$ is the blending factor [S1, unofficial].

**Running Average (EAM Integration)**
$$
C_{out} = C_{acc} + (C_{frame} - C_{acc}) \times uInvFrameNumber
$$
Where $uInvFrameNumber = 1.0 / \text{frame\_count}$ [S2, unofficial].

**Depth Selection (ISO Variant)**
If the goal is to maintain a stable isosurface view, the depth component is selected by choosing the closer value:
$$
D_{out} = \begin{cases} 
D_{frame} & \text{if } D_{frame} > 0 \land D_{acc} > 0 \land D_{frame} < D_{acc} \\
D_{acc} & \text{if } D_{frame} > 0 \land D_{acc} > 0 \land D_{acc} \le D_{frame} \\
D_{frame} & \text{if } D_{frame} > 0 \land D_{acc} \le 0 \\
D_{acc} & \text{if } D_{frame} \le 0 \land D_{acc} > 0 \\
0 & \text{if } D_{frame} \le 0 \land D_{acc} \le 0
\end{cases}
$$
Where $D_{frame}$ and $D_{acc}$ are the depth (W) components of the current frame and accumulator respectively [S1, unofficial].

### Parameters
* `uMix`: The blending factor between accumulator and current frame [S1, unofficial][S2, unofficial]. Typical values for `uMix` are not given in the sources [S1, unofficial][S2, unofficial].
* `uInvFrameNumber`: The inverse of the current frame number ($1.0 / \text{frame\_count}$) [S2, unofficial].
* `vPosition`: The interpolated texture coordinates (UV) passed from the vertex shader, used to sample both textures at the same screen location [S1, unofficial][S2, unofficial].

### Edge Cases and Pitfalls
* Invalid Depth: If neither the current frame nor the accumulator has a valid depth ($w \le 0$), the output depth is 0 [S1, unofficial].
* Initialization: On the first frame, the accumulator may be empty or zero. The logic must handle the case where only the current frame is valid [S1, unofficial].
* Ghosting artifacts and convergence speed are not given in the sources [S1, unofficial][S2, unofficial].

### Pseudocode
The following Python-like pseudocode implements the combined logic, supporting both mixing strategies and depth selection as described in the sources [S1, unofficial][S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accumulation_integration_pass(uFrame, uAccumulator, vPosition, uMix, uInvFrameNumber, use_running_average=False):
    """
    Blends current frame with accumulator.
    
    Args:
        uFrame: Texture object for current frame.
        uAccumulator: Texture object for history.
        vPosition: vec2 texture coordinates.
        uMix: Blending factor for linear mix (0.0 to 1.0).
        uInvFrameNumber: Inverse frame number for running average.
        use_running_average: Boolean flag to switch blending strategy.
        
    Returns:
        vec4: Blended color and depth.
    """
    frame = uFrame.sample(vPosition)
    acc = uAccumulator.sample(vPosition)
    
    frame_valid = frame.w > 0.0
    acc_valid = acc.w > 0.0
    
    if frame_valid and acc_valid:
        depth_out = frame.w if frame.w < acc.w else acc.w
    elif frame_valid:
        depth_out = frame.w
    elif acc_valid:
        depth_out = acc.w
    else:
        depth_out = 0.0
        
    if use_running_average:
        color_out = acc.rgb + (frame.rgb - acc.rgb) * uInvFrameNumber
    else:
        color_out = acc.rgb + (frame.rgb - acc.rgb) * uMix
        
    return vec4(color_out, depth_out)
```

## Operating characteristics
Time and memory complexity are not given in the sources. Measured performance, scaling, strengths, limitations, and usage conditions are not given in the sources.

## Background
Accumulation Integration is a technique used in temporal anti-aliasing and noise reduction for ray-traced and volume-rendered images [G]. The "ISO Integrate Pass" specifically refers to its use in maintaining stable isosurface views by combining temporal blending with depth-based closest-hit selection [S1, unofficial]. Origin, history, and broader usage context are not given in the sources.

## Sources
[S1] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S2] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
