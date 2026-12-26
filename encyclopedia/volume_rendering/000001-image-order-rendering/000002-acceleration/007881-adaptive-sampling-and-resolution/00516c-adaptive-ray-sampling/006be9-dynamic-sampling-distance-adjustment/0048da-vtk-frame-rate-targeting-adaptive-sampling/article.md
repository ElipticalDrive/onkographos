# VTK Frame Rate Targeting & Adaptive Sampling

Also called: AutoAdjustSampleDistances, SetDesiredUpdateRate

## Overview
This method maintains a target frame rate in VTK volume rendering by dynamically adjusting the sampling distance per frame based on the allocated render time budget [S1]. It solves the performance bottleneck where frame rates drop significantly as the volume moves closer to the viewer and fills more pixels [S1]. Unlike static sampling or heuristic-based stepping, this approach uses a global frame-time budget shared among scene props to enforce a hard performance constraint, building on [Dynamic Sampling Distance Adjustment](20978-dynamic-sampling-distance-adjustment.md) [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Desired frame rate ($F_{target}$), number of rendered views ($N_{views}$), current frame time, scene props.
- **Outputs:** Adjusted sampling distance ($\Delta t$) for each volume mapper.

**Data Structures:**
- `vtkExternalOpenGLRenderWindow`: Manages the render loop and time budgeting.
- `vtkOpenGLGPUVolumeRayCastMapper`: Contains the `AutoAdjustSampleDistances` flag and the current sampling distance.

**Steps:**
1. **Set Target:** Call `SetDesiredUpdateRate(F_{target})` on the `vtkExternalOpenGLRenderWindow` [S1].
2. **Calculate Budget:** VTK calculates the per-frame time budget $T_{frame} = 1000 / F_{target}$ milliseconds [S1].
3. **Allocate Time:** The total $T_{frame}$ is divided among all props in the scene. As more props are added, the time allocated to each prop decreases [S1].
4. **Adjust Sampling:** If `AutoAdjustSampleDistances` is enabled on a `vtkOpenGLGPUVolumeRayCastMapper`, the mapper adjusts its sampling distance to ensure rendering completes within its allocated time [S1].
   - The mapper increases sampling distance (coarser sampling) if the previous frame took too long.
   - The mapper decreases sampling distance (finer sampling) if the previous frame was faster than the budget.

**Parameters:**
- **VR Performance Target:** 90 fps [S1].
- **VTK Frame Rate Target:** 300 fps. This is calculated from the VR target (90 fps) $\times$ 3 rendered views (headset left, right, and screen preview) plus overhead [S1].
- **AutoAdjustSampleDistances:** Boolean flag, must be enabled for the method to function [S1].

**Pitfalls:**
- Enforcing a frame rate target causes visible banding artifacts due to reduced sampling quality [S1].
- Without a target, frame rate drops to ~40 fps when the volume is very close to the viewer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Configuration
F_target = 300  # VTK frame rate target in fps
N_views = 3     # Left eye, right eye, screen preview
T_frame_ms = 1000.0 / F_target

# Initialization
window.SetDesiredUpdateRate(F_target)
mapper.AutoAdjustSampleDistances = True

# Render Loop
while rendering:
    start_time = get_current_time_ms()
    
    # VTK internal logic:
    # 1. Calculate time budget per prop based on scene complexity
    # 2. Pass budget to mappers
    
    # Mapper internal logic (simplified):
    # If previous_frame_time > allocated_budget:
    #     sampling_distance *= 1.1  # Coarsen
    # Else:
    #     sampling_distance *= 0.9  # Refine
    
    render_scene()
    
    end_time = get_current_time_ms()
    current_frame_time = end_time - start_time
    
    # Note: VTK handles the feedback loop internally via SetDesiredUpdateRate
    # The user does not manually adjust sampling distance in this API
```

## Subtopics

### [VTK Smart Volume Mapper Composite Rendering](20399-vtk-smart-volume-mapper-composite-rendering.md)
The VTK Smart Volume Mapper configures a volume rendering pipeline using a smart mapper with composite blending and interactive sample distance adjustment for real-time MRI visualization. It solves the performance bottleneck of high-resolution volume rendering by dynamically adjusting the sampling density per ray based on the allocated render time budget, building on [VTK Frame Rate Targeting & Adaptive Sampling](12375-vtk-frame-rate-targeting-adaptive-sampling.md).

### PI Controller for Frame Rate Regulation
A Proportional-Integral controller that dynamically adjusts the image-space sub-sampling distance $D_I$ to maintain a target frame rate during interactive sessions [S2]. It successfully maintains a steady 25 fps target during interactive remote visualization sessions, despite navigation-induced workload spikes [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per frame for the budgeting logic, but the rendering cost is variable based on the adjusted sampling distance [S1].
- **Memory Complexity:** No additional memory overhead beyond standard volume rendering buffers [S1].
- **Measured Performance:**
  - Without a VTK fps target, frame rate drops to 40–50 fps (CT) and 55–60 fps (MR) when the volume is very close (0.5 m) [S1].
  - With a 300 fps target, frame rate often exceeds 100 fps, reaching 85–90 fps in VR scenarios [S1].
- **Strengths:** Maintains interactive frame rates during close-up inspection, which is critical for VR comfort [S1].
- **Limitations:** Visible banding artifacts appear due to reduced sampling quality [S1]. Frame rate may exceed the target significantly (e.g., >100 fps) if the scene is simple, but quality remains low [S1].
- **When to use:** When viewer comfort and consistent frame rates are prioritized over maximum image quality, especially in VR or interactive medical visualization [S1].
- **When not to use:** When high-fidelity static images or minimal artifact tolerance is required [S1].

## Background
This method originates from the Visualization Toolkit (VTK) library, specifically the `vtkExternalOpenGLRenderWindow` and `vtkOpenGLGPUVolumeRayCastMapper` classes [S1]. It was developed to address the challenges of real-time volume rendering in Virtual Reality (VR) applications, where maintaining high frame rates is essential to prevent motion sickness [S1]. The technique was demonstrated in the context of 3D medical imaging data visualization using VTK and Unity [S1].

## Sources
[S1] Virtual interaction and visualisation of 3D medical imaging data with VTK and Unity, https://doi.org/10.1049/htl.2018.5064, fetched 2026-10-28
[S2] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
