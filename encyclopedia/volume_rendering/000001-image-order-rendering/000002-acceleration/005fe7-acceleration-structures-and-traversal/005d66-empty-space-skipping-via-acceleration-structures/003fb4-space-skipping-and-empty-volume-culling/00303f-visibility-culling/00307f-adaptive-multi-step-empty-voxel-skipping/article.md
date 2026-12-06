# Adaptive Multi-Step Empty Voxel Skipping

Also called: SL3, Space-Leaping 3, Three-step jump algorithm

## Overview
Adaptive Multi-Step Empty Voxel Skipping (SL3) is an acceleration technique for volume rendering that combines empty voxel skipping (space leaping) with adaptive multi-step length sampling to reduce redundant computation on empty regions while maintaining image quality [S3]. It solves the problem of high computational overhead caused by traversing large volumes of empty space and performing expensive interpolation on every sample point [S1]. Unlike its sibling [SL2](6225-sl2.md), which requires a costly per-ray pre-processing step to determine sampling intervals, SL3 computes these intervals dynamically during the rendering traversal, refining them frame-by-frame based on previous ray casts [S2]. This makes it particularly suitable for interactive or time-varying datasets where pre-computation is prohibitive [S2].

## How it works
### Inputs and Outputs
*   **Input:** A 3D volume dataset (e.g., CT scan data), a camera position, and a view direction. For time-varying data, the state from the previous frame is retained [S2].
*   **Output:** A 2D rendered image with color and opacity values for each pixel [S1].

### Data Structures
The method relies on the standard ray-casting state but introduces specific tracking mechanisms:
1.  **Ray State:** Each ray maintains a state indicating whether it is currently "Searching for non-empty voxels" or "Accumulating color and transparency" [S3].
2.  **Voxel Relevance Code:** For time-varying data, each voxel (or ray segment) maintains a code indicating its relevance. If a voxel is never relevant during a sequence, its code is fixed to the last frame's value, allowing it to be skipped in subsequent frames [S2].
3.  **Integration Interval:** Defined by the position of the first and last non-relevant (non-empty) voxels encountered along the ray in the previous casting [S2].

### Numbered Steps
1.  **Pre-check Validity:** Detect if there are any non-empty voxels along the ray direction. If no non-empty voxels exist, mark the ray as invalid and skip all operations, proceeding to the next ray [S3].
2.  **Initialize Ray State:** Set the ray state to "Search for non-empty voxels through empty voxels" [S3].
3.  **Determine Sampling Interval:**
    *   For the first frame, use a default or estimated interval.
    *   For subsequent frames, define the ray integration interval by the position of the first and last non-relevant voxels encountered along the ray in the previous casting [S2].
    *   Refine this interval at each frame [S2]. Note that at the first frames, the cost can be greater than in the SL2 strategy because the interval is initially larger ($SL3_1 > SL2$), but it becomes smaller than SL2 at the $n$-th instant ($SL3_n < SL2$) [S2].
4.  **Adaptive Step Selection:** Determine the sampling step length based on local voxel density [S3]:
    *   If the area contains many empty voxels, set a longer step value [S3].
    *   If voxel density is high, set a shorter step value to increase accuracy [S3].
    *   This replaces traditional equidistant sampling with a variable step size [S3].
5.  **Ray Traversal Loop:**
    *   While the ray is within the volume bounds:
        *   If the current state is "Search":
            *   Jump forward by the current step length.
            *   Sample the voxel at the new position.
            *   If the voxel is empty, repeat the jump.
            *   If the voxel is non-empty (relevant), switch state to "Accumulate" and record the start of the integration interval [S3].
        *   If the current state is "Accumulate":
            *   Sample the voxel using the adaptive step length.
            *   Accumulate color and transparency using front-to-back compositing [S3].
            *   If the end of the integration interval is reached or the ray exits the volume, terminate the ray [S2].
6.  **Update Relevance Codes (Time-Varying):** If a voxel is never relevant during the entire sequence, set its current code to the last frame value, regardless of temporal variation, and skip processing it in successive frames [S2].

### Formulas
**Resampling Cost Reduction:**
Traditional tri-linear interpolation for resampling requires 19 additions and 24 multiplications per sample. For $m$ voxels and $n$ resamplings, the time $T$ is:
$$ T = (19T_1 + 24T_2) \cdot m \cdot n $$
where $T_1$ is the time for addition and $T_2$ is the time for multiplication [S1].

The accelerated approach (SL3) reduces this by performing linear interpolation twice for a ray intersecting a voxel at points $M$ and $N$. The calculation time for resampling with $m$ voxels and $n$ resamplings is:
$$ T = [(19+n) T_1 + (24+2n) T_2] \cdot m $$
This represents a reduction in computational complexity [S1].

**Linear Interpolation for Sample Value:**
For a ray intersecting a voxel at points $M$ and $N$, the value $V_i$ of sample $i$ (where $i=1 \dots k$) is calculated as:
$$ V_i = V_m - \frac{V_n - V_m}{k + 1} \cdot i $$
where $V_m$ and $V_n$ are the values at the intersection points, and $k$ is related to the number of sampling points [S1].

### Parameters
*   **Step Length:** A variable step size used for sampling along the ray. It is not fixed but set adaptively: longer for empty areas, shorter for dense voxel areas [S3]. Typical values are not given in the sources, but the step is determined by the local density of empty vs. non-empty voxels [S3].

### Edge Cases and Pitfalls
*   **Initial Frame Cost:** At the first frames, the cost can be greater than in the SL2 strategy because the interval is initially larger [S2].
*   **Visual Artifacts:** The combination of empty voxel jumping and uneven (adaptive) sampling can cause 'porphyritic' (patchy/mottled) appearance in the rendered image, particularly noticeable during rotation interactions [S3]. However, visual quality is observed to be almost the same as the original despite these artifacts [S3].
*   **Invalid Rays:** Rays with no non-empty voxels must be detected and skipped to avoid unnecessary processing [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_multi_step_empty_voxel_skipping(volume, camera, previous_frame_state=None):
    """
    Implements Adaptive Multi-Step Empty Voxel Skipping (SL3).
    
    Args:
        volume: 3D array of voxel values.
        camera: Object containing ray origin and direction for each pixel.
        previous_frame_state: Dictionary storing last non-empty voxel positions 
                              and relevance codes from the previous frame.
    
    Returns:
        image: 2D array of rendered pixel values.
    """
    image = zeros_like(camera.screen_coordinates)
    
    for pixel in camera.screen_coordinates:
        ray = cast_ray_from_pixel(pixel, camera)
        
        # Pre-check validity: Detect if there are any non-empty voxels along the ray
        if not has_non_empty_voxels(ray, volume):
            continue # Skip invalid rays
            
        # Initialize ray states
        state = "SEARCH" # SEARCH or ACCUMULATE
        step_length = get_initial_step_length() # Default or from previous frame
        
        # Determine integration interval
        if previous_frame_state is not None and pixel in previous_frame_state:
            interval_start, interval_end = previous_frame_state[pixel].interval
        else:
            interval_start = ray.origin
            interval_end = ray.origin + ray.direction * volume_depth
            
        current_pos = ray.origin
        accumulated_color = 0.0
        accumulated_alpha = 0.0
        
        while current_pos is within volume_bounds:
            voxel_value = sample_voxel(volume, current_pos)
            
            if state == "SEARCH":
                if voxel_value is non_empty:
                    state = "ACCUMULATE"
                    # Start accumulation from this point
                    accumulated_color = 0.0
                    accumulated_alpha = 0.0
                else:
                    # Jump over empty voxel
                    current_pos += ray.direction * step_length
                    # Adaptive step selection: if still empty, maybe increase step?
                    # The sources imply step length is determined by local density,
                    # which is approximated by the jump process.
                    continue
            elif state == "ACCUMULATE":
                # Resample and Synthesize
                # Use adaptive step length based on local density
                # If density is high, step_length is shorter
                color_sample, alpha_sample = compute_sample_properties(voxel_value, current_pos)
                
                # Front-to-back compositing
                accumulated_color += color_sample * alpha_sample * (1.0 - accumulated_alpha)
                accumulated_alpha += alpha_sample * (1.0 - accumulated_alpha)
                
                # Check for termination (e.g., accumulated_alpha > threshold)
                if accumulated_alpha > 0.99:
                    break
                    
                # Move to next sample
                current_pos += ray.direction * step_length
                
                # Check if we have passed the last non-relevant voxel from previous frame
                if distance(current_pos, interval_end) > 0:
                    break
        
        # Update previous frame state for this pixel
        if previous_frame_state is not None:
            previous_frame_state[pixel].interval = (interval_start, current_pos)
            # Update relevance codes if time-varying
            update_relevance_codes(volume, ray, previous_frame_state)
            
        image[pixel] = accumulated_color

    return image

def has_non_empty_voxels(ray, volume):
    """
    Detects if there are any non-empty voxels along the ray direction.
    This is a pre-check to skip invalid rays.
    """
    # Implementation detail: This could use a bounding volume hierarchy or 
    # a simple check if the ray intersects the volume bounds and if the 
    # volume contains any non-zero values in that path.
    # For simplicity, we assume a coarse check or that the ray traversal 
    # will handle it, but the source emphasizes this pre-check.
    # [G] In practice, this might involve checking a sparse representation 
    # or a bounding box of non-empty voxels.
    return True # Placeholder for actual implementation

def get_initial_step_length():
    """
    Returns an initial step length. 
    Sources do not specify a default value, but it is adaptive.
    """
    return 1.0 # Placeholder

def compute_sample_properties(voxel_value, pos):
    """
    Computes color and alpha for a sample.
    Uses linear interpolation as described in S1.
    """
    # [G] Standard transfer function mapping
    color = transfer_function(voxel_value)
    alpha = transfer_function_alpha(voxel_value)
    return color, alpha

def update_relevance_codes(volume, ray, previous_frame_state):
    """
    Updates relevance codes for time-varying data.
    If a voxel is never relevant, its code is set to the last frame value.
    """
    # [G] Implementation depends on the specific time-varying dataset structure.
    pass
```

## Subtopics

### SL2 (Space-Leaping 2)
A strategy that computes ray sampling intervals during rendering sample traversal, refining the interval at each frame based on the first and last non-relevant voxels encountered in the previous casting. It does not require a costly per-ray pre-process like SL2's predecessor, but SL3 is an evolution that further adapts step length. [Link](6225-sl2.md)

### Early Termination and Probabilistic Path Control
Halts the integration loop when accumulated contribution becomes negligible. SL3 complements this by skipping empty space before accumulation begins. [Link](1791-early-termination-and-probabilistic-path-control.md)

## Operating characteristics
*   **Time Complexity:** The method reduces computational overhead by skipping empty voxels entirely and varying step size. The cost per frame tends to diminish over time as intervals refine [S2]. However, at the first frames, the cost can be greater than in the SL2 strategy because the interval is initially larger [S2].
*   **Memory Complexity:** Requires storing the volume data and, for time-varying data, the relevance codes and interval states from the previous frame [S2].
*   **Measured Performance:** Tested on Windows 7, Visual Studio 2010, VTK 5.10.1, using virtual human head CT scan data. Rendering speed was measured by rotation time. Visual quality was observed to be almost the same as the original, despite porphyritic artifacts [S3].
*   **Strengths:** Does not require a costly per-ray pre-process like SL2; cost per frame tends to diminish over time as intervals refine [S2]. Reduces redundant sampling and speeds up volume rendering [S3].
*   **Limitations:** Visual artifacts ('porphyritic' appearance) can occur due to uneven sampling, particularly during rotation [S3]. Initial frame cost can be higher than SL2 [S2].
*   **When to use:** Suitable for interactive rendering and time-varying datasets where pre-computation is prohibitive and some visual artifacts are acceptable for speed [S3].
*   **When not to use:** When high visual fidelity without artifacts is required, or when the dataset has very few empty voxels (making skipping less effective) [S3].

## Background
*   **Origin:** The method is described in the context of improving ray-casting volume rendering speed, particularly for medical imaging and large datasets [S1, S3].
*   **History:** It builds on earlier space-leaping techniques (SL1, SL2) [S2]. The specific "SL3" terminology and adaptive multi-step approach are detailed in research focusing on run-time adjustment of ray sampling intervals [S2].
*   **Usage:** Implemented in the Visualization Toolkit (VTK) by inheriting the `vtkVolumeRayCastingFunction` base class to create a custom `vtkMyVolumeRayCastFunction` [S3]. Used in medical image visualization, such as virtual human head CT scans [S3].

## Sources
[S1] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
[S2] Ray-casting time-varying volume data sets with frame-to-frame coherence, https://doi.org/10.1117/12.649814, fetched 2026-10-26
[S3] The research of improved ray casting algorithm on VTK, https://doi.org/10.2991/iccsae-15.2016.172, fetched 2026-10-26
