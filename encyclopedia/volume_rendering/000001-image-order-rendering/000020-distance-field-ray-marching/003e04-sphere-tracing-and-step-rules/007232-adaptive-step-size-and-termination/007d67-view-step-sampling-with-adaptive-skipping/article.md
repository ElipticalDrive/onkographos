# View Step Sampling with Adaptive Skipping

Also called: Adaptive Step Sampling with Adaptive Skipping, Ray Marching with Adaptive Step Sizing and Backstep Correction

## Overview
View Step Sampling with Adaptive Skipping is a ray marching technique for volume rendering that samples density, calculates light energy, and updates transmittance along the view direction [S1, unofficial]. It distinguishes itself from standard adaptive methods by employing a specific "backstep" mechanism to correct the ray position after skipping empty space, ensuring that subsequent lighting calculations occur at valid density boundaries rather than in voids [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, normalized ray direction $\mathbf{d}$, maximum ray length $t_{max}$, initial step size $s_{init}$, step increment $s_{inc}$, transmittance threshold $0.005$, and a density sampling function $D(\mathbf{p})$ [S1, unofficial].
*   **Outputs:** Accumulated light energy $L$ and final transmittance $T$ [S1, unofficial].

**Data Structures:**
The method maintains the following state variables during the march [S1, unofficial]:
*   `currentStepDst` ($t$): Accumulated distance along the ray, initialized to $0$ [S1, unofficial].
*   `currentStepSize` ($s$): Current step size, initialized to $s_{init}$ [S1, unofficial].
*   `backStep` ($b$): Boolean flag indicating if a backstep correction is pending, initialized to $0$ [S1, unofficial].
*   `transmittance` ($T$): Current ray transmittance, initialized to $1.0$ [S1, unofficial].
*   `lightEnergy` ($L$): Accumulated light contribution, initialized to $0$ [S1, unofficial].

**Numbered Steps:**
1.  Initialize $t = 0$, $s = s_{init}$, $b = 0$, $T = 1$, $L = 0$ [S1, unofficial].
2.  While $t < t_{max}$:
    a.  If $T \le 0.005$, break loop [S1, unofficial].
    b.  Calculate sample position $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t$ [S1, unofficial].
    c.  Check if $\mathbf{p}$ is occluded by a depth texture (e.g., scene geometry). If occluded, break loop [S1, unofficial].
    d.  Sample density $d = D(\mathbf{p})$ [S1, unofficial].
    e.  If $d == 0$: Increase step size $s \leftarrow s + s_{inc}$, advance distance $t \leftarrow t + s$, set $b = 1$, and continue to the next iteration [S1, unofficial].
    f.  If $b == 1$: Correct position $t \leftarrow t - (s - s_{init})$, re-sample density at corrected position $d = D(\mathbf{o} + \mathbf{d} \cdot t)$, and reset $b = 0$ [S1, unofficial].
    g.  Calculate light transmittance $T_{light}$ using a source-specific helper `TakeLightSteps` from $\mathbf{p}$ towards the light source [S1, unofficial].
    h.  Accumulate light energy: $L \leftarrow L + d \cdot s \cdot T \cdot T_{light}$ [S1, unofficial].
    i.  Update transmittance: $T \leftarrow T \cdot \exp(-d \cdot s)$ [S1, unofficial].
    j.  Reset step size: $s \leftarrow s_{init}$ [S1, unofficial].
    k.  Advance distance: $t \leftarrow t + s$ [S1, unofficial].
3.  Apply banding: If $light\_banding > 0$, $L \leftarrow L - (L \pmod{light\_banding})$; otherwise, keep $L$ unchanged [S1, unofficial].

**Formulas:**
*   Sample position: $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t$ [S1, unofficial].
*   Transmittance update: $T_{new} = T_{old} \cdot e^{-d \cdot s}$ [S1, unofficial].
*   Light energy accumulation: $L_{new} = L_{old} + d \cdot s \cdot T \cdot T_{light}$ [S1, unofficial].
*   Backstep correction: $t_{corrected} = t_{advanced} - (s_{new} - s_{init})$ [S1, unofficial].

**Parameters:**
*   $s_{init}$: Initial step size. Not given in the sources.
*   $s_{inc}$: Increment added to step size when skipping empty space. Not given in the sources.
*   $light\_banding$: Quantization step for light energy to reduce banding artifacts. If $light\_banding == 0$, no quantization is applied [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Infinite Loop:** Using `<=` in the while condition (`currentStepDst <= maxRayLength`) can cause an infinite loop if the step size does not advance the ray beyond the limit exactly. The implementation must use `<` [S1, unofficial].
*   **Backstep Logic:** The backstep correction assumes that the skipped segment was entirely empty [G].
*   **Precision:** Floating-point precision issues may arise when subtracting large distances in the backstep correction [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def view_step_sampling_adaptive_skipping(
    origin, direction, max_ray_length, initial_step_size, step_inc,
    sample_density, is_occluded_by_depth, light_banding=0
):
    """
    View Step Sampling with Adaptive Skipping.
    
    Args:
        origin (vec3): Ray origin.
        direction (vec3): Normalized ray direction.
        max_ray_length (float): Maximum distance to march.
        initial_step_size (float): Base step size s_init.
        step_inc (float): Increment s_inc for empty space skipping.
        sample_density (function): Returns density at position p.
        is_occluded_by_depth (function): Returns True if p is behind geometry.
        light_banding (float): Quantization step for banding reduction.
        
    Returns:
        tuple: (accumulated_light_energy, final_transmittance)
    """
    current_step_dst = 0.0
    current_step_size = initial_step_size
    back_step = 0
    transmittance = 1.0
    light_energy = 0.0
    
    while current_step_dst < max_ray_length:
        if transmittance <= 0.005:
            break
            
        sample_pos = origin + direction * current_step_dst
        
        if is_occluded_by_depth(sample_pos):
            break
            
        density = sample_density(sample_pos)
        
        if density == 0:
            current_step_size += step_inc
            current_step_dst += current_step_size
            back_step = 1
            continue
            
        if back_step == 1:
            current_step_dst -= (current_step_size - initial_step_size)
            sample_pos = origin + direction * current_step_dst
            density = sample_density(sample_pos)
            back_step = 0
            
        # Source helper: TakeLightSteps(sample_pos, light_dir, light_box_info.y, light_steps)
        light_transmittance = 1.0
        
        light_energy += density * current_step_size * transmittance * light_transmittance
        transmittance *= math.exp(-density * current_step_size)
        current_step_size = initial_step_size
        current_step_dst += current_step_size
        
    if light_banding > 0:
        light_energy = light_energy - (light_energy % light_banding)
        
    return light_energy, transmittance
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of steps taken. Adaptive skipping reduces $N$ in empty regions but adds overhead for backstep checks and re-sampling [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Efficiently skips large empty volumes, reducing the number of density samples and lighting calculations. The backstep mechanism ensures lighting is calculated at valid density locations [S1, unofficial].
*   **Limitations:** The backstep mechanism adds complexity and potential for artifacts if the density field is not strictly zero in skipped regions [G].
*   **When to use:** Suitable for volumetric rendering with large empty regions (e.g., clouds, fog) where lighting calculations are expensive [G].
*   **When not to use:** Not suitable for dense volumes with no empty space, as the overhead of adaptive logic may outweigh benefits [G].

## Background
This method is described in the context of volumetric cloud rendering, specifically in the "Volumetric-Clouds" repository by whoJake [S1, unofficial]. It is an adaptation of ray marching techniques to handle view-direction sampling with adaptive step sizing and backstep correction [S1, unofficial].

## Sources
[S1] whoJake/Volumetric-Clouds, https://github.com/whoJake/Volumetric-Clouds, fetched 2026-11-05 (unofficial)
