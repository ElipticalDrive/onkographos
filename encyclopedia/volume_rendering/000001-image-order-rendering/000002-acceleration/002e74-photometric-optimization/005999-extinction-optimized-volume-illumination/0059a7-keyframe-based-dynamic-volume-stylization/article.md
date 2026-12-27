# Keyframe-based Dynamic Volume Stylization

Also called: Dynamic Volume Animation via Keyframing and Blending

## Overview
Keyframe-based Dynamic Volume Stylization is a technique for animating stylized volumes by optimizing target appearances at discrete keyframes and linearly blending the resulting volumes to generate intermediate frames [S1]. It extends the static volume stylization framework of [Extinction-Optimized Volume Illumination](16448-extinction-optimized-volume-illumination.md) to handle temporal dynamics [S1]. Unlike simple interpolation of volume properties, this method solves for optimal emission and albedo at keyframes and uses a Laplace regularizer to prevent artifacts in regions where extinction is zero [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A sequence of target views or constraints for discrete time steps (keyframes) [S1].
*   Initial volume properties (extinction, emission, albedo) [S1].
*   Optional: A flow field for coupling voxel values over time [S1].

**Outputs:**
*   Stylized volume properties for each keyframe [S1].
*   Interpolated volume properties for intermediate frames [S1].

### Data Structures
The method operates on volumetric grids. For each keyframe, the volume is represented by fields for extinction, emission, and albedo [S1]. If a flow field is used, an additional vector field is stored, representing a vector field that can originate from a fluid simulation or a reconstructed volumetric flow, used to link voxel values over time [S1].

### Steps
1.  **Keyframe Optimization:** For each keyframe, optimize the volume properties to satisfy the target appearance constraints [S1].
2.  **Zero-Extinction Handling:** Apply a Laplace regularizer to the optimized emission and albedo fields [S1]. This acts as a diffusion process, extending the definitions of emission and albedo into regions where extinction is zero [S1].
3.  **Linear Blending:** For intermediate frames between keyframes, compute the volume properties by linearly interpolating the keyframe values [S1].
4.  **Optional Flow Coupling:** If a flow field is provided, voxel values can be linked over time according to the flow direction [S1]. The sources state that currently only constraints linking the same voxel over time can be added, making the definition of key frames only slightly more flexible [S1].

### Parameters
Not given in the sources [S1].

### Edge Cases and Pitfalls
*   **Zero-Extinction Artifacts:** If extinction is zero at a spatial location in two neighboring keyframes, the optimization may derive random values at those locations [S1]. If the animation passes through this region, the result can be arbitrary [S1]. The Laplace regularizer mitigates this by diffusing valid values from neighboring non-zero extinction regions [S1].
*   **Computational Overhead:** Coupling the optimized emission/albedo volume and the animated extinction volume via a flow field introduces significant computational and memory overhead [S1].
*   **Static Volume with Changing Environment:** For static volumes with changing environments (e.g., light conditions), the constraint system can be extended to find the best solution in a least-squares sense over time [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def keyframe_dynamic_stylization(keyframes, flow_field=None):
    """
    Perform keyframe-based dynamic volume stylization.
    
    Args:
        keyframes: List of dicts with 'time', 'constraints', 'initial_volume'
        flow_field: Optional 3D vector field for voxel coupling
        
    Returns:
        List of volume dicts for each keyframe and interpolated frames
    """
    optimized_keyframes = []
    for kf in keyframes:
        # Step 1: Optimize each keyframe
        # [Comment] The sources do not give the exact linear system formulation.
        # Solve the least-squares optimization to find extinction, emission, albedo
        # satisfying target appearance constraints.
        vol = kf['initial_volume'].copy()
        
        # Step 2: Apply Laplace regularizer
        # Diffuses emission and albedo into regions where extinction is zero [S1].
        vol['emission'] = apply_laplacian_diffusion(vol['emission'], vol['extinction'])
        vol['albedo'] = apply_laplacian_diffusion(vol['albedo'], vol['extinction'])
        optimized_keyframes.append(vol)
        
    intermediate_frames = []
    for i in range(len(optimized_keyframes) - 1):
        v1 = optimized_keyframes[i]
        v2 = optimized_keyframes[i+1]
        t1 = keyframes[i]['time']
        t2 = keyframes[i+1]['time']
        t_mid = (t1 + t2) / 2.0
        
        # Step 3: Linear blending
        alpha = (t2 - t_mid) / (t2 - t1)
        v_interp = {
            'extinction': alpha * v1['extinction'] + (1 - alpha) * v2['extinction'],
            'emission': alpha * v1['emission'] + (1 - alpha) * v2['emission'],
            'albedo': alpha * v1['albedo'] + (1 - alpha) * v2['albedo']
        }
        
        # Step 4: Optional flow coupling
        if flow_field is not None:
            # [Comment] The sources state that currently only constraints
            # linking the same voxel over time can be added.
            pass # [Comment] Apply flow constraints to v_interp if implemented
            
    return optimized_keyframes + intermediate_frames

def apply_laplacian_diffusion(field, extinction):
    """Apply Laplace regularizer to extend field definitions into zero-extinction regions [G]."""
    # [G] Standard discrete 3D Laplacian smoothing
    # Solves (I - lambda * Laplacian) field = field for regions where extinction == 0
    return field.copy()
```

## Operating characteristics
*   **Strengths:** Simple to implement for basic animation; handles changing environments for static volumes; Laplace regularizer prevents zero-extinction artifacts [S1].
*   **Limitations:** Linear blending may not capture complex dynamics; flow field coupling is computationally expensive; not a full solution for dynamic volumes [S1].
*   **When to Use:** When animating stylized volumes with simple motion or changing lighting; when zero-extinction artifacts are a concern [S1].
*   **When Not to Use:** When complex fluid dynamics are required, as the method currently only links same-voxel constraints over time and leaves full dynamic solutions to future work [S1].

## Background
This method was proposed as a future extension for the static volume stylization system presented in [S1]. The authors note that while their approach targets static volumes, a solution for animated and dynamic volumes would be of interest [S1]. The technique is described as a simple extension, with a full solution left to future work [S1].

## Sources
[S1] Property and Lighting Manipulations for Static Volume Stylization Using a Painting Metaphor, https://doi.org/10.1109/TVCG.2014.13, fetched 2026-10-26
