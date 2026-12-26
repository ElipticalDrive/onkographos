# Foveated Spatially Varying Lens Approximation

Also called: Tracked Spatially Varying Lens Phase Function Method

## Overview
This method approximates spatially variant focus and aberration control by providing the correct lens function where the user is looking, rather than computing the full spatially variant solution [S1]. It builds on [Frequency Domain Convolution](6341-frequency-domain-convolution.md) by substituting a fixed lens phase function with a temporally varying one derived from eye tracking [S1]. Unlike piece-wise methods, it provides a smooth and continuous falloff of aberration correction outside the foveal region without sharp phase discontinuities [S1].

## How it works
**Inputs and Outputs:**
- **Input:** The complex object plane $O$, the tracked fovea position, and the base lens phase function parameters [S1].
- **Output:** The complex hologram plane $H$, ready for phase extraction [S1].

**Data Structures:**
- **Lens Phase Function ($f_z$):** The fixed phase shift array applied in the standard frequency domain convolution [S1].
- **Tracked Lens Phase Function ($f_{z_{ot}}$):** The temporally varying lens phase function corresponding to the closest object point to the tracked fovea position [S1].
- **Fovea Position ($o_{it}$):** The 2D coordinates of the closest object point to the tracked fovea [S1].

**Steps:**
1. **Track Fovea:** Determine the user's fovea position in object space and identify the closest object point $o_{it}$ to this tracked position [S1].
2. **Compute Temporally Varying Lens Function:** Calculate the lens phase function $f_{z_{ot}}$ corresponding to the object point $o_{it}$ [S1].
3. **Convolve:** Perform the spatial convolution defined in Equation 15 of [S1], substituting the fixed lens phase function $f_z$ with the temporally varying function $f_{z_{ot}}$ [S1].
4. **Repeat:** Recompute $f_{z_{ot}}$ each frame based on the new fovea position [S1].

**Formulas:**
The convolution is computed in the frequency domain as:
$$ H = \mathcal{F}^{-1} \{ \mathcal{F}\{O\} \cdot \mathcal{F}\{f_{z_{ot}}\} \} $$
where $\mathcal{F}$ is the Fourier transform and $\mathcal{F}^{-1}$ is the inverse Fourier transform [G].

**Parameters:**
- **Falloff Rate:** The resolution falloff from correcting aberrations only near the fovea must occur no more quickly than the falloff of the visual acuity of the eye [S1].

**Edge Cases and Pitfalls:**
- **Depth Ambiguity:** The method cannot present true depth of field if there are object points with varying depths closely surrounding the tracked fovea [S1].
- **Acuity Mismatch:** If the falloff in correction resolution is too rapid, it will exceed the eye's natural acuity falloff, causing visible artifacts [S1].
- **Performance:** While faster than full spatially variant computation, it may not run at high video rates on all current GPUs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def foveated_spatially_varying_lens_approximation(object_plane, fovea_position, scene_points, lens_params):
    # [G] Find closest object point o_it to fovea_position in scene_points
    o_it = min(scene_points, key=lambda p: distance(p.position, fovea_position))
    
    # The sources do not give the exact formula for computing the lens phase function from an object point.
    # [G] Standard paraxial lens phase function calculation based on object point depth and lens parameters
    f_z_ot = compute_lens_phase_function(o_it, lens_params)
    
    # Convolve per Equation 15 in [S1]: H = F^-1{F{O} * F{f_z_ot}}
    fft_object = _fft2(object_plane)
    fft_lens = _fft2(f_z_ot)
    product = fft_object * fft_lens
    hologram = _ifft2(product)
    
    return hologram

def compute_lens_phase_function(object_point, params):
    # [G] Standard paraxial lens phase function: phase(x,y) = -pi * (x^2 + y^2) / (lambda * focal_length)
    # Adjusted for object point depth and lens parameters
    pass

def _fft2(matrix):
    """Standard 2D discrete Fourier transform [G]."""
    pass

def _ifft2(matrix):
    """Standard 2D inverse discrete Fourier transform [G]."""
    pass
```

## Subtopics

### [Aberration and Vision Correction via Zernike Polynomials](14597-aberration-and-vision-correction-via-zernike-polynomials.md)
This method pre-compensates for optical aberrations in display hardware and vision deficiencies in the viewer by shaping the wavefront for each object point using Zernike polynomials. It provides a precise, spatially variant lens function for every point, allowing for the correction of higher-order aberrations (astigmatism, coma) in addition to simple focus.

## Operating characteristics
- **Time Complexity:** Nearly the same as the fixed lens phase function case, as only one lens function needs to be recomputed per frame [S1].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Very fast when performed on the GPU, but may not achieve high video rates on all current hardware [S1].
- **Strengths:** Smooth and continuous falloff of aberration correction outside the foveal region; avoids sharp phase discontinuities found in piece-wise methods [S1].
- **Limitations:** Cannot present true depth of field for closely spaced points at varying depths around the fovea; limited by the eye's visual acuity falloff [S1].
- **When to Use:** When computational resources are limited and the user's gaze is tracked, and true depth of field for closely spaced objects is not critical [S1].

## Background
This method was introduced in the context of holographic near-eye displays for virtual and augmented reality [S1]. It was implemented on holographic display prototypes, with eye position simulated using a mouse cursor in lieu of an actual eye tracker [S1]. The method addresses the accommodation-convergence conflict by adjusting focus and addressing aberrations, while approximating depth of field in image space [S1].

## Sources
[S1] Holographic near-eye displays for virtual and augmented reality, https://doi.org/10.1145/3072959.3073624, fetched 2026-10-30
