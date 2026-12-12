# TVAM Integrator

Also called: common TVAM integrator base class

## Overview
The TVAM Integrator is a base class for volumetric additive manufacturing (TVAM) that manages projector ray sampling, time sampling, and regular versus stochastic sampling modes [S1, unofficial]. It diverges from standard direct volume ray casting by accumulating polymerization dose rather than color, and supports complex emitter motions and time-varying patterns for inverse rendering optimization [S1, unofficial]. It builds on [Direct Volume Ray Casting](19-direct-volume-ray-casting.md) but replaces the standard front-to-back compositing step with dose accumulation and loss evaluation [S1, unofficial].

## How it works
The integrator samples rays from projector emitters over a defined print time, accounting for spatial and temporal variations in the light source [S1, unofficial]. It distinguishes between regular (deterministic) and stochastic sampling, which dictates how pixel coordinates and time offsets are generated [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `props`: A configuration dictionary containing `K`, `M`, `tp`, `top`, `tinhibitor`, `weight_object`, `weight_void`, `weight_limit`, `weight_sparsity`, `sample_time`, `print_time`, `target_id`, `transmission_only`, and `regular_sampling` [S1, unofficial].
    *   `scene`: A scene graph containing shapes, including a target shape identified by `target_id` and an interior resin medium [S1, unofficial].
    *   `sampler`: A random number generator providing 2D and 1D uniform samples [S1, unofficial].
    *   `emitters`: A list of projector emitter definitions, each potentially containing a motion model for trajectory evaluation [S1, unofficial].
*   **Outputs:**
    *   Ray origins, directions, and weights for each sample [S1, unofficial].
    *   Polymerization dose accumulation is implicitly handled through the integrator's interaction with the scene's medium and target mask [S1, unofficial].

### Data Structures
The integrator relies on standard scene graph elements (shapes, emitters) and temporary arrays for ray samples rather than defining a unique persistent data structure [S1, unofficial]. Motion trajectories are stored in dedicated model objects (e.g., `CircularMotion`) that hold parameters like `distance`, `tilt`, and `clockwise` direction [S1, unofficial].

### Parameters
*   `K`: Exponent for the thresholded loss function, default 2 [S1, unofficial].
*   `M`: Exponent for the sparsity loss function, default 4 [S1, unofficial].
*   `tp`: Polymerization threshold parameter, default 0.1 [S1, unofficial].
*   `top`: Over-polymerization threshold parameter, default 0.2 [S1, unofficial].
*   `tinhibitor`: Inhibitor threshold parameter, default 0.2 [S1, unofficial].
*   `weight_object`: Weight for object region loss, default 1 [S1, unofficial].
*   `weight_void`: Weight for void region loss, default 1 [S1, unofficial].
*   `weight_limit`: Weight for limit region loss, default 1 [S1, unofficial].
*   `weight_sparsity`: Weight for sparsity penalty, default 0 [S1, unofficial].
*   `sample_time`: Boolean, default False. If true, adds a stochastic offset to the time sample [S1, unofficial].
*   `print_time`: Float, default 1.0. Used to scale the ray weight by $1/\text{print\_time}$ [S1, unofficial].
*   `target_id`: String, default 'target'. The ID of the target shape for surface-aware discretization [S1, unofficial].
*   `transmission_only`: Boolean, default True. If true, only samples the transmission component of the BSDF at interfaces [S1, unofficial].
*   `regular_sampling`: Boolean, default False. If true, samples from the center of the pixel (0.5 offset) instead of using a random offset [S1, unofficial].

### Steps
1.  **Prepare:**
    *   If `regular_sampling` is true, force `spp` (samples per pixel) to 1, because shooting from the pixel center makes `spp > 1` nonsensical [S1, unofficial].
    *   Check if `wavefront_size` (calculated as `active_size * spp`) exceeds $2^{32}$; if so, raise an exception [S1, unofficial].
2.  **Parse Scene:**
    *   Iterate over scene shapes to locate the target shape (by `target_id`) and the interior medium [S1, unofficial].
    *   Raise an error if more than one interior medium is found [S1, unofficial].
3.  **Sample Rays:**
    *   Compute discrete sample positions by repeating `active_pixels` `spp` times [S1, unofficial].
    *   Compute pixel coordinates from `pixel_idx`:
        $$ \text{row\_idx} = \text{pixel\_idx} // w $$
        $$ \text{pos.y} = \text{row\_idx} $$
        $$ \text{pos.x} = \text{pixel\_idx} - \text{row\_idx} \times w $$
        where $w$ is the projector width [S1, unofficial].
    *   Convert pixel position to the floating-point range $[0, 1]$:
        *   If `regular_sampling` is true, add a 0.5 offset to both coordinates [S1, unofficial].
        *   Otherwise, add `sampler.next_2d()` to both coordinates [S1, unofficial].
        *   Scale by $1/w$ and $1/h$ respectively [S1, unofficial].
    *   Compute time sample:
        $$ \text{time} = \text{emitter\_idx} / n\_patterns $$
        *   If `sample_time` is true, add `sampler.next_1d()` to the numerator before dividing by $n\_patterns$ [S1, unofficial].
    *   Sample ray from emitter using the computed position and time, evaluating any attached motion model [S1, unofficial].
    *   Scale ray weight by `print_time` (specifically, multiply by $1/\text{print\_time}$) [S1, unofficial].
4.  **Evaluate Loss (Optional/Contextual):**
    *   In inverse rendering contexts, evaluate the loss function based on accumulated polymerization dose $x_{\text{polymerization}}$ and inhibitor concentration $x_{\text{inhibitor}}$ [S1, unofficial].
    *   The loss uses ReLU-based thresholds:
        $$ \text{eval\_in} = w_{\text{object}} \cdot \max(0, t_p - x_{\text{polymerization}} + x_{\text{inhibitor}})^K + w_{\text{limit}} \cdot \max(0, x_{\text{polymerization}} - t_{\text{op}})^K $$
        $$ \text{eval\_out} = w_{\text{void}} \cdot \max(0, t_{\text{inhibitor}} - x_{\text{inhibitor}} + x_{\text{polymerization}})^K $$
        $$ \text{eval\_sparsity} = |\text{patterns}|^M \cdot w_{\text{sparsity}} $$
        where `target` is a binary inside/outside mask [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Ray:
    def __init__(self, origin, direction, time, weight):
        self.origin = origin
        self.direction = direction
        self.time = time
        self.weight = weight

class Sampler:
    def next_2d(self):
        return (0.5, 0.5)
    def next_1d(self):
        return 0.5

def prepare(props, active_size, spp):
    K = props.get('K', 2)
    M = props.get('M', 4)
    tp = props.get('tp', 0.1)
    top = props.get('top', 0.2)
    tinhibitor = props.get('tinhibitor', 0.2)
    weight_object = props.get('weight_object', 1)
    weight_void = props.get('weight_void', 1)
    weight_limit = props.get('weight_limit', 1)
    weight_sparsity = props.get('weight_sparsity', 0)
    sample_time = props.get('sample_time', False)
    print_time = props.get('print_time', 1.0)
    target_id = props.get('target_id', 'target')
    transmission_only = props.get('transmission_only', True)
    regular_sampling = props.get('regular_sampling', False)

    if regular_sampling:
        spp = 1
    wavefront_size = active_size * spp
    if wavefront_size > 2**32:
        raise ValueError("Wavefront size exceeds 2^32")
    return {
        'K': K, 'M': M, 'tp': tp, 'top': top, 'tinhibitor': tinhibitor,
        'weight_object': weight_object, 'weight_void': weight_void,
        'weight_limit': weight_limit, 'weight_sparsity': weight_sparsity,
        'sample_time': sample_time, 'print_time': print_time,
        'target_id': target_id, 'transmission_only': transmission_only,
        'regular_sampling': regular_sampling, 'spp': spp
    }

def parse_scene(scene, target_id):
    target_shape = None
    interior_medium = None
    for shape in scene.shapes:
        if shape.id == target_id:
            target_shape = shape
        if shape.is_medium():
            if interior_medium is not None:
                raise ValueError("More than one interior medium found")
            interior_medium = shape
    if target_shape is None or interior_medium is None:
        raise ValueError("Target shape or interior medium not found")
    return target_shape, interior_medium

def sample_rays(sampler, emitters, n_patterns, w, h, active_pixels, spp, regular_sampling, sample_time, print_time):
    rays = []
    sample_indices = active_pixels * spp
    for emitter_idx, emitter in enumerate(emitters):
        for pixel_idx in sample_indices:
            row_idx = pixel_idx // w
            pos_y = row_idx
            pos_x = pixel_idx - row_idx * w

            if regular_sampling:
                u = (pos_x + 0.5) / w
                v = (pos_y + 0.5) / h
            else:
                u = (pos_x + sampler.next_2d()[0]) / w
                v = (pos_y + sampler.next_2d()[1]) / h

            if sample_time:
                time = (emitter_idx + sampler.next_1d()) / n_patterns
            else:
                time = emitter_idx / n_patterns

            origin = emitter.position
            direction = emitter.direction
            weight = 1.0 / print_time
            rays.append(Ray(origin, direction, time, weight))
    return rays

def eval_loss(x_polymerization, x_inhibitor, patterns, target_mask, params):
    K = params['K']
    M = params['M']
    tp = params['tp']
    top = params['top']
    tinhibitor = params['tinhibitor']
    w_obj = params['weight_object']
    w_void = params['weight_void']
    w_lim = params['weight_limit']
    w_sp = params['weight_sparsity']

    loss_in = w_obj * max(0, tp - x_polymerization + x_inhibitor)**K + \
              w_lim * max(0, x_polymerization - top)**K
    loss_out = w_void * max(0, tinhibitor - x_inhibitor + x_polymerization)**K
    loss_sparsity = abs(patterns)**M * w_sp

    loss = loss_in if target_mask > 0 else loss_out
    return loss, loss_sparsity
```

### Edge Cases and Pitfalls
*   **Wavefront Overflow:** If `active_size * spp` exceeds $2^{32}$, the integrator raises an exception [S1, unofficial].
*   **Regular Sampling vs. SPP:** If `regular_sampling` is true, `spp` must be 1, as multiple samples per pixel contradict deterministic center sampling [S1, unofficial].
*   **Multiple Media:** The integrator expects exactly one interior medium; finding more than one raises an error [S1, unofficial].
*   **Missing Target/Medium:** If the target shape or interior medium is not found in the scene, an error is raised [S1, unofficial].

## Subtopics

### [CornerIntegrator](7445-cornerintegrator.md)
The CornerIntegrator is a specialized volumetric integrator for TVAM that filters out rays intersecting the corners of the target build volume. It solves discretization artifacts caused by the discrete nature of Digital Micromirror Device (DMD) pixels near the boundaries of the target shape. Unlike the Radon Integrator, which projects the entire volume, the CornerIntegrator actively masks out hits near object corners based on a distance threshold to ensure surface-aware discretization.

### [Radon Integrator](7470-radon-integrator.md)
The Radon Integrator computes the Radon transform (projection) of a volume by tracing rays through a purely absorptive medium and accumulating attenuation along the path.

### HoloVAM
HoloVAM is a volumetric additive manufacturing technique that uses holographic phase modulation to project light patterns into a photocurable resin, improving light efficiency and allowing 3D digital control of the light beam (e.g., depth of focus, scattering mitigation) compared to amplitude-based TVAM [S1, unofficial]. It builds on the TVAM Integrator by replacing standard amplitude modulation with phase-encoded computer-generated holograms (CGH) displayed on a spatial light modulator (SLM/DMD) in a Fourier configuration [S1, unofficial]. Unlike amplitude-based TVAM variants, HoloVAM encodes both the projection pattern and the point spread function (PSF) into the phase, enabling higher light efficiency and extended depth of focus [S1, unofficial].

### [Antagonistic Dual-Wavelength TVAM](19783-antagonistic-dual-wavelength-tvam.md)
Antagonistic Dual-Wavelength TVAM is a volumetric additive manufacturing integrator that suppresses tomographic background dose by combining a patterned activation field (405 nm) with a separately optimized inhibition field (365 nm). It extends the standard TVAM Integrator by adding a second wavelength channel, allowing the definition of complete 3D geometries through inhibition and mitigating diffusion- and attenuation-driven loss of spatial fidelity.

### Striation Mitigation via Diffuse Illumination
A two-phase printing strategy to remove striation (groove-like patterns caused by wave-guiding effects of partially polymerized resin) by projecting patterns only at the beginning, followed by diffuse uniform illumination [S2]. Phase 1 projects the optimized illumination patterns only at the beginning of the printing process [S2]. Phase 2 uses diffuse illumination to uniformly cure resin that surpasses an absorptive threshold [S2]. Webber et al. [2024] propose an alternative optical system that homogeneously blurs the print to avoid striation, but this comes at the cost of resolution [S2].

## Operating characteristics
Time and memory complexity scale linearly with the number of samples and emitters, though exact measured performance metrics are not given in the sources [S1, unofficial]. The integrator supports flexible emitter motions and time-varying patterns, but requires careful tuning of loss function weights and thresholds [S1, unofficial]. Regular sampling limits the ability to reduce variance through multiple samples per pixel [S1, unofficial].

## Background
The TVAM Integrator originates from the Dr. TVAM project, which focuses on inverse rendering for Tomographic Volumetric Additive Manufacturing [S1, unofficial]. It was developed to enable the optimization of light patterns for 3D printing by differentiating through the light transport simulation [S1, unofficial]. The integrator is part of a broader effort to apply physically-based inverse rendering techniques to additive manufacturing, allowing for the automatic generation of print patterns that produce desired 3D geometries [S2].

## Sources
[S1] Dr. TVAM – Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://github.com/rgl-epfl/drtvam, fetched 2026-10-26 (unofficial)
[S2] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
