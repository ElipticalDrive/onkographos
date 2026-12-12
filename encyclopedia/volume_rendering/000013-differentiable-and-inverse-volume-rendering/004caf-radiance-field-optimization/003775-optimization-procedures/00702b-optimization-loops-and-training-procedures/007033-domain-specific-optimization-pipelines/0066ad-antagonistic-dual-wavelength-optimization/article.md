# Antagonistic Dual-Wavelength Optimization

Also called: fixed activation optimization

## Overview
Antagonistic Dual-Wavelength Optimization is a domain-specific differentiable optimization workflow for volumetric additive manufacturing that trains inhibition projector patterns against fixed activation projector patterns to achieve a target volumetric polymerization state [S1, unofficial]. It solves the problem of generating precise 3D polymer structures by evaluating the loss on the effective volume resulting from the antagonistic interaction of two distinct wavelengths, distinguishing it from single-wavelength optimization methods [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Configuration dictionaries for activation and inhibition scenes (including vial, projector, sensor, and target definitions); optional pre-computed activation patterns; target mesh or volume geometry.
*   **Outputs:** Optimized inhibition projector patterns; final polymerization volume ($vol_{polymerize}$); final inhibition volume ($vol_{inhibit}$); combined clamped effective volume ($vol_{combined\_clamped}$).

**Data Structures:**
*   **Scene Configs:** Dictionaries containing keys `vial`, `projector`, `sensor`, `target`. The `sensor.film` must have identical `resx`, `resy`, `resz` and `scalex`, `scaley`, `scalez` for both activation and inhibition. The `target.size` must also match [S1, unofficial].
*   **Active Pixels Mask:** A 1D array of `UInt32` indices representing valid projector pixels, derived from a Radon transform or corner filter [S1, unofficial].
*   **Pattern Parameters:** Float arrays corresponding to projector active pixels, initialized to zero for inhibition [S1, unofficial].

**Numbered Steps:**

1.  **Initialize Scene Components:** Load the target mesh and vial geometry for both activation and inhibition projectors [S1, unofficial].
2.  **Compute Target Volume:**
    *   If the sensor is surface-aware, compute the volume directly from the sensor [S1, unofficial].
    *   Otherwise, discretize the scene and save as `.exr` and `.npy` files [S1, unofficial].
    *   *Pitfall:* The final sensor must not be surface-aware; if it is, a `ValueError` is raised [S1, unofficial].
3.  **Filter Active Pixels (Optional):** Initialize the projector active pixels mask using either a Radon transform or a corner filter integrator. Zero out the pattern data for inactive pixels [S1, unofficial].
    *   *Pitfall:* If no active pixels are found in the Radon transform or corner filter, a `ValueError` is raised [S1, unofficial].
4.  **Set Up Optimizer:** Configure the Adam optimizer for the inhibition patterns only. The activation patterns are held fixed [S1, unofficial].
5.  **Optimization Loop:** Iterate for $n\_steps$ (default 40):
    a.  **Progressive Rendering Update:** If progressive rendering is enabled, increase the integrator `max_depth` from the initial low value to the full `max_depth` at step 5 [S1, unofficial].
    b.  **Update Parameters:** Update inhibition parameters via the optimizer [S1, unofficial].
    c.  **Render Volumes:** Render the polymerization volume ($vol_{polymerize}$) and inhibition volume ($vol_{inhibit}$) using separate scenes and different random seeds ($i$ and $i + 1,000,000$) [S1, unofficial].
    d.  **Compute Effective Volume:** Calculate the effective volume as the positive part of the difference:
        $$vol_{effective} = \max(0, vol_{polymerize} - vol_{inhibit})$$
        Alternatively, using dose inputs:
        $$vol_{effective} = \max(\alpha D_{405} - D_{365}, 0)$$
        where $D_{405}$ is the activation dose, $D_{365}$ is the inhibition dose, and $\alpha$ is the activation scale factor [S1, unofficial].
    e.  **Calculate Loss:** Compare $vol_{effective}$ against the target volume using the specified loss function (e.g., threshold loss) [S1, unofficial].
    f.  **Backward Pass:** Perform the backward pass and check for convergence. If loss is zero, break the loop [S1, unofficial].
    g.  **Optimizer Step and Clamping:** Update the optimizer step and clamp inhibition pattern values to be non-negative:
        $$pattern = \max(\text{detach}(pattern), 0)$$
        [S1, unofficial].
6.  **Final Rendering:** After convergence, render final activation and inhibition states using reference settings (higher `spp`, `max_depth_ref`) and save the resulting volumes and patterns [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import drjit as dr
import mitsuba as mi
import numpy as np

def antagonistic_dual_wavelength_optimization(config_poly, config_inhib, output):
    # 1. Validate domains
    validate_domains(config_poly, config_inhib)

    # 2. Load scenes
    scene_poly = mi.load_dict(load_scene(config_poly))
    scene_inhib = mi.load_dict(load_scene(config_inhib))
    params_poly = mi.traverse(scene_poly)
    params_inhib = mi.traverse(scene_inhib)

    # 3. Setup components
    components_poly = setup_scene_components(config_poly, scene_poly, params_poly, os.path.join(output, "activation"), None)
    components_inhib = setup_scene_components(config_inhib, scene_inhib, params_inhib, os.path.join(output, "inhibition"), None)

    # 4. Filter active pixels (example with Radon)
    radon_integrator = mi.load_dict({'type': 'radon', ...} | config_poly.get('filter_radon', {}))
    radon = mi.render(scene_poly, integrator=radon_integrator, spp=1)
    active_pixels = dr.compress(radon.array > 0.) + dr.opaque(mi.UInt32, 0)
    dr.eval(active_pixels)

    if len(active_pixels) == 0:
        raise ValueError("No active pixels found in the Radon transform.")

    patterns_key_inhib = components_inhib['patterns_key']
    params_inhib[patterns_key_inhib] = dr.zeros(mi.Float, dr.width(active_pixels))
    params_inhib.update()

    # 5. Setup optimizer (Adam only for inhibition)
    optimizer_config = config_inhib.get("optimizer", {"type": "adam", "lr": 0.02})
    opt_inhib = mi.ad.Adam(**optimizer_config)
    opt_inhib[patterns_key_inhib] = params_inhib[patterns_key_inhib]

    # 6. Setup loss
    loss_type = config_poly['loss'].pop('type', 'threshold')
    loss_fn = losses[loss_type](config_poly['loss'])

    n_steps = config_inhib.get('n_steps', 40)
    target = components_poly['target']
    poly_scale = config_poly.get('activation_scale', 1.0) # alpha

    print("Optimizing inhibition patterns against fixed activation...")

    for i in range(n_steps):
        # Handle progressive rendering depth update at step 5
        if components_poly['progressive'] and i == 5:
            components_poly['integrator'].max_depth = components_poly['max_depth']
        if components_inhib['progressive'] and i == 5:
            components_inhib['integrator'].max_depth = components_inhib['max_depth']

        with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
            params_inhib.update(opt_inhib)

            # Render volumes with different seeds
            vol_polymerize = mi.render(
                scene_poly, params_poly,
                integrator=components_poly['integrator'],
                sensor=components_poly['sensor'],
                spp=components_poly['spp'],
                spp_grad=components_poly['spp_grad'],
                seed=i
            )
            dr.schedule(vol_polymerize)

            vol_inhibit = mi.render(
                scene_inhib, params_inhib,
                integrator=components_inhib['integrator'],
                sensor=components_inhib['sensor'],
                spp=components_inhib['spp'],
                spp_grad=components_inhib['spp_grad'],
                seed=i + 1000000
            )
            dr.eval(vol_inhibit)

            # Compute effective volume
            # Formula: max(alpha * D_405 - D_365, 0)
            # Assuming vol_polymerize represents D_405 and vol_inhibit represents D_365
            vol_effective = dr.maximum(poly_scale * vol_polymerize - vol_inhibit, 0)

            # Calculate loss
            loss = loss_fn(vol_effective, target)

            # Backward pass
            dr.backward(loss)

            # Check convergence
            if dr.loss(loss) == 0:
                break

            # Optimizer step and clamp
            opt_inhib.step()
            params_inhib[patterns_key_inhib] = dr.maximum(dr.detach(params_inhib[patterns_key_inhib]), 0)
            params_inhib.update()

    # 7. Final rendering
    integrator_final = mi.load_dict({
        'type': 'volumeintegrator',
        'max_depth': config_inhib.get('max_depth_ref', 16),
        ...
    })
    
    vol_final_poly = mi.render(scene_poly, params_poly, integrator=integrator_final, sensor=components_poly['sensor'], spp=16)
    vol_final_inhib = mi.render(scene_inhib, params_inhib, integrator=integrator_final, sensor=components_inhib['sensor'], spp=16)

    vol_combined = vol_final_poly - vol_final_inhib
    vol_combined_clamped = dr.maximum(vol_combined, 0)

    # Save results
    save_vol(vol_combined_clamped, os.path.join(output, "vol_combined_clamped.exr"))
    np.save(os.path.join(output, "vol_combined_clamped.npy"), vol_combined_clamped.numpy())
    
    # Save inhibition patterns
    imgs_final_inhib = vol_final_inhib.numpy()
    np.savez_compressed(os.path.join(output, "patterns.npz"), patterns=imgs_final_inhib)
    
    # Normalized uint8 patterns
    array_inhib = imgs_final_inhib
    max_intensity_inhib = np.max(array_inhib)
    if max_intensity_inhib > 0:
        normalized_inhib = (array_inhib / max_intensity_inhib * 255).astype(np.uint8)
    else:
        normalized_inhib = np.zeros_like(array_inhib, dtype=np.uint8)
    np.savez_compressed(os.path.join(output, "patterns_normalized_uint8.npz"), patterns=normalized_inhib)

    return vol_final_poly, vol_final_inhib, vol_combined_clamped
```

**Parameters:**
*   `activation_scale` ($\alpha$): Scaling factor for the activation dose, set via command-line argument `--activation-scale` [S1, unofficial].
*   `spp`: Samples per pixel for gradient rendering, default 4 [S1, unofficial].
*   `spp_ref`: Samples per pixel for final reference rendering, default 16 [S1, unofficial].
*   `n_steps`: Number of optimization steps, default 40 [S1, unofficial].
*   `max_depth`: Maximum ray depth for gradient rendering, default 6 [S1, unofficial].
*   `rr_depth`: Russian Roulette depth, default 6 [S1, unofficial].
*   `progressive`: Boolean flag for progressive rendering, default False [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If progressive rendering is enabled, the integrator `max_depth` is increased from the initial low value to the full `max_depth` at step 5 [S1, unofficial].
*   The final sensor must not be surface-aware; if it is, a `ValueError` is raised [S1, unofficial].
*   If no active pixels are found in the Radon transform or corner filter, a `ValueError` is raised [S1, unofficial].
*   The activation and inhibition reconstruction grids (`resx`, `resy`, `resz`) and scales (`scalex`, `scaley`, `scalez`) must match exactly [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of optimization steps ($n\_steps$) and the cost of rendering two volumes per step.
*   **Memory Complexity:** Proportional to the scene complexity and the resolution of the sensor grids for both activation and inhibition scenes.
*   **Measured Performance:** Default settings use 40 steps, 4 spp for gradients, and 16 spp for final rendering [S1, unofficial].
*   **Strengths:** Allows for precise control over the polymerization front by actively suppressing unwanted polymerization via the inhibition wavelength [S1, unofficial].
*   **Limitations:** Requires two synchronized projector systems and careful calibration of the antagonistic interaction [S1, unofficial].
*   **When to use:** When high-fidelity volumetric structures are required in additive manufacturing, specifically where over-polymerization must be actively prevented [S1, unofficial].
*   **When not to use:** For simple single-wavelength processes or when hardware constraints prevent dual-wavelength projection [S1, unofficial].

## Background
Antagonistic Dual-Wavelength Optimization originates from research in tomographic volumetric additive manufacturing, specifically addressing the need for precise control over polymerization kinetics using two wavelengths (e.g., 405 nm for activation and 365 nm for inhibition) [S1, unofficial]. It is implemented in the EPFL-LAPD repository for antagonistic dual-wavelength tomographic volumetric additive manufacturing [S1, unofficial].

## Sources
[S1] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
