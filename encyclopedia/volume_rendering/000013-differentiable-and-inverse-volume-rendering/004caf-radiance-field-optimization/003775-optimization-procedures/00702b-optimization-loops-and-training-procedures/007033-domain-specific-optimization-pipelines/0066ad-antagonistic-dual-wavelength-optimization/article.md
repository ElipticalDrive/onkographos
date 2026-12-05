# Antagonistic Dual-Wavelength Optimization

Also called: fixed activation optimization

## Overview
Antagonistic Dual-Wavelength Optimization is a domain-specific training procedure for volumetric additive manufacturing that synthesizes inhibition projector patterns against fixed activation projector patterns to achieve a target volumetric polymerization state [S1, unofficial]. It differs from general radiance-field optimization by explicitly modeling the antagonistic interaction of two distinct wavelengths (activation and inhibition) to define an effective volume, rather than optimizing a single radiance field [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Target mesh geometry, vial geometry, fixed activation projector patterns (pre-computed or provided), and configuration parameters for both activation and inhibition scenes [S1, unofficial].
- **Outputs:** Optimized inhibition projector patterns, final activation and inhibition volumes, and the combined clamped effective volume [S1, unofficial].

**Data Structures:**
The method relies on two separate scene representations: one for the activation (polymerization) process and one for the inhibition process [S1, unofficial].
- **Scene Components:** Each scene contains a projector, sensor, integrator, and target definition [S1, unofficial].
- **Parameters:** The key trainable parameter is the inhibition pattern data (`params_inhib[patterns_key_inhib]`) [S1, unofficial]. The activation pattern data is fixed (`params_poly['projector.active_data']`) [S1, unofficial].
- **Active Pixels Mask:** A boolean or integer mask identifying valid projector pixels, derived from a Radon transform or corner filter [S1, unofficial].

**Numbered Steps:**
1. **Initialize Scene Components:** Load the target mesh and vial geometry for both activation and inhibition projectors [S1, unofficial].
2. **Compute Target Volume:**
   - If the sensor is surface-aware, compute the volume directly from the sensor data [S1, unofficial].
   - Otherwise, discretize the scene and save the target as `.exr` and `.npy` files [S1, unofficial].
3. **Filter Active Pixels (Optional):**
   - Apply a Radon transform or corner filter integrator to initialize the projector active pixels mask [S1, unofficial].
   - Zero out the pattern data for inactive pixels [S1, unofficial].
   - **Pitfall:** If no active pixels are found, raise a `ValueError` [S1, unofficial].
4. **Setup Optimizer:** Initialize the Adam optimizer for the inhibition patterns only. The activation patterns are held fixed [S1, unofficial].
5. **Optimization Loop:** Iterate for `n_steps` (default 40):
   - **Progressive Rendering:** If progressive rendering is enabled, increase the integrator `max_depth` from the initial low value to the full `max_depth` at step 5 [S1, unofficial].
   - **Update Parameters:** Update inhibition parameters using the optimizer [S1, unofficial].
   - **Render Volumes:**
     - Render the polymerization volume ($vol_{polymerize}$) using the activation scene with random seed $i$ [S1, unofficial].
     - Render the inhibition volume ($vol_{inhibit}$) using the inhibition scene with random seed $i + 1,000,000$ [S1, unofficial].
   - **Compute Effective Volume:** Calculate the effective volume as the positive part of the difference:
     $$ vol_{effective} = \max(0, vol_{polymerize} - vol_{inhibit}) $$
     Alternatively, using dose inputs:
     $$ \text{Loss Input} = \max(\alpha D_{405} - D_{365}, 0) $$
     where $D_{405}$ is the activation dose, $D_{365}$ is the inhibition dose, and $\alpha$ is the activation scale factor [S1, unofficial].
   - **Calculate Loss:** Compare $vol_{effective}$ against the target volume using the specified loss function (e.g., threshold loss) [S1, unofficial].
   - **Backward Pass:** Perform the backward pass and check for convergence. If loss is zero, break the loop [S1, unofficial].
   - **Optimizer Step:** Update the optimizer step [S1, unofficial].
   - **Clamp Patterns:** Clamp inhibition pattern values to be non-negative:
     $$ pattern = \max(\text{detach}(pattern), 0) $$
     [S1, unofficial].
6. **Final Rendering:** After convergence, render final activation and inhibition states using reference settings (higher `spp`, `max_depth_ref`) [S1, unofficial].
7. **Save Results:** Save the resulting volumes and patterns [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_antagonistic(config_poly, config_inhib, output):
    # 1. Initialize scenes and parameters
    scene_poly = create_scene(config_poly)
    scene_inhib = create_scene(config_inhib)
    params_poly = get_params(scene_poly)
    params_inhib = get_params(scene_inhib)

    # 2. Setup scene components (projector, sensor, integrator, target)
    components_poly = setup_components(config_poly, scene_poly, params_poly, output + "/activation")
    components_inhib = setup_components(config_inhib, scene_inhib, params_inhib, output + "/inhibition")

    # 3. Validate domains (grids and scales must match)
    validate_domains(config_poly, config_inhib)

    # 4. Filter active pixels (Radon or corner filter)
    active_pixels = None
    if 'filter_radon' in config_poly:
        radon_data = render_volume(scene_poly, params_poly, create_integrator(config_poly['filter_radon']), spp=1)
        active_pixels = compress(radon_data > 0)
        if len(active_pixels) == 0:
            raise ValueError("No active pixels found in the Radon transform.")
    elif 'filter_corner' in config_poly:
        corner_data = render_volume(scene_poly, params_poly, create_integrator(config_poly['filter_corner']), spp=1)
        active_pixels = compress(corner_data > 0)
        if len(active_pixels) == 0:
            raise ValueError("No active pixels found in the corner filter.")

    if active_pixels is not None:
        params_poly['projector.active_pixels'] = active_pixels
        params_poly['projector.active_data'] = zeros(len(active_pixels))
        update_params(params_poly)

    # 5. Setup loss function
    if "loss" not in config_poly:
        config_poly['loss'] = {'type': 'threshold'}
    loss_fn = create_loss(config_poly['loss'])

    # 6. Setup optimizer for inhibition only
    patterns_key_inhib = components_inhib['patterns_key']
    optimizer_config = config_inhib.get("optimizer", {"type": "adam", "lr": 0.02})
    opt_inhib = AdamOptimizer(**optimizer_config)
    opt_inhib.add_param(params_inhib[patterns_key_inhib])

    n_steps = config_inhib.get('n_steps', 40)
    poly_scale = config_poly.get('activation_scale', 1.0)
    params_poly['projector.active_data'] = poly_scale * components_poly['patterns_fwd'].flatten()
    update_params(params_poly)

    target = components_poly['target']

    # 7. Optimization loop
    for i in range(n_steps):
        # Progressive rendering depth adjustment at step 5
        if components_poly['progressive'] and i == 5:
            components_poly['integrator'].max_depth = components_poly['max_depth']
        if components_inhib['progressive'] and i == 5:
            components_inhib['integrator'].max_depth = components_inhib['max_depth']

        update_params(params_inhib, opt_inhib)

        vol_polymerize = render_volume(scene_poly, params_poly, components_poly['integrator'], components_poly['sensor'], components_poly['spp'], seed=i)
        vol_inhibit = render_volume(scene_inhib, params_inhib, components_inhib['integrator'], components_inhib['sensor'], components_inhib['spp'], seed=i + 1000000)

        vol_effective = maximum(vol_polymerize - vol_inhibit, 0)
        loss = loss_fn(vol_effective, target)

        if loss == 0:
            break

        loss.backward()
        opt_inhib.step()

        # Clamp inhibition patterns to non-negative
        params_inhib[patterns_key_inhib] = maximum(detach(params_inhib[patterns_key_inhib]), 0)
        update_params(params_inhib)

    # 8. Final rendering with reference settings
    integrator_final = create_integrator({'type': 'volumeintegrator', 'max_depth': config_inhib.get('max_depth_ref', 16), 'spp': config_inhib.get('spp_ref', 16)})
    vol_final_poly = render_volume(scene_poly, params_poly, integrator_final, components_poly['sensor'])
    vol_final_inhib = render_volume(scene_inhib, params_inhib, integrator_final, components_inhib['sensor'])
    vol_combined = maximum(vol_final_poly - vol_final_inhib, 0)

    # Save results
    save_volume(vol_final_poly, output + "/vol_final_poly.exr")
    save_volume(vol_final_inhib, output + "/vol_final_inhib.exr")
    save_volume(vol_combined, output + "/vol_combined_clamped.exr")

    return vol_final_poly, vol_final_inhib, vol_combined
```

**Parameters:**
- `activation_scale` ($\alpha$): Scaling factor for the activation dose. Set via command-line argument `--activation-scale` [S1, unofficial].
- `spp`: Samples per pixel for gradient rendering. Default: 4 [S1, unofficial].
- `spp_ref`: Samples per pixel for final reference rendering. Default: 16 [S1, unofficial].
- `n_steps`: Number of optimization steps. Default: 40 [S1, unofficial].
- `max_depth`: Maximum ray depth for gradient rendering. Default: 6 [S1, unofficial].
- `rr_depth`: Russian Roulette depth. Default: 6 [S1, unofficial].
- `progressive`: Boolean flag for progressive rendering. Default: False [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Progressive Rendering:** If enabled, the integrator `max_depth` is increased from the initial low value to the full `max_depth` at step 5 [S1, unofficial].
- **Surface-Aware Sensor:** The final sensor must not be surface-aware; if it is, a `ValueError` is raised [S1, unofficial].
- **No Active Pixels:** If no active pixels are found in the Radon transform or corner filter, a `ValueError` is raised [S1, unofficial].
- **Domain Mismatch:** Activation and inhibition reconstruction grids (resx, resy, resz) and scales must match, or a `ValueError` is raised [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of optimization steps (`n_steps`) and the cost of rendering two volumes per step [G].
- **Memory Complexity:** Proportional to the scene size and the number of projector patterns. Two separate scenes are maintained in memory [G].
- **Strengths:** Explicitly handles the antagonistic nature of dual-wavelength polymerization, allowing for precise control over the effective volume by balancing activation and inhibition [G].
- **Limitations:** Requires pre-computed or fixed activation patterns. The optimization is sensitive to the choice of loss function and the scaling factor $\alpha$ [G].
- **When to Use:** When the manufacturing process involves two distinct wavelengths with antagonistic effects (e.g., polymerization and inhibition) and the activation pattern is known or fixed [G].
- **When Not to Use:** When a single-wavelength process is sufficient or when both activation and inhibition patterns need to be optimized simultaneously [G].

## Background
Antagonistic Dual-Wavelength Optimization was introduced by the EPFL Laboratory for Photonic and Integrated Systems (LAPD) in the context of tomographic volumetric additive manufacturing [S1, unofficial]. It addresses the challenge of creating complex 3D structures by leveraging the interaction between two light wavelengths, one promoting polymerization and the other inhibiting it [S1, unofficial]. This method allows for the creation of structures with high resolution and complex geometries that are difficult to achieve with single-wavelength approaches [S1, unofficial].

## Sources
[S1] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
