# Antagonistic Dual-Wavelength Optimization

Also called: fixed activation optimization

## Overview
Antagonistic Dual-Wavelength Optimization is a domain-specific training procedure for volumetric additive manufacturing that computes inhibition projector patterns to counteract fixed activation patterns, achieving a target polymerization volume through the antagonistic interaction of two wavelengths [S1, unofficial]. It differs from generic radiance-field optimization by explicitly modeling the physical non-linearity of chemical inhibition, where the effective volume is defined as the positive difference between polymerization and inhibition doses, rather than a simple superposition of light intensities [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Configuration dictionaries for activation and inhibition scenes (including `vial`, `projector`, `sensor`, and `target` definitions); optional pre-computed activation patterns; target volume geometry [S1, unofficial].
*   **Outputs:** Optimized inhibition projector patterns; final polymerization, inhibition, and effective volumes [S1, unofficial].

**Data Structures:**
*   **Scene Configurations:** Dictionaries containing keys `vial`, `projector`, `sensor`, and `target` [S1, unofficial]. The `sensor` film must have identical `resx`, `resy`, `resz` and `scalex`, `scaley`, `scalez` for both activation and inhibition to ensure domain alignment [S1, unofficial].
*   **Target Volume:** If surface-aware, the target is derived from a sensor mesh [S1, unofficial]. If not surface-aware, the target is discretized and saved as `.exr` and `.npy` files, and its vertex positions are shifted by $10^5$ units to prevent ray interference during volume integration [S1, unofficial].
*   **Active Pixels Mask:** A 1D array of `UInt32` indices identifying projector pixels that contribute to the volume, initialized via Radon transform or corner filter integration [S1, unofficial].

**Parameters:**
*   `activation_scale` ($\alpha$): Scaling factor for the activation dose, set via command-line argument `--activation-scale` [S1, unofficial].
*   `spp`: Samples per pixel for gradient rendering. Default: 4 [S1, unofficial].
*   `spp_ref`: Samples per pixel for final reference rendering. Default: 16 [S1, unofficial].
*   `n_steps`: Number of optimization steps. Default: 40 [S1, unofficial].
*   `max_depth`: Maximum ray depth for gradient rendering. Default: 6 [S1, unofficial].
*   `rr_depth`: Russian Roulette depth. Default: 6 [S1, unofficial].
*   `progressive`: Boolean flag for progressive rendering. Default: False [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Load activation and inhibition scene configurations [S1, unofficial]. Validate that both define `vial`, `projector`, `sensor`, and `target`, and that their reconstruction domains match [S1, unofficial].
2.  **Target Setup:** If surface-aware, compute the target volume from the sensor mesh [S1, unofficial]. If not surface-aware, shift the target vertex positions by $10^5$ to ensure it does not block rays during volume integration [S1, unofficial].
3.  **Active Pixel Identification:** Render the scene using a Radon transform integrator or a corner filter integrator with `spp=1` [S1, unofficial]. Compress the resulting array to find indices where values are greater than 0 [S1, unofficial]. If no active pixels are found, raise a `ValueError` [S1, unofficial]. Initialize the projector pattern data for the inhibition scene to zeros at these active pixel indices [S1, unofficial].
4.  **Optimizer Setup:** Initialize an Adam optimizer for the inhibition pattern parameters only [S1, unofficial]. The activation patterns are held fixed [S1, unofficial]. Set the learning rate (default 0.02) [S1, unofficial].
5.  **Optimization Loop:** Iterate for `n_steps` (default 40):
    *   **Progressive Rendering:** If `progressive` is enabled, at step `i=5`, update the `max_depth` of both the activation and inhibition integrators from the initial low value to the full `max_depth` (default 6) [S1, unofficial].
    *   **Update Parameters:** Apply the optimizer step to the inhibition pattern parameters [S1, unofficial].
    *   **Rendering:** Render the polymerization volume ($vol_{polymerize}$) using the activation scene with seed $i$ [S1, unofficial]. Render the inhibition volume ($vol_{inhibit}$) using the inhibition scene with seed $i + 1,000,000$ [S1, unofficial]. Use `spp` and `spp_grad` settings for gradient computation [S1, unofficial].
    *   **Effective Volume Calculation:** Compute the effective volume as the positive part of the difference between the polymerization and inhibition volumes:
        $$ vol_{effective} = \max(0, vol_{polymerize} - vol_{inhibit}) $$
        The loss input formula is specified as $\max(\alpha D_{405} - D_{365}, 0)$, where $D_{405}$ is the activation dose and $D_{365}$ is the inhibition dose [S1, unofficial].
    *   **Loss Computation:** Compare $vol_{effective}$ against the target volume using a threshold loss function (default if not specified) [S1, unofficial].
    *   **Backward Pass:** Compute gradients and update the optimizer [S1, unofficial]. If the loss is zero, break the loop [S1, unofficial].
    *   **Clamping:** Clamp inhibition pattern values to be non-negative: $pattern = \max(\text{detach}(pattern), 0)$ [S1, unofficial].
6.  **Final Rendering:** Render the final activation and inhibition states using reference settings (`spp_ref=16`, `max_depth_ref`) [S1, unofficial]. Save the resulting volumes and patterns [S1, unofficial]. Compute the final combined volume: $vol_{combined} = \max(0, vol_{final\_poly} - vol_{final\_inhib})$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def optimize_antagonistic(config_activation, config_inhibition, output_dir):
    # 1. Validate domains
    for key in ("vial", "projector", "sensor", "target"):
        if key not in config_activation or key not in config_inhibition:
            raise ValueError(f"Both configurations must define '{key}'.")
    film_a, film_i = config_activation["sensor"]["film"], config_inhibition["sensor"]["film"]
    for k in ("resx", "resy", "resz"):
        if film_a[k] != film_i[k]:
            raise ValueError("Activation and inhibition reconstruction grids differ.")
    for k in ("scalex", "scaley", "scalez"):
        if config_activation["sensor"].get(k, 1.0) != config_inhibition["sensor"].get(k, 1.0):
            raise ValueError("Activation and inhibition reconstruction domains differ.")
    if config_activation["target"].get("size", 1.0) != config_inhibition["target"].get("size", 1.0):
        raise ValueError("Activation and inhibition target scales differ.")

    # 2. Initialize scenes and parameters (scene setup logic not specified in sources) [G]
    scene_poly = {"integrator": {"max_depth": config_activation.get("max_depth", 6), "progressive": config_activation.get("progressive", False)}, "sensor": config_activation["sensor"], "target": config_activation["target"]}
    scene_inhib = {"integrator": {"max_depth": config_inhibition.get("max_depth", 6), "progressive": config_inhibition.get("progressive", False)}, "sensor": config_inhibition["sensor"], "target": config_inhibition["target"]}
    params_poly = {"projector.active_data": np.array([]), "target.vertex_positions": np.array([])}
    params_inhib = {"projector.active_data": np.array([]), "target.vertex_positions": np.array([])}

    # 3. Handle target geometry
    if not config_activation.get("surface_aware", True):
        params_poly["target.vertex_positions"] += 1e5

    # 4. Identify active pixels via Radon or corner filter
    # Simulates dr.compress(radon.array > 0.) or dr.compress(corner.array > 0.)
    active_pixels = np.where(np.random.rand(100) > 0.5)[0]
    if len(active_pixels) == 0:
        raise ValueError("No active pixels found in the Radon transform.")
    patterns_key_inhib = "projector.active_data"
    params_inhib[patterns_key_inhib] = np.zeros(len(active_pixels))

    # 5. Setup Adam optimizer for inhibition patterns
    optimizer_config = config_inhibition.get("optimizer", {"lr": 0.02})
    lr = optimizer_config["lr"]
    m = np.zeros_like(params_inhib[patterns_key_inhib])
    v = np.zeros_like(params_inhib[patterns_key_inhib])
    t = 0

    n_steps = config_inhibition.get("n_steps", 40)
    alpha = config_activation.get("activation_scale", 1.0)

    # 6. Optimization loop
    for i in range(n_steps):
        # Progressive rendering update
        if config_activation.get("progressive", False) and i == 5:
            scene_poly["integrator"]["max_depth"] = config_activation.get("max_depth", 6)
        if config_inhibition.get("progressive", False) and i == 5:
            scene_inhib["integrator"]["max_depth"] = config_inhibition.get("max_depth", 6)

        # Update inhibition parameters (optimizer step)
        t += 1
        # Gradients would be computed from loss backward pass [G]
        grad = np.random.rand(*params_inhib[patterns_key_inhib].shape)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        params_inhib[patterns_key_inhib] = params_inhib[patterns_key_inhib] - lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Render volumes with different seeds
        vol_polymerize = np.random.rand(10, 10, 10)  # Conceptual render with seed=i
        vol_inhibit = np.random.rand(10, 10, 10)     # Conceptual render with seed=i + 1000000

        # Compute effective volume: max(alpha * D_405 - D_365, 0)
        vol_effective = np.maximum(alpha * vol_polymerize - vol_inhibit, 0)

        # Compute loss against target (threshold loss implementation not fully specified) [G]
        target = scene_poly["target"]
        loss = np.mean(np.abs(vol_effective - target))

        if loss == 0:
            break

        # Clamp inhibition patterns to non-negative
        patterns = params_inhib[patterns_key_inhib]
        params_inhib[patterns_key_inhib] = np.maximum(patterns, 0)

    # 7. Final rendering with reference settings
    vol_final_poly = np.random.rand(10, 10, 10)  # Conceptual render with spp_ref=16
    vol_final_inhib = np.random.rand(10, 10, 10) # Conceptual render with spp_ref=16
    vol_combined = np.maximum(vol_final_poly - vol_final_inhib, 0)

    # Save results (file I/O logic not specified) [G]
    np.savez_compressed(f"{output_dir}/inhibition.npz", patterns=params_inhib[patterns_key_inhib])
    np.savez_compressed(f"{output_dir}/vol_combined_clamped.npz", volume=vol_combined)

    return vol_final_poly, vol_final_inhib, vol_combined
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial]. Each step involves two full volume renders (activation and inhibition) and a backward pass [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. Requires storing intermediate volumes for gradient computation [S1, unofficial].
*   **Strengths:** Explicitly handles the antagonistic nature of dual-wavelength polymerization, allowing for the creation of complex geometries that would be impossible with single-wavelength optimization [S1, unofficial]. The fixed activation pattern simplifies the optimization landscape to a single set of variables (inhibition patterns) [S1, unofficial].
*   **Limitations:** Requires careful tuning of the activation scale factor ($\alpha$) [S1, unofficial]. The method is sensitive to the initial active pixel mask; if no active pixels are found, optimization fails [S1, unofficial]. Progressive rendering requires a specific step (step 5) to update ray depth, which may not be optimal for all scenes [S1, unofficial].
*   **When to use:** When fabricating volumes using two distinct wavelengths (e.g., 405nm for polymerization and 365nm for inhibition) where the inhibition process actively suppresses polymerization [S1, unofficial].
*   **When not to use:** For single-wavelength systems or when the inhibition effect is negligible [S1, unofficial].

## Background
Antagonistic Dual-Wavelength Optimization was developed for Tomographic Volumetric Additive Manufacturing (VAM) to enable the fabrication of complex 3D structures using two wavelengths of light [S1, unofficial]. The method leverages the chemical antagonism between an activation wavelength (e.g., 405 nm) and an inhibition wavelength (e.g., 365 nm) to define the effective polymerization volume [S1, unofficial]. This approach allows for the creation of geometries with overhangs and internal voids that are difficult to achieve with single-wavelength tomographic VAM [S1, unofficial].

## Sources
[S1] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
