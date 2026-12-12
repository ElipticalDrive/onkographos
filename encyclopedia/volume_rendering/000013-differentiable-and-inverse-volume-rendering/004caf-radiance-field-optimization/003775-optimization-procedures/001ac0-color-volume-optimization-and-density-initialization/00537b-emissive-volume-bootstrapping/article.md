# Emissive Volume Bootstrapping

Also called: Emissive-Absorbing Initialization, Two-stage Emissive-Absorbing-Scattering Optimization

## Overview
Emissive Volume Bootstrapping is an initialization strategy for inverse volume rendering that overcomes local minima in the loss landscape of volumetric scattering coefficients [S1]. It solves the problem of gradient-based optimization getting stuck when reconstructing participating media by first optimizing a simplified, nonphysical model consisting of purely emissive and absorbing volumes, then using the resulting densities to initialize the physical scattering volume optimization [S1]. It sets itself apart from direct scattering optimization by decoupling density estimation from albedo estimation, leveraging the faster convergence of emissive-only models [S1].

## How it works
**Inputs:**
- Reference images of a scene containing participating media [S1].
- Camera poses and intrinsics for the reference images [G].
- A volumetric representation (e.g., voxel grid) capable of storing extinction coefficient $\sigma_t$, emission $L_e$, and scattering albedo $\alpha$ [S1].

**Outputs:**
- Initialized parameters for the physical scattering volume: extinction coefficient $\sigma_t$ and scattering albedo $\alpha$ [S1].

**Data Structures:**
The method operates on a volumetric grid [G]. Each voxel stores:
1. $\sigma_t$: Extinction coefficient (scalar) [S1].
2. $L_e$: Emission color (RGB vector) [S1].
3. $\alpha$: Scattering albedo (scalar) [S1].

**Steps:**

1. **Optimize Emissive Volume:**
   Optimize a simplified volume model that assumes no scattering (maximum path depth one) [S1]. The volume is defined by extinction $\sigma_t$ and emission $L_e$ [S1]. The rendering equation for a ray is $L = \int_0^\infty T(t) \sigma_t(t) L_e(t) dt$, where $T(t) = \exp(-\int_0^t \sigma_t(\tau) d\tau)$ [G]. The optimization minimizes the difference between rendered images and reference images [G]. This step benefits from minimal variance and fast convergence because it avoids the complexity of scattering integrals [S1].

2. **Extract Density:**
   Retrieve the optimized extinction coefficient $\sigma_t$ from the emissive volume optimization [S1]. This value serves as the initialization for the physical medium's extinction [S1].

3. **Initialize Scattering Volume:**
   Initialize the physical scattering volume parameters:
   - Set the extinction coefficient $\sigma_t$ to the value obtained in Step 2 [S1].
   - Initialize the scattering albedo $\alpha$ to a constant value, typically $0.6$ [S1]. Experiments showed that converting the optimized emission $L_e$ into initial albedo values did not perform better than this constant initialization [S1].

4. **Optimize Scattering Albedo:**
   Optimize the scattering volume, keeping $\sigma_t$ fixed or allowing small adjustments, while optimizing primarily for the scattering albedo $\alpha$ [S1]. The albedo linearly relates to pixel color and is not affected by the opposing gradients in occlusion terms that govern the extinction coefficient, making it easy to recover [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def emissive_volume_bootstrap(reference_images, cameras, grid_shape):
    # Step 1: Optimize Emissive Volume
    sigma_t = np.ones(grid_shape) * 0.1  # Initial extinction [G]
    L_e = np.zeros((*grid_shape, 3))     # Initial emission [G]

    for iteration in range(1000):        # Optimization loop [G]
        rendered = []
        for cam in cameras:
            # Render ray with path depth 1 (emission + absorption only) [G]
            color = np.zeros(3)
            transmittance = 1.0
            for t in np.linspace(0, cam.max_dist, 64):
                idx = cam.sample(t)
                sigma = sigma_t[idx]
                color += transmittance * sigma * L_e[idx]
                transmittance *= np.exp(-sigma * cam.step_size)
            rendered.append(color)
        rendered = np.array(rendered)

        # Standard gradient descent update [G]
        loss = np.mean((rendered - reference_images) ** 2)
        grad_sigma, grad_L_e = compute_gradients(loss, rendered, reference_images, cameras)
        sigma_t -= 0.01 * grad_sigma
        L_e -= 0.01 * grad_L_e

    # Step 2: Initialize Scattering Volume
    alpha = np.full(grid_shape, 0.6)     # Constant albedo initialization [S1]
    return sigma_t, alpha

def compute_gradients(loss, rendered, reference_images, cameras):
    # Standard backpropagation through the differentiable renderer [G]
    # Returns d_loss/d_sigma_t and d_loss/d_L_e
    pass
```

**Edge Cases and Pitfalls:**
- **Local Minima:** Direct optimization of scattering parameters can get stuck in local minima where the loss landscape is complex due to opposing gradients in occlusion terms [S1]. This method mitigates that by separating density and albedo optimization [S1].
- **Albedo Initialization:** Converting optimized emission $L_e$ into initial albedo values does not perform better than initializing albedo from a constant value (e.g., $0.6$) [S1].
- **Dense Objects:** The method is particularly helpful for inverse rendering of dense objects, resulting in increased sharpness and reconstruction accuracy [S1].

## Operating characteristics
- **Time Complexity:** The first stage (emissive optimization) converges faster in terms of iteration count and runtime because the maximum path depth is one and variance is minimal [S1]. The second stage (scattering optimization) benefits from a good initialization, leading to rapid convergence [S1].
- **Strengths:** Overcomes local minima in the loss landscape; provides interpretable $\sigma_t$ values; easily implemented as a special case of scattering volume optimization; significantly improves sharpness and reconstruction accuracy for dense objects [S1].
- **When to Use:** When optimizing scattering volumes for participating media, especially dense objects, and when direct optimization leads to local minima or poor convergence [S1].

## Background
The method was introduced by Merlin Nimier-David, Thomas Müller, Alexander Keller, and Wenzel Jakob in 2022 in the paper "Unbiased Inverse Volume Rendering with Differential Trackers" [S1]. It addresses the issue of local minima in inverse rendering of scattering media, which was observed during the development of unbiased inverse volume rendering techniques [S1]. The approach leverages the convergence properties of emissive volumes, similar to voxel-based radiance fields, to bootstrap the optimization of physical scattering parameters [S1].

## Sources
[S1] Unbiased inverse volume rendering with differential trackers, https://doi.org/10.1145/3528223.3530073, fetched 2026-11-01
