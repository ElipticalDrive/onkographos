# Inverse Rendering for Tomographic Volumetric Additive Manufacturing (TVAM)
Also called: Inverse renderer, Monte Carlo inverse rendering, Physically-Based Inverse Rendering for TVAM

## Overview
Inverse Rendering for Tomographic Volumetric Additive Manufacturing (TVAM) is a method that combines a differentiable radiative transfer model with a gradient-based optimizer to recover illumination patterns for 3D printing in scattering resins [S1]. It treats the output as a volume (voxel grid) rather than a 2D image, optimizing exposure patterns by incorporating scattering and extinction directly in a physical forward model [S1]. Unlike deconvolution [Madrid-Wolff et al. 2022], this method does not require additional data capture before running optimization and does not require tuning step size or initialization when target objects or medium properties change [S1]. It differs from its siblings, such as [Inverse Rendering with Differential Trackers](15034-inverse-rendering-with-differential-trackers.md), by specifically targeting the fabrication constraints of TVAM, enabling the use of specialized objective functions like [Thresholded Loss for TVAM Optimization](24268-thresholded-loss-for-tvam-optimization.md) to enforce precise polymerization boundaries [S1].

## How it works
**Inputs:**
*   Target 3D geometry (represented as a signed distance field or voxel grid defining the desired object) [S1].
*   Medium optical properties: absorption coefficients for photoinitiator ($\mu_{a,\text{PI}}$), resin ($\mu_{a,\text{R}}$), and scattering particles ($\mu_{a,\text{S}}$); scattering coefficient for particles ($\mu_{s,\text{S}}$); and scattering albedo ($\alpha$) [S1].

**Outputs:**
*   Optimized illumination pattern (exposure map) projected onto the resin vat to achieve the target geometry [S1].

**Data Structures:**
*   **Voxel Grid:** Stores the optimization variable (illumination intensity/dose) for each voxel in the print volume [S1].
*   **Medium Properties:** Scalars or tensors defining $\mu_{a,\text{PI}}$, $\mu_{a,\text{R}}$, $\mu_{a,\text{S}}$, $\mu_{s,\text{S}}$, and $\alpha$ [S1].

**Method Steps:**
1.  **Characterize the Medium:** Measure the absorbance of the resin with photoinitiator ($\mu_{a,\text{PI}} + \mu_{a,\text{R}}$) and with scattering particles added [S1]. Compute the medium coefficients using Equations 22 and 23 [S1]:
    $$
    \mu_{t,1} = \mu_{a,\text{PI}} + \mu_{a,\text{R}}
    $$
    $$
    \mu_{t,2} = \mu_t = \mu_{a,\text{PI}} + \mu_{a,\text{R}} + \mu_{a,\text{S}} + \mu_{s,\text{S}}
    $$
    If the albedo $\alpha$ of the scattering particle is known, derive the total extinction $\mu_t$ and absorption $\mu_a$ for the full medium [S1]:
    $$
    \mu_t = \mu_{t,1}
    $$
    $$
    \mu_a = \mu_{t,1} + \mu_{t,2}(1 - \alpha)
    $$
2.  **Initialize Optimization:** Initialize the illumination pattern variable $I$ (e.g., to zero or a uniform guess) [G]. No specific initialization tuning is required compared to deconvolution methods [S1].
3.  **Forward Pass (Differentiable Rendering):** Use a differentiable path tracer to simulate the light transport through the resin volume defined by the current illumination pattern $I$ and the characterized medium properties [S1]. The renderer computes the accumulated dose $D$ at each voxel [S1]. This step accounts for direct and multiple scattering events [S1]. The implementation relies on storing intermediate calculation steps for gradient computation, which incurs high memory costs [S1].
4.  **Loss Computation:** Compute the loss between the simulated dose $D$ and the target polymerization threshold [S1]. While $L_2$ loss is possible, the method supports arbitrary objective functions, such as the [Thresholded Loss for TVAM Optimization](24268-thresholded-loss-for-tvam-optimization.md) which penalizes under-polymerization within the target and over-polymerization outside [S1].
5.  **Backpropagation:** Compute the gradient of the loss with respect to the illumination pattern $I$ using the stored intermediate values from the forward pass [S1]. Update $I$ using a gradient-based optimizer (e.g., Adam or L-BFGS) [S1].
6.  **Iterate:** Repeat steps 3-5 until convergence or a maximum number of iterations is reached [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_tvam(target_geometry, medium_properties, optimizer, num_iterations):
    # 1. Characterize medium coefficients
    mu_t1 = medium_properties.mu_a_PI + medium_properties.mu_a_R
    mu_t2 = medium_properties.mu_a_PI + medium_properties.mu_a_R + \
            medium_properties.mu_a_S + medium_properties.mu_s_S
    
    mu_t = mu_t1
    mu_a = mu_t1 + mu_t2 * (1 - medium_properties.alpha)
    
    # 2. Initialize illumination pattern (voxel grid)
    # [G] Initialize to zeros or a small uniform value to avoid NaNs in early steps
    illumination_pattern = [0.0] * len(target_geometry)
    
    for iteration in range(num_iterations):
        # 3. Forward pass: Differentiable rendering
        # [G] The sources state this step uses a differentiable path tracer to simulate 
        # light transport through the resin volume, accounting for direct and multiple 
        # scattering events. Intermediate calculation steps are stored for gradient 
        # computation, leading to high memory costs [S1].
        dose_distribution = differentiable_forward_model(illumination_pattern, mu_t, mu_a, target_geometry)
        
        # 4. Loss computation
        # [G] Compute loss between simulated dose and target polymerization threshold.
        # The method supports arbitrary objective functions, such as thresholded loss [S1].
        loss = compute_thresholded_loss(dose_distribution, target_geometry)
        
        # 5. Backpropagation
        # [G] Compute gradient of the loss with respect to the illumination pattern 
        # using the stored intermediate values from the forward pass [S1].
        gradients = compute_gradients(loss, illumination_pattern)
        
        # 6. Update illumination pattern
        illumination_pattern = optimizer_step(illumination_pattern, gradients, optimizer)
        
    return illumination_pattern

# Helper definitions to ensure self-contained pseudocode
def differentiable_forward_model(pattern, mu_t, mu_a, geometry):
    # [G] Implements the differentiable path tracer from the parent article.
    # It simulates light transport through the resin volume, accounting for
    # direct and multiple scattering events, and returns the accumulated dose D.
    # Intermediate values are stored for gradient computation [S1].
    return simulate_radiative_transfer(pattern, mu_t, mu_a, geometry)

def compute_thresholded_loss(dose, geometry):
    # [G] Computes the thresholded loss that penalizes under-polymerization 
    # within the target and over-polymerization outside [S1].
    return evaluate_thresholded_loss(dose, geometry)

def compute_gradients(loss, pattern):
    # [G] Computes the gradient of the loss w.r.t. the pattern using stored 
    # intermediates from the forward pass [S1].
    return calculate_gradient(loss, pattern)

def optimizer_step(pattern, gradients, optimizer):
    # [G] Applies a gradient-based update (e.g., Adam or L-BFGS) [S1].
    return apply_optimizer_update(pattern, gradients, optimizer)
```

**Parameters:**
*   **Optimizer:** Gradient-based (e.g., Adam). No specific step size tuning is required when changing objects or media, unlike deconvolution [S1].
*   **Loss Function:** Thresholded Loss is recommended for high-fidelity prints [S1]. $L_2$ loss is also supported but yields narrower process windows [S1].

**Edge Cases and Pitfalls:**
*   **High Extinction:** If extinction is too high, the power required to reach the center of the vial causes the edge to polymerize first, leading to print failure [S1].
*   **Storage Costs:** Gradient computation requires access to intermediate steps, leading to prohibitive storage costs [S1].
*   **Deconvolution Failure:** In the absence of an index-matching bath, deconvolution may underperform naive baselines for certain scattering coefficients ($\mu_s$) because lack of uniformity in projected absorption polymerizes regions away from the object [S1].
*   **Diffusion Model Errors:** Diffusion-based models produce severe errors when their assumptions are not satisfied and should be avoided [S1].

## Subtopics

### [Thresholded Loss for TVAM Optimization](24268-thresholded-loss-for-tvam-optimization.md)
A loss function that enforces precise polymerization boundaries by penalizing under-polymerization within the target and over-polymerization outside, creating a sharper separation in the absorbed energy histogram compared to standard $L_2$ penalties.

## Operating characteristics
*   **Time Complexity:** Optimizing with this method is one order of magnitude slower than deconvolution, which is itself an order of magnitude slower than an individual print [S1].
*   **Memory Complexity:** High, due to the need to store intermediate calculation steps for gradient computation in the physically-based inverse rendering pipeline [S1].
*   **Performance:** The method achieves higher IoU and a wider process window when using thresholded loss compared to deconvolution or $L_2$ optimization [S1]. It remains stable as scattering increases, whereas naive baselines degrade quickly [S1].
*   **Strengths:** Does not require additional data capture before optimization; no need to tune step size or initialization when target objects or medium properties change; supports arbitrary objective functions [S1].
*   **Limitations:** High computational cost; sensitive to high extinction values where printing becomes impossible [S1].
*   **When to Use:** When high-fidelity prints in scattering resins are required, and setup time/post-processing savings outweigh the optimization time. Particularly useful when medium properties change frequently, as no re-capture is needed [S1].
*   **When Not to Use:** When computational resources are severely limited, or when the medium has extremely high extinction that prevents center polymerization [S1].

## Background
The method builds upon the work of Madrid-Wolff et al. [2022] (deconvolution) and Wechsler et al. [2024] (thresholded loss) [S1]. It addresses the limitations of diffusion-based models, which have largely been abandoned due to severe errors when assumptions are not satisfied [S1]. The approach leverages physically-based differentiable rendering, a technique applied in various fabrication fields, to handle the multiple scattering process inside the resin volume that blurs printed colors [S1]. It is implemented using Mitsuba 3 to reproduce capture setups and render images for a given medium during optimization [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
