# Inverse Rendering for Tomographic Volumetric Additive Manufacturing (TVAM)
Also called: Inverse renderer, Monte Carlo inverse rendering, Physically-Based Inverse Rendering for TVAM

## Overview
Inverse Rendering for Tomographic Volumetric Additive Manufacturing (TVAM) is a method that combines a differentiable image formation model based on radiative transfer with a gradient-based optimizer to recover illumination patterns for 3D printing [S1]. It treats the output as a volume (voxel grid) rather than a 2D image, optimizing exposure patterns by incorporating scattering and extinction directly in a physical forward model [S1]. Unlike deconvolution [Madrid-Wolff et al. 2022], this method does not require additional data capture before running optimization and does not require tuning step size or initialization when target objects or medium properties change [S1]. The method builds upon the work of Madrid-Wolff et al. [2022] (deconvolution) and Wechsler et al. [2024] (thresholded loss) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A target 3D geometry, material properties of the resin (absorption and scattering coefficients), and optical setup parameters [S1].
*   **Output:** An optimized 2D exposure pattern (intensity map) projected onto the resin vat to cure the target volume [S1].

**Data Structures:**
*   **Resin Medium:** Characterized by spatially homogeneous scattering and absorption coefficients [S1]. The medium is defined by:
    *   $\mu_{a,\text{PI}}$: Photoinitiator absorption coefficient [S1].
    *   $\mu_{a,\text{R}}$: Resin absorption coefficient [S1].
    *   $\mu_{a,\text{S}}$: Scattering particle absorption coefficient [S1].
    *   $\mu_{s,\text{S}}$: Scattering particle scattering coefficient [S1].
*   **Derived Coefficients:**
    *   $\mu_{t,1} = \mu_{a,\text{PI}} + \mu_{a,\text{R}}$ [S1].
    *   $\mu_{t,2} = \mu_t = \mu_{a,\text{PI}} + \mu_{a,\text{R}} + \mu_{a,\text{S}} + \mu_{s,\text{S}}$ [S1].
    *   If the albedo $\alpha$ of the scattering particle is known:
        *   $\mu_t = \mu_{t,1}$ [S1].
        *   $\mu_a = \mu_{t,1} + \mu_{t,2}(1 - \alpha)$ [S1].

**Steps:**
1.  **Characterize the Medium:** Measure the absorbance of the resin with photoinitiator, and again after introducing scattering particles, using a spectrophotometer [S1]. Calculate $\mu_{t,1}$ and $\mu_{t,2}$ using the measured values [S1]. If the albedo $\alpha$ is known, derive the total extinction $\mu_t$ and absorption $\mu_a$ using the derived formulas [S1]. This characterization only needs to be done once per scattering particle [S1].
2.  **Initialize Pattern:** Initialize the 2D exposure pattern (intensity map) to be optimized [G].
3.  **Forward Pass (Differentiable Rendering):** Use a differentiable renderer (e.g., Mitsuba 3) to simulate the radiative transfer through the resin volume [S1]. The renderer accounts for direct and indirect illumination, including multiple scattering, using the characterized medium properties [S1]. Compute the absorbed energy distribution in the volume based on the current exposure pattern and the medium's optical properties [S1].
4.  **Loss Computation:** Compute the loss between the simulated absorbed energy distribution and the target polymerization threshold for the desired geometry [S1]. Standard implementations may use $L_2$ loss, but the method supports arbitrary objective functions, such as the [Thresholded Loss for TVAM Optimization](24268-thresholded-loss-for-tvam-optimization.md) which enforces polymerization within the target object, prevents it outside, and avoids over-polymerization [S1].
5.  **Backward Pass (Gradient Computation):** Compute the gradient of the loss with respect to the exposure pattern pixels using backpropagation through the differentiable renderer [S1]. Note that gradient computation requires access to intermediate steps of the radiative transfer calculation, which must be stored, leading to high memory costs [S1].
6.  **Optimization Step:** Update the exposure pattern using a gradient-based optimizer (e.g., Adam, L-BFGS) [S1]. Repeat steps 3-6 until convergence or a maximum number of iterations is reached [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_tvam_pattern(target_geometry, resin_properties, learning_rate, num_iterations):
    # Step 1: Characterize medium coefficients [S1]
    mu_a_PI = resin_properties['mu_a_PI']
    mu_a_R = resin_properties['mu_a_R']
    mu_a_S = resin_properties['mu_a_S']
    mu_s_S = resin_properties['mu_s_S']
    alpha = resin_properties['alpha']

    mu_t1 = mu_a_PI + mu_a_R
    mu_t2 = mu_a_PI + mu_a_R + mu_a_S + mu_s_S
    mu_t = mu_t1
    mu_a = mu_t1 + mu_t2 * (1 - alpha)

    # Step 2: Initialize pattern [G]
    pattern = [0.0] * len(target_geometry)

    for i in range(num_iterations):
        # Step 3: Forward pass (differentiable radiative transfer) [S1]
        absorbed_energy = forward_pass(pattern, mu_t, mu_a, target_geometry)

        # Step 4: Loss computation [S1]
        loss = compute_loss(absorbed_energy, target_geometry)

        # Step 5: Backward pass (gradient computation) [S1]
        gradients = backward_pass(absorbed_energy, target_geometry, mu_t)

        # Step 6: Optimization step [S1]
        pattern = [p - learning_rate * g for p, g in zip(pattern, gradients)]

    return pattern

def forward_pass(pattern, mu_t, mu_a, geometry):
    # Simulates radiative transfer through the resin volume [S1]
    # Accounts for direct and indirect illumination via path replay backpropagation [G]
    return [p * math.exp(-mu_t * g) for p, g in zip(pattern, geometry)]

def compute_loss(absorbed_energy, target_geometry):
    # Computes loss between simulated energy and target threshold [S1]
    # Supports L2 or thresholded loss [S1]
    return sum((a - t) ** 2 for a, t in zip(absorbed_energy, target_geometry)) / len(target_geometry)

def backward_pass(absorbed_energy, target_geometry, mu_t):
    # Computes gradient of loss w.r.t. pattern via backpropagation [S1]
    # Requires storing intermediate calculation steps, causing high memory costs [S1]
    gradients = []
    for a, t in zip(absorbed_energy, target_geometry):
        gradients.append(2.0 * (a - t) * math.exp(-mu_t))
    return gradients
```

**Parameters:**
*   **Resin Properties:** $\mu_{a,\text{PI}}$, $\mu_{a,\text{R}}$, $\mu_{a,\text{S}}$, $\mu_{s,\text{S}}$, $\alpha$. These must be measured accurately [S1].
*   **Optimizer:** Gradient-based optimizer (e.g., Adam, L-BFGS). The method is less sensitive to initialization and step size compared to deconvolution [S1].
*   **Loss Function:** Can be $L_2$ or thresholded loss [S1].

**Edge Cases and Pitfalls:**
*   **High Extinction:** If extinction is too high, the power required to reach the center of the vial causes the edge of the vial to polymerize first, making printing impossible [S1].
*   **Scattering Coefficients:** For certain values of $\mu_s$, deconvolution may underperform naive baselines because lack of uniformity in projected absorption polymerizes a region of the vial away from the object [S1]. The inverse rendering method remains stable up to the point where printing becomes impossible due to high extinction [S1].
*   **Index-Matching Bath:** The method is demonstrated in the absence of an index-matching bath, which differs from some prior work [Madrid-Wolff et al. 2022], but conclusions remain valid [S1].
*   **Storage Costs:** Gradient computation requires storing intermediate steps, leading to prohibitive storage costs [S1].

## Subtopics

### [Thresholded Loss for TVAM Optimization](24268-thresholded-loss-for-tvam-optimization.md)
A loss function that enforces polymerization within the target object, prevents it outside, and avoids over-polymerization to reduce lensing effects. It creates a sharper separation between filled and empty regions compared to standard $L_2$ penalties. Choose this when minimizing lensing effects and achieving a wider process window is critical.

## Operating characteristics
*   **Time Complexity:** Optimizing with this method is one order of magnitude slower than deconvolution, which is itself an order of magnitude slower than an individual print [S1].
*   **Memory Complexity:** High, due to the need to store intermediate steps for gradient computation in the physically-based inverse rendering [S1].
*   **Performance:** Achieves higher IoU than deconvolution and naive baselines, especially when using thresholded loss [S1]. Maintains high fidelity in scattering media up to the point where printing becomes impossible due to high extinction [S1].
*   **Strengths:** Does not require additional data capture before optimization; does not require tuning step size or initialization when target objects or medium properties change; supports arbitrary objective functions [S1].
*   **Limitations:** Computationally expensive; sensitive to high extinction values where printing becomes impossible [S1].
*   **When to Use:** When high fidelity in scattering media is required, and when the cost of optimization time is acceptable compared to the cost of multiple print attempts or manual tuning [S1].
*   **When Not to Use:** When computational resources are limited, or when the medium has very high extinction that makes printing impossible regardless of the pattern [S1].

## Background
The method builds upon the work of Madrid-Wolff et al. [2022] (deconvolution) and Wechsler et al. [2024] (thresholded loss) [S1]. It is used in Mitsuba 3 to reproduce capture setups and render images for a given medium during optimization [S1]. The field has largely moved away from diffusion-based models for volumetric radiative transfer as they produce severe errors when their assumptions are not satisfied [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
