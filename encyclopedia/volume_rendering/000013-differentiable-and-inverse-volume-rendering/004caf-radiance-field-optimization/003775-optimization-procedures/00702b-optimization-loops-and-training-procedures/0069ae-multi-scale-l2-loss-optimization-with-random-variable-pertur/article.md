# Multi-scale L2 Loss Optimization with Random Variable Perturbation

Also called: Multi-scale L2 Loss Optimization, Optimization, Ours, Pyramid L2 Loss, Resolution Alternating Loss

## Overview
This method optimizes shader parameters to match a rendering output to target images by minimizing a multi-scale L2 loss [S1]. It addresses the problem of local minima in differentiable rendering, particularly for complex scenes with discontinuities or interlocking geometry, by alternating resolution scales and perturbing parameters with random variables [S1]. Unlike methods requiring fixed Z-ordering (e.g., DVG), it allows parametric Z-ordering to be optimized automatically [S1].

## How it works
**Inputs:**
*   Target image $I_{\text{target}}$ (RGB) [S1].
*   Shader parameters $\theta$ including Dirac parameters for geometry/color and ray-marching dependent parameters [S1].

**Outputs:**
*   Optimized parameters $\theta^*$ [S1].
*   Pruned GLSL shader code [S1].

**Data Structures:**
*   **Pyramid:** A list of resolutions $[R_0, R_1, \dots, R_k]$ where $R_0$ is the lowest resolution and $R_k = (H, W)$ is the target resolution [S1].
*   **Random Variables:** For each Dirac parameter $p_i$ not dependent on ray marching, a scale parameter $s_i$ is introduced [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_shader(target_image, shader_params, pyramid_resolutions, num_restarts=100, iterations_per_restart=2000, alternation_cycles=5):
    best_params = None
    best_loss = float('inf')
    
    for restart in range(num_restarts):
        params = initialize_random(shader_params)
        
        for t in range(iterations_per_restart):
            # Determine resolution level based on alternation cycle
            cycle_length = iterations_per_restart // alternation_cycles
            cycle_step = t % cycle_length
            resolution_idx = min(cycle_step, len(pyramid_resolutions) - 1)
            current_res = pyramid_resolutions[resolution_idx]
            
            # Apply random perturbation to Dirac parameters
            perturbed_params = apply_random_perturbation(params)
            
            # Render at current resolution
            rendered_image = render(perturbed_params, current_res)
            
            # Compute multi-scale loss: sum of L2 from R_0 up to current_res
            loss = 0.0
            for r in pyramid_resolutions[:resolution_idx + 1]:
                loss += l2_loss(rendered_image, downsample(target_image, r))
            
            # Backward pass and parameter update
            gradients = compute_gradients(loss, perturbed_params)
            params = optimizer_step(params, gradients)
            
            # Track best result
            if loss < best_loss:
                best_loss = loss
                best_params = params
                
    return post_optimization_pruning(best_params)

def apply_random_perturbation(params):
    perturbed = params.copy()
    for p_i in params.dirac_parameters:
        if not p_i.depends_on_ray_marching:
            epsilon = uniform_sample(-p_i.scale, p_i.scale)
            perturbed[p_i] = p_i + epsilon
    return perturbed
```

**Formulas:**
*   **Multi-scale L2 Loss:**
    $$ \mathcal{L}_k = \sum_{j=0}^{k} \| I_{\text{render}}(R_j) - I_{\text{target}}(R_j) \|_2^2 $$
    Where $I(r)$ denotes the image rendered or sampled at resolution $r$ [S1]. The loss alternates between single-resolution L2 and the sum of L2s up to resolution $R$ [S1].
*   **Random Variable Perturbation:**
    $$ p_i' = p_i + \epsilon_i, \quad \epsilon_i \sim \mathcal{U}(-s_i, s_i) $$
    Where $p_i$ is a Dirac parameter not dependent on ray marching, and $s_i$ is its optimized scale [S1].

**Parameters:**
*   Number of restarts: 100 [S1].
*   Iterations per restart: 2000 [S1].
*   Loss alternation repetitions: 5 times per restart [S1].
*   Random variable scales: Optimized during training; converge close to zero upon convergence [S1].

**Edge Cases and Pitfalls:**
*   **Local Minima:** Avoided by adding random variables to Dirac parameters and using multi-scale loss alternation [S1].
*   **Flat Landscape:** In scenes with black and white targets (e.g., Celtic Knot), gradients are noisy and sparse due to reliance on discontinuities [S1]. Random variables alleviate this by generating a fuzzy rendering that increases pixels with differently branched neighbors, allowing more frequent sampling of discontinuities [S1].
*   **Unused Primitives:** Extra primitives (e.g., rings pushed outside the image) are removed post-optimization via `EliminateIfUnused()` to clean up the final shader [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of restarts (100), iterations per restart (2000), and loss alternation cycles (5) [S1].
*   **Measured Performance:**
    *   **Olympic Rings (10 rings):** Median success time 1.4s, Expected time to success 5.0s [S1].
    *   **Olympic Rings (5 rings):** Median success time 0.5x that of 10 rings, Expected time to success 1.6x that of 10 rings [S1].
    *   **Celtic Knot:** Median 2.3s, Expected 17.3s [S1].
    *   **SIGGRAPH Logo:** Median 2.6s, Expected 6.1s [S1].
    *   **TF RayMarch:** Median 0.7s, Expected 40.3s [S1].
    *   **TF RayCast:** Median 4.3s, Expected 13.9s [S1].
*   **Baseline Comparison:** FD*, SPSA*, and Ours without random variables fail to converge on Celtic Knot and TF RayMarch tasks [S1]. FD* succeeds on TF RayCast (Median 31.4s, Expected 2187.8s) [S1]. SPSA* never succeeds on Celtic Knot, TF RayMarch, or TF RayCast [S1].
*   **Scaling:** Simpler shaders (e.g., 5 rings vs 10 rings) have faster runtime but converge less often [S1].
*   **Strengths:** Outperforms baselines by an order of magnitude; handles complex interlocking geometry and parametric Z-ordering; robust to flat optimization landscapes via random perturbation [S1].
*   **Limitations:** Experimental protocol uses 100 random restarts per task [S1]. Post-optimization pruning via `EliminateIfUnused()` is required to remove extra primitives from the final GLSL output [S1].

## Background
*   **Origin:** Proposed in "A δ" [S1].
*   **History:** Developed to optimize shader parameters for matching target images, addressing limitations of manual animation and control in pipelines with hundreds or thousands of parameters [S1].
*   **Usage:** Used for optimizing shader parameters in differentiable rendering, particularly for complex scenes like Celtic Knots and Olympic Rings, with output to GLSL for interactive editing [S1].

## Sources
[S1] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
