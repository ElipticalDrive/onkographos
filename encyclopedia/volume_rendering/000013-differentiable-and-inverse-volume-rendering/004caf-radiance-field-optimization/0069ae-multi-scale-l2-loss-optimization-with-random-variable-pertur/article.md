# Multi-scale L2 Loss Optimization with Random Variable Perturbation

Also called: Multi-scale L2 Loss Optimization, Optimization, Ours, Pyramid L2 Loss, Resolution Alternating Loss

## Overview
Builds on [Optimization Procedures](7150-optimization-procedures.md) for shared mechanisms. This method optimizes shader parameters to match a rendering output to target images by minimizing a multi-scale L2 loss [S1]. It solves the problem of local minima in differentiable rendering, particularly for complex shapes with discontinuities (e.g., interlocking rings or black-and-white patterns) where gradient signals are sparse or noisy [S1]. It sets itself apart from standard gradient descent by combining a resolution-pyramid loss alternation with the addition of optimized random perturbations to Dirac parameters, which "fuzzes" the rendering to increase gradient signal density [S1]. Unlike methods requiring fixed Z-ordering (e.g., DVG), it allows for parametric Z-ordering that is optimized automatically [S1].

## How it works
**Inputs:**
*   Target image (RGB, resized from source) [S1].
*   Shader program with parameters (Dirac parameters for geometry/color, excluding those dependent on ray marching for perturbation) [S1].
*   Rendering resolution $R$ [S1].

**Outputs:**
*   Optimized shader parameters [S1].
*   GLSL shader code with unused primitives removed [S1].

**Data Structures:**
*   **Pyramid Levels:** A sequence of resolutions from lowest to rendering resolution $R$ [S1]. Not given in the sources.
*   **Random Variable Scale:** A scalar parameter $\sigma$ associated with each perturbed Dirac parameter, optimized jointly with the shader parameters [S1].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize the optimization process with 100 random restarts [S1].
    *   Each restart runs for 2000 iterations [S1].
    *   Initialize Dirac parameters randomly [G].
    *   Initialize random variable scales $\sigma$ as trainable parameters [G].

2.  **Iterative Optimization (per restart):**
    *   For each iteration $t$ from 1 to 2000:
        *   **Loss Alternation:** Cycle through the pyramid resolutions 5 times within the 2000 iterations [S1]. At each step, compute the loss as either the L2 loss at the lowest resolution, or the sum of L2 losses over the pyramid up to the current resolution $R$ [S1].
        *   **Perturbation:** For every Dirac parameter $p$ that is *not* dependent on ray marching, add a uniformly distributed random variable $\epsilon \sim U(-\sigma, \sigma)$ to $p$ before rendering [S1].
        *   **Rendering:** Render the image using the perturbed parameters [G].
        *   **Loss Calculation:** Compute the L2 loss between the rendered image and the target image at the current resolution level(s) defined by the alternation schedule [S1].
        *   **Backpropagation:** Compute gradients with respect to the shader parameters and the random variable scales $\sigma$ [G].
        *   **Update:** Update parameters using gradient descent [G].
        *   **Scale Convergence:** The scales $\sigma$ are optimized to be close to zero upon convergence [S1].

3.  **Success Criterion:**
    *   A restart is considered to "succeed" if it converges to an error lower than twice the minimum error found in all restarts by the default method (Ours with random variables) [S1].

4.  **Post-Optimization (Dead Code Elimination):**
    *   The compiler outputs the shader program with optimized parameters to a GLSL backend [S1].
    *   During optimization, computations for extra primitives (used to avoid local minima) are emitted within an `EliminateIfUnused()` annotation [S1].
    *   Upon convergence, the compiler progressively removes computation within `EliminateIfUnused()` if it does not increase the optimization error [S1].
    *   This acts as dead code elimination, removing primitives pushed outside the image or occluded by background color [S1].

**Formulas:**
*   **Multi-scale L2 Loss:** $L = \sum_{r \in \mathcal{P}} \frac{1}{N_r} \sum_{i=1}^{N_r} (I_{rendered}^{(r)}(i) - I_{target}^{(r)}(i))^2$, where $\mathcal{P}$ is the set of pyramid resolutions up to $R$, $N_r$ is the pixel count at resolution $r$, and $I$ denotes the rendered and target images [S1].

**Parameters:**
*   **Number of restarts:** 100 [S1].
*   **Iterations per restart:** 2000 [S1].
*   **Loss alternation repetitions:** 5 times per restart [S1].
*   **Random Variable Distribution:** Uniform [S1].
*   **Random Variable Scale:** Optimized; converges close to zero [S1].

**Edge Cases and Pitfalls:**
*   **Local Minima:** The method is specifically designed to avoid local minima, which are common in black-and-white target images (e.g., Celtic Knot) where gradients are sparse and noisy [S1]. Without random variables, the method may fail to converge [S1].
*   **Flat Landscape:** In cases with poor alignment, the optimization landscape can be almost flat except for a small neighborhood around the minimum [S1]. Random variables alleviate this by generating a fuzzy rendering, increasing the number of pixels with differently branched neighbors [S1].
*   **Convergence Verification:** The scales of random variables always converge close to 0, and parameters stay optimal to within 1% of minimum error when initialized at the optimal position [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def optimize_shader(target_image, shader_params, num_restarts=100, iterations_per_restart=2000, num_alternations=5):
    best_error = float('inf')
    best_params = None

    # Pyramid levels from lowest to rendering resolution R [S1]. Not given in the sources.
    pyramid_levels = [(h // 2**i, w // 2**i) for i in range(5, -1, -1) for h, w in [(target_image.shape[:2])]]
    pyramid_levels = [p for p in pyramid_levels if min(p) > 0]

    for restart in range(num_restarts):
        # Initialize Dirac parameters randomly [G]
        params = {k: np.random.uniform(-1.0, 1.0) for k in shader_params}
        # Initialize random variable scales as trainable parameters [G]
        scales = {k: 0.1 for k in shader_params if not is_dependent_on_ray_marching(k)}
        current_error = float('inf')

        for t in range(iterations_per_restart):
            # Loss alternation: cycle through pyramid depths 5 times within 2000 iterations [S1]
            cycle_idx = (t // (iterations_per_restart // num_alternations)) % num_alternations
            levels_to_use = pyramid_levels[:cycle_idx + 1]

            total_loss = 0.0
            for res in levels_to_use:
                perturbed = apply_perturbation(params, scales)
                rendered = render(perturbed, res)
                target_resized = resize(target_image, res)
                total_loss += np.mean((rendered - target_resized) ** 2)

            # Update parameters and scales via gradient descent [G]
            grad_p, grad_s = compute_gradients(total_loss, params, scales)
            params = {k: v - 0.01 * grad_p[k] for k, v in params.items()}
            scales = {k: v - 0.01 * grad_s[k] for k, v in scales.items()}

            if total_loss < current_error:
                current_error = total_loss

        if current_error < 2.0 * best_error:
            best_error = current_error
            best_params = params

    # Post-optimization dead code elimination [S1]
    return eliminate_unused_primitives(best_params)

def is_dependent_on_ray_marching(param_name):
    # Returns True if parameter varies per ray, False for Dirac parameters [G]
    return False

def apply_perturbation(params, scales):
    perturbed = {}
    for name, val in params.items():
        if not is_dependent_on_ray_marching(name):
            perturbed[name] = val + np.random.uniform(-scales[name], scales[name])
        else:
            perturbed[name] = val
    return perturbed

def render(params, resolution):
    # Standard differentiable rasterization step [G]
    return np.zeros(resolution, dtype=np.float32)

def resize(img, resolution):
    # Standard bilinear resize [G]
    return img

def compute_gradients(loss, params, scales):
    # Standard automatic differentiation [G]
    return {}, {}

def eliminate_unused_primitives(params):
    # Compiler removes primitives inside EliminateIfUnused() if they do not increase error [S1]
    return "optimized_glsl_code"
```

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources.

**Measured Performance:**
*   **Olympic Rings (10 rings):** Median success time 1.4s, Expected time to success 5.0s [S1].
*   **Olympic Rings (5 rings):** Median success time is 0.5x that of 10 rings, Expected time to success is 1.6x that of 10 rings [S1].
*   **Celtic Knot:** Ours converges (Median 2.3s, Expected 17.3s), while FD*, SPSA*, and Ours without random variables (O/wo) never succeed (marked with ×) [S1].
*   **SIGGRAPH Logo:** Ours Median 2.6s, Expected 6.1s; FD* Median 34.9s, Expected 86.5s; SPSA* Median 71.4s, Expected 247.8s [S1].
*   **TF RayMarch:** Ours Median 0.7s, Expected 40.3s; FD* and SPSA* never succeed [S1].
*   **TF RayCast:** Ours Median 4.3s, Expected 13.9s; FD* Median 31.4s, Expected 2187.8s; SPSA* never succeeds [S1].

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Significantly faster than baselines (FD*, SPSA*) by an order of magnitude [S1]. Effective for complex shapes with interlocking patterns and black-and-white targets where color hue cues are absent [S1]. Allows parametric Z-ordering optimization [S1].
*   **Limitations:** Requires multiple restarts (100) to ensure convergence [S1]. The method relies on a specific compiler annotation (`EliminateIfUnused()`) for post-processing [S1].

**When to use it and when not:**
*   Use when optimizing shader parameters for target images with complex discontinuities or black-and-white patterns where standard gradient descent fails due to local minima [S1].
*   Do not use if the shader parameters are entirely dependent on ray marching, as random variables are not added to these [S1].

## Background
**Origin:**
*   The method is described in the paper "A δ" [S1].
*   The authors are not explicitly listed in the provided notes, but the paper is cited as [S1] with DOI 10.1145/3528223.3530125.

**History and Development:**
*   The method was developed to address the difficulty of manually animating or controlling appearance in pipelines with hundreds or thousands of parameters lacking semantic meaning [S1].
*   It was tested on various targets including Olympic Rings, Celtic Knot, SIGGRAPH Logo, and TF RayMarch/RayCast [S1].
*   The method was compared against FD* and SPSA* baselines [S1].

**Where it is used:**
*   Used in differentiable rendering pipelines to optimize shader parameters [S1].
*   Outputs GLSL code for interactive editing on platforms such as shadertoy.com [S1].

## Sources
[S1] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
