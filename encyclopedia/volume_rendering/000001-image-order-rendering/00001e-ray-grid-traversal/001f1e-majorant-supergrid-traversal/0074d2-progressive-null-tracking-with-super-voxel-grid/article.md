# Progressive Null-Tracking with Super-Voxel Grid

Also called: progressive medium clamping, spatially varying bounding extinctions

## Overview
Progressive Null-Tracking with Super-Voxel Grid is a technique to make null-tracking methods resilient to non-bounding extinctions by progressively estimating and updating spatially varying bounding extinctions ($\mu_t$) on a coarse grid during rendering [S1]. It builds on [Majorant Supergrid Traversal](1967-majorant-supergrid-traversal.md) by allowing the bounding extinction to adapt to local density variations rather than relying on a single global worst-case bound [S1]. Unlike progressive photon mapping or many-light methods, which introduce bias in every iteration (e.g., from blurring or loss of short-range transport), this approach's individual passes become unbiased once a bounding extinction is reached [S1].

## How it works
**Inputs and Outputs:**
- Input: A ray $(o, \omega)$, a sampled distance $t$, the current pass index $k$, the current bounding extinction $\mu_t^{(k)}$, and a small constant $\epsilon$ [S1].
- Output: A clamped real extinction $\mu_r^+$, a clamped null density $\mu_n^+$, and an updated bounding extinction $\mu_t^{(k+1)}$ for the next pass [S1].

**Data Structures:**
- **Super-Voxel Grid:** A 3D grid of resolution $80^3$ fitting the medium extents [S1].
- **Grid Cell Layout:** Each cell stores a single floating-point value representing the estimated bounding extinction $\mu_t$ for the portion of the medium it spans [S1].
- **Initialization:** $\mu_t^{(1)} = 0.01$ for all super-voxels to simulate a near-worst-case scenario for prior methods [S1].

**Numbered Steps:**
1. **Initialization:** Set the bounding extinction for all super-voxels in the grid to $\mu_t^{(1)} = 0.01$ [S1].
2. **Rendering Pass $k$:** Render the scene using the current bounding extinction grid $\mu_t^{(k)}$ as the majorant for null-tracking [S1].
3. **Density Evaluation & Clamping:** For each ray interaction, evaluate the real extinction $\mu_r(x)$ at the sampled point and clamp it to avoid negative null densities: $\mu_r^+(x) = \min(\mu_r(x), \mu_t^{(k)})$ [S1].
4. **Update Bounding Extinction:** Independently for each super-voxel, update the total extinction $\mu_t^{(k+1)}$ for the next pass based on density evaluations along rays passing through that voxel in pass $k$: $\mu_t^{(k+1)} = \max_{\forall x^{(k)}} (\mu_t^{(k)}, \mu_r(x^{(k)}) + \epsilon)$ [S1].
5. **Multithreading:** Separate threads write updated bounding extinctions into the super-voxel grid independently with no synchronization [S1].
6. **Progressive Averaging:** After $n$ passes, form the final estimate by averaging the rendered images: $\langle I \rangle = \frac{1}{n} \sum_{k=1}^n \langle I(\mu_t^{(k)}) \rangle$ [S1].

**Formulas:**
- Clamped real extinction: $\mu_r^+(x) = \min(\mu_r(x), \mu_t)$ [S1].
- Clamped null density: $\mu_n^+(x) = \mu_t - \mu_r^+(x)$, which is always non-negative [S1].
- Progressive estimator: $\langle I \rangle = \frac{1}{n} \sum_{k=1}^n \langle I(\mu_t^{(k)}) \rangle$ [S1].
- Consistency: $I = \lim_{n \rightarrow \infty} \frac{1}{n} \sum_{k=1}^n \langle I(\mu_t^{(k)}) \rangle$ [S1].
- Adaptive update: $\mu_t^{(k+1)} = \max_{\forall x^{(k)}} (\mu_t^{(k)}, \mu_r(x^{(k)}) + \epsilon)$ [S1].

**Parameters:**
- Grid Resolution: $80^3$ super-voxels covering the medium extents [S1].
- Initial Extinction: $\mu_t^{(1)} = 0.01$ for all super-voxels [S1].
- $\epsilon$: A small user-defined constant added to the real density to guarantee a bounding extinction is found in finite time [S1].

**Edge Cases and Pitfalls:**
- **Bias-Variance Trade-off:** Clamping $\mu_r(x)$ results in a biased estimate of the wrong answer, trading variance for bias [S1].
- **Naive Linear Increase:** A naive linear increase $\mu_t^{(k+1)} = c\mu_t^{(k)}$ for $c > 1$ is impractical because rendering cost increases as $\mu_t^{(k)}$ increases [S1].
- **Race Conditions:** The naive multithreading scheme is resilient to race conditions, but intermediate states are non-deterministic [S1].
- **Convergence:** The method relies on the bounding extinction eventually reaching a value that bounds the actual extinction [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_density(mu_t_k, point, epsilon):
    # [G] Standard procedural or texture-based density evaluation
    mu_r = evaluate_real_extinction(point)
    # Clamp real extinction to prevent negative null density
    mu_r_plus = min(mu_r, mu_t_k)
    # Update total extinction for the next pass
    mu_t_k_plus_1 = max(mu_t_k, mu_r + epsilon)
    return mu_r_plus, mu_t_k_plus_1

def progressive_null_tracking(max_passes, epsilon, grid_resolution=80):
    # Initialize super-voxel grid with near-worst-case initial extinction
    num_voxels = grid_resolution ** 3
    mu_t = [0.01] * num_voxels  # [S1]
    rendered_images = []

    for k in range(1, max_passes + 1):
        # Render one pass using null-tracking with mu_t as the majorant
        # [G] Standard ray traversal and null-scattering sampling omitted
        image_k = render_pass(mu_t)
        rendered_images.append(image_k)

        # Update super-voxel grid based on density evaluations from pass k
        # [S1] Threads update independently without synchronization
        voxel_max_r = [0.0] * num_voxels
        # [G] During ray traversal, the renderer records the real extinction mu_r
        # and the super-voxel index for each density evaluation.
        for i in range(num_voxels):
            if voxel_max_r[i] > 0.0:
                mu_t[i] = max(mu_t[i], voxel_max_r[i] + epsilon)

    # Progressive estimator: average of all pass images
    final_image = sum(rendered_images) / len(rendered_images)
    return final_image
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** $O(N^3)$ for the super-voxel grid, where $N=80$ [S1].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Resilient to non-bounding extinctions; individual passes become unbiased once a bounding extinction is reached; robust to race conditions in multithreading [S1].
- **Limitations:** Intermediate states are non-deterministic with naive multithreading; requires multiple rendering passes to converge; clamping trades variance for bias [S1].
- **When to Use:** When the medium has significant spatial variation in extinction and a global bounding extinction is inefficient [S1].
- **When Not to Use:** When deterministic intermediate behavior is required without sophisticated synchronization [S1].

## Background
- **Origin:** The technique was introduced by Zackary Misso, Yining Karl Li, Brent Burley, Daniel Teece, and Wojciech Jarosz in SIGGRAPH '23 (2023) [S1].
- **History and Development:** Developed to handle non-bounding extinctions in production renderers without the startup cost, memory overhead, or fidelity reduction of voxel baking [S1]. It provides a generalized framework for null-scattering techniques that previously struggled with negative null coefficients [S1].
- **Usage:** Prototyped in PBRT for testing and comparison, with plans to incorporate it into production renderers [S1].

## Sources
[S1] Progressive null-tracking for volumetric rendering, https://www.yiningkarlli.com/projects/progressivenulltracking/progressivenulltracking.pdf, fetched 2026-10-29
