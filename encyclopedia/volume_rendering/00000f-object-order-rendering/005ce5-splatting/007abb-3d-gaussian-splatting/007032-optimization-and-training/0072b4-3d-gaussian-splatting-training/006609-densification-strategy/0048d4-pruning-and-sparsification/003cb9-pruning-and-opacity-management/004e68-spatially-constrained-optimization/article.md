# Spatially Constrained Optimization

Also called: Opacity Loss with Re-initialization

## Overview
Spatially Constrained Optimization is a post-processing constraint workflow that applies an opacity loss to force full opacity rendering of target objects, followed by the re-initialization of boundary primitives to clean up artifacts [S1, unofficial]. It solves the problem of incomplete coverage and low-opacity artifacts at object boundaries that persist when using opacity loss alone [S1, unofficial]. It sets itself apart from standard pruning methods by re-initializing transparent primitives rather than removing them, thereby maintaining primitive count and aiding coverage in complex regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of optimized primitives $\Theta$, a target image $I^{\text{target}}$, and a target alpha mask $I_\alpha^{\text{target}}$ [S1, unofficial].
*   **Output:** A refined set of primitives where boundary artifacts are removed via re-initialization, and background primitives are suppressed [S1, unofficial].

**Data Structures:**
*   **Primitives:** Each primitive $i$ has an opacity value $\sigma(\nu_i)$ derived from its parameters $\nu_i$ [S1, unofficial].
*   **Buffers:** Standard rendering buffers for $I$ (rendered image) and $T_N$ (transmittance) are required to compute $I_\alpha = 1 - T_N$ [S1, unofficial].

**Parameters:**
*   **Prune threshold:** Threshold for opacity below which primitives are re-initialized. Typical value: $0.3$ [S1, unofficial].
*   **Prune iterations:** Frequency of re-initialization. Typical value: every $50$ iterations [S1, unofficial].
*   **$\lambda_\alpha$:** Weight for the alpha loss term [S1, unofficial].

**Steps:**
1.  **Compute Loss:** Calculate the spatially constrained loss $\mathcal{L}$ using the rendered image $I$, target image $I^{\text{target}}$, rendered alpha $I_\alpha$, and target alpha $I_\alpha^{\text{target}}$ [S1, unofficial].
2.  **Optimize:** Update primitive parameters $\Theta$ to minimize $\mathcal{L}$ [S1, unofficial].
3.  **Identify Boundary Primitives:** Check the opacity $\sigma(\nu_i)$ of each primitive $i$. If $\sigma(\nu_i) < \text{prune threshold}$, mark the primitive for re-initialization [S1, unofficial].
4.  **Re-initialize:** Instead of removing the marked primitives, re-initialize them randomly using the Structure-aware initialization method [S1, unofficial].
5.  **Repeat:** Execute steps 1–4 every `prune iterations` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Destabilization:** Re-initialization is excluded during an initial warmup period and final iterations to prevent destabilization of the optimization [S1, unofficial].
*   **Boundary Artifacts:** Using opacity loss alone leaves low-opacity primitives on boundaries; adding re-initialization produces the best qualitative results [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spatially_constrained_optimization(primitives, target_image, target_alpha,
                                     prune_threshold=0.3, prune_interval=50,
                                     warmup_iters=0, total_iters=1000, lr=0.01, lambda_alpha=1.0):
    """
    Optimizes primitives with spatial constraints and re-initialization.
    primitives: List of primitive objects with attributes .params, .render(), .opacity()
    target_image: Array of target RGB image
    target_alpha: Array of target alpha mask
    """
    for i in range(total_iters):
        # 1. Forward pass: compute rendered image I and transmittance T_N
        I, T_N = forward_pass(primitives)
        I_alpha = 1.0 - T_N  # Alpha from Eq. (4) [S1, unofficial]

        # 2. Compute Loss
        fg_mask = [1.0 if a > 0 else 0.0 for a in target_alpha]
        loss_rgb = sum((fg_mask[k] * (I[k] - target_image[k])) ** 2 for k in range(len(I)))
        loss_alpha = sum((I_alpha[k] - target_alpha[k]) ** 2 for k in range(len(I_alpha)))
        loss = loss_rgb + lambda_alpha * loss_alpha

        # 3. Backpropagate and update parameters
        grad = compute_gradients(loss, primitives)
        for p in primitives:
            p.params = [p.params[j] - lr * grad[j] for j in range(len(p.params))]

        # 4. Periodic Re-initialization
        if i > warmup_iters and i < total_iters - 100:
            if i % prune_interval == 0:
                for prim in primitives:
                    if prim.opacity() < prune_threshold:
                        # Re-initialize randomly instead of pruning [S1, unofficial]
                        prim.params = [random.uniform(0, 1) for _ in prim.params]

def forward_pass(prims):
    # Standard differentiable rasterization returning RGB image I and transmittance T_N
    return standard_rasterize(prims), compute_transmittance(prims)

def compute_gradients(loss, prims):
    # Standard automatic differentiation step
    return autograd(loss, prims)
```

## Subtopics

### Structure-aware Re-initialization
A mechanism to handle transparent primitives in spatially constrained rendering by re-initializing them randomly instead of pruning them, to prevent destabilization and ensure coverage [S1, unofficial]. It differs from standard pruning (e.g., [34]) by re-initializing transparent primitives rather than removing them, maintaining the primitive count and potentially aiding coverage in complex regions [S1, unofficial]. It uses a prune threshold of $0.3$ and executes every $50$ iterations [S1, unofficial].

### Foreground-only Rendering
A method to render only foreground by optimizing primitive opacity to match target alpha, enabling applications like appearance editing [S1, unofficial]. It uses a specific loss function $\mathcal{L} = \| (I_{\alpha}^{target} > 0) \odot (I - I^{target}) \|_2^2 + \lambda_{\alpha} \| I_{\alpha} - I_{\alpha}^{target} \|_2^2$ where $I_{\alpha} = 1 - T_N$ [S1, unofficial]. It re-initializes transparent primitives instead of pruning them for further applications [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method adds a periodic re-initialization step every `prune iterations` (e.g., 50 iterations) [S1, unofficial]. The re-initialization involves random sampling and parameter reset, which is lightweight compared to the forward/backward pass [S1, unofficial].
*   **Memory Complexity:** No additional significant memory overhead compared to standard optimization, as primitives are reused rather than allocated/deallocated [S1, unofficial].
*   **Performance:** On an RTX 3090, the custom CUDA implementation reports forward/backward runtimes and VRAM usage consistent with the base renderer, with the constraint adding negligible overhead [S1, unofficial].
*   **Strengths:** Produces the best qualitative results by cleaning up boundary artifacts that opacity loss alone leaves [S1, unofficial]. Enables foreground-only rendering for downstream applications [S1, unofficial].
*   **Limitations:** Requires careful tuning of warmup and final iteration exclusions to avoid destabilization [S1, unofficial].
*   **When to use:** When full opacity rendering of foreground objects is required and boundary artifacts are present [G].
*   **When not to use:** When background transparency is desired or when computational budget is extremely tight and periodic re-initialization overhead is unacceptable [G].

## Background
Originated in the DiffBMP paper (2026) as a modification of triangle mesh rendering work [52] [S1, unofficial]. It was developed to support downstream applications such as appearance editing by enabling foreground-only rendering [S1, unofficial]. The method combines opacity loss with a re-initialization mechanism to address the issue of low-opacity primitives remaining on object boundaries [S1, unofficial].

## Sources
[S1] DiffBMP: Differentiable Rendering with Bitmap Primitives, https://doi.org/10.48550/arXiv.2602.22625, fetched 2026-10-27 (unofficial)
