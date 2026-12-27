# Index-Mapped Gradient Scattering

Also called: Permutation-based Gradient Scattering

## Overview
Index-Mapped Gradient Scattering is a method to scatter gradients from a depth-sorted rendering view back to a canonical parameter buffer using a permutation $\pi$, avoiding data movement and keeping optimizer states aligned [S1, unofficial]. It solves the problem that physically reordering parameter buffers to match the sorted view would incur heavy data movement and risk misaligning optimizer states [S1, unofficial]. The method uses a GPU-computed permutation to scatter gradients directly back to their canonical indices, keeping optimizer moments aligned with their parameters without CPU intervention or redundant memory copies [S1, unofficial].

## How it works
The method operates on the principle that while Gaussians are sorted by depth for correct alpha-compositing during the forward pass, their underlying parameters (position, scale, rotation, SH coefficients, opacity) must remain in a fixed canonical layout for the optimizer [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A permutation array $\pi$ of size $N$ (number of Gaussians), where $\pi(i)$ is the canonical index of the Gaussian at sorted position $i$, and a gradient tensor $g$ of size $N$ containing gradients computed in the sorted order [S1, unofficial].
*   **Output:** Updated canonical parameter gradients $\nabla \theta$ and optimizer states [G].

**Data Structures:**
*   **Permutation Array ($\pi$):** An integer array of size $N$. $\pi[i]$ stores the canonical index of the $i$-th Gaussian in the depth-sorted list [S1, unofficial].
*   **Gradient Buffer ($g$):** A 1D array of size $N$, where $g[i]$ holds the gradient $\frac{\partial L}{\partial \theta_{\text{sorted}(i)}}$ computed during the backward pass [S1, unofficial].
*   **Canonical Gradient Buffer ($\nabla \theta$):** A 1D array of size $N$, aligned with the original parameter layout [S1, unofficial].

**Steps:**
1.  **Sort:** Perform a depth sort on the Gaussians to determine the rendering order and record the permutation $\pi$ such that the Gaussian at sorted index $i$ corresponds to canonical index $\pi(i)$ [S1, unofficial].
2.  **Forward Pass:** Render the image using the sorted Gaussians [S1, unofficial].
3.  **Backward Pass:** Compute gradients $g[i]$ for each Gaussian in the sorted order $i=0 \dots N-1$ [S1, unofficial].
4.  **Scatter:** Apply the permutation to scatter gradients from the sorted buffer $g$ to the canonical buffer $\nabla \theta$ using the update rule [S1, unofficial]:
    $$
    \nabla \theta_{\pi(i)} \mathrel{+}= g_i
    $$
    where $g_i$ is the gradient of the $i$-th sorted element [S1, unofficial].
5.  **Optimize:** Use the canonical gradients $\nabla \theta$ to update parameters and optimizer states [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scatter_gradients(pi, g, grad_canonical, N):
    """
    Scatters gradients from sorted order to canonical order.
    pi: array of size N, pi[i] is the canonical index of the i-th sorted Gaussian
    g: array of size N, gradients in sorted order
    grad_canonical: array of size N, holds accumulated gradients in canonical order
    N: number of Gaussians
    """
    for i in range(N):
        canonical_idx = pi[i]
        grad_canonical[canonical_idx] += g[i]
```

**Edge Cases and Pitfalls:**
*   **Precision:** The accumulation $\nabla \theta_{\pi(i)} \mathrel{+}= g_i$ must be performed with sufficient precision to avoid loss of significance, especially if gradients vary widely in magnitude [G].
*   **Boundary Conditions:** Ensure that $\pi$ is a valid permutation (i.e., contains all indices $0 \dots N-1$ exactly once) [G]. Invalid permutations will lead to missing or duplicated gradient updates [G].
*   **Optimizer Alignment:** The primary benefit is maintaining alignment between gradients and optimizer states (e.g., Adam's first and second moments) [S1, unofficial]. If the permutation is not correctly applied, optimizer states will become misaligned with parameters, leading to incorrect updates [S1, unofficial].

## Subtopics

### Buffered Gradient Accumulation
A CUDA kernel that accumulates splat gradient data from a single training sample into averaged buffers, dividing by the sample count [S2, unofficial]. It uses a grid-stride loop to iterate over splats [S2, unofficial]. For each splat $i$, it accumulates location magnitude to `varLocations`, location components to `avgLocations`, SH coefficients to `avgShs`, scale components to `avgScales`, opacity to `avgOpacities`, and rotation quaternion components to `avgRotations` [S2, unofficial]. The accumulation is divided by `samples` (number of training samples used for averaging) and `shCoeffs` (number of spherical harmonic coefficients per color channel) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Avoids heavy data movement by keeping parameters in canonical layout. Keeps optimizer states aligned without CPU intervention [S1, unofficial].
*   **Limitations:** Not given in the sources. [G]
*   **When to Use:** Not given in the sources. [G]
*   **When Not to Use:** Not given in the sources. [G]

## Background
Index-Mapped Gradient Scattering was introduced in the context of high-fidelity on-device training for 3D Gaussian Splatting [S1, unofficial]. It addresses the inefficiency of physically reordering parameter buffers to match the depth-sorted rendering order, which would incur heavy data movement and risk misaligning optimizer states [S1, unofficial]. The method decouples the sorted view from the canonical layout, using a GPU sort to yield a permutation $\pi$ that maps sorted indices to canonical indices [S1, unofficial].

## Sources
[S1] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
[S2] osreboot/Gaussian-Splatterer, https://github.com/osreboot/Gaussian-Splatterer, fetched 2026-11-03 (unofficial)
