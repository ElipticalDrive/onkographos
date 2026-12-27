# Inference Ray Compositing

Also called: Composite Rays (Inference), Ray Compositing for Inference, Ray Compositing with Ambient Light (Inference), Volume Rendering Composite (Inference)

## Overview
Inference Ray Compositing is the final stage of the inference rendering pipeline, responsible for synthesizing the final RGB and depth images from the density ($\sigma$) and color ($\mathbf{c}$) samples accumulated along rays during the marching phase [S1, unofficial][S4, unofficial]. It performs standard volume rendering alpha compositing in-place, updating the accumulated weight, depth, and color buffers for each active ray [S4, unofficial]. It is distinguished from its parent, [Inference Ray Marching and Integration](2148-inference-ray-marching-and-integration.md), by its exclusive focus on the integration step and its support for specialized variants including ambient lighting and uncertainty estimation [S2, unofficial].

## How it works
The method operates on a batch of rays, processing them in parallel via a CUDA kernel [S2, unofficial]. It reads pre-computed density and color samples, computes the alpha transmittance and contribution weights, and updates the output buffers [S4, unofficial]. It supports early termination when the accumulated transmittance drops below a threshold [S1, unofficial][S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   `n_alive`: Integer, number of currently active rays [S5, unofficial].
*   `n_step`: Integer, total number of sampling steps per ray [S5, unofficial].
*   `rays_alive`: Boolean array of shape `[N]`, indicating which rays are active [S5, unofficial].
*   `rays_t`: Float array of shape `[N]`, current depth position for each ray [S5, unofficial].
*   `sigmas`: Float array of shape `[n_alive * n_step]` or `[M]`, density values $\sigma$ [S1, unofficial][S5, unofficial].
*   `rgbs`: Float array of shape `[n_alive * n_step, 3]` or `[M, 3]`, color values $\mathbf{c}$ [S1, unofficial][S5, unofficial].
*   `deltas`: Float array of shape `[n_alive * n_step]` or `[M, 2]`, step sizes or depth intervals [S5, unofficial]. Note: Some implementations store step size and depth in a 2D layout [S5, unofficial].
*   `weights_sum`: Float array of shape `[N]`, accumulated opacity (alpha) for each ray [S2, unofficial][S5, unofficial].
*   `depth`: Float array of shape `[N]`, accumulated depth for each ray [S2, unofficial][S5, unofficial].
*   `image`: Float array of shape `[N, 3]`, accumulated RGB color for each ray [S2, unofficial][S5, unofficial].
*   `T_thresh`: Float, threshold for early termination (default $10^{-2}$) [S1, unofficial][S2, unofficial][S5, unofficial].
*   `binarize`: Boolean, flag for binarization (implementation-specific) [S1, unofficial].

**Optional Inputs (Variants):**
*   `ambients`: Float array, ambient lighting contributions [S2, unofficial].
*   `uncertainties`: Float array, uncertainty contributions [S2, unofficial].
*   `ambient_sum`: Float array, accumulated ambient light [S2, unofficial].
*   `uncertainty_sum`: Float array, accumulated uncertainty [S2, unofficial].

**Outputs:**
*   `weights_sum`: Updated in-place, final accumulated opacity [S1, unofficial][S5, unofficial].
*   `depth`: Updated in-place, final accumulated depth [S1, unofficial][S5, unofficial].
*   `image`: Updated in-place, final RGB color [S1, unofficial][S5, unofficial].
*   `rays_t`: Updated in-place, final depth position or $-1$ if terminated early [S4, unofficial].

### Data Structures
The core data layout uses flat tensors for sample data and per-ray state arrays [S1, unofficial][S5, unofficial]. Per-ray state (`rays_alive`, `rays_t`, `weights_sum`, `depth`, `image`) is stored in arrays of size $N$ (total rays) [S5, unofficial]. Per-sample data (`sigmas`, `rgbs`, `deltas`) is stored in a flattened array of size $M = n\_alive \times n\_step$ or accessed via indexing based on `rays_t` [S1, unofficial][S5, unofficial].

### Formulas
The standard volume rendering compositing formula is applied for each step $k$ of each active ray $i$ [S4, unofficial]:

$$
\alpha_k = 1 - \exp(-\sigma_k \cdot \delta_k)
$$

$$
T_k = 1 - \text{weights\_sum}_i
$$

$$
w_k = \alpha_k \cdot T_k
$$

$$
\text{weights\_sum}_i \leftarrow \text{weights\_sum}_i + w_k
$$

$$
\text{depth}_i \leftarrow \text{depth}_i + w_k \cdot t_k
$$

$$
\text{image}_i \leftarrow \text{image}_i + w_k \cdot \mathbf{c}_k
$$

Where:
*   $\sigma_k$: Density at step $k$.
*   $\delta_k$: Step size (distance) at step $k$.
*   $t_k$: Depth position at step $k$.
*   $\mathbf{c}_k$: Color at step $k$.
*   $T_k$: Transmittance (probability of light passing through previous samples).

**Ambient Variant:**
Adds an ambient term $\mathbf{a}_k$ to the color accumulation [S2, unofficial]:
$$
\text{image}_i \leftarrow \text{image}_i + w_k \cdot (\mathbf{c}_k + \mathbf{a}_k)
$$
Or separately accumulates ambient light into `ambient_sum` [S2, unofficial].

**Uncertainty Variant:**
Accumulates uncertainty values alongside color, updating `uncertainty_sum` [S2, unofficial].

### Pseudocode
The following Python-like pseudocode represents the core logic of the compositing kernel, handling standard compositing with early termination [S4, unofficial].

```python
import math

def composite_rays(n_alive, n_step, rays_alive, rays_t, sigmas, rgbs, deltas, weights_sum, depth, image, T_thresh=1e-2, binarize=False):
    """
    Composites rays for inference.
    :param n_alive: Number of alive rays
    :param n_step: Number of steps per ray
    :param rays_alive: Array [N], indicates active rays
    :param rays_t: Array [N], current depth position
    :param sigmas: Float array [n_alive * n_step], density
    :param rgbs: Float array [n_alive * n_step, 3], color
    :param deltas: Float array [n_alive * n_step], step sizes
    :param weights_sum: Float array [N], accumulated opacity (in-place)
    :param depth: Float array [N], accumulated depth (in-place)
    :param image: Float array [N, 3], accumulated color (in-place)
    :param T_thresh: Float, transmittance threshold for early termination
    :param binarize: Boolean, flag for binarization
    """
    for i in range(n_alive):
        if not rays_alive[i]:
            continue
            
        t = rays_t[i]
        terminated = False
        
        for step in range(n_step):
            idx = i * n_step + step
            delta = deltas[idx]
            
            if delta == 0:
                break
                
            sigma = sigmas[idx]
            rgb = rgbs[idx]
            
            alpha = 1.0 - math.exp(-sigma * delta)
            T = 1.0 - weights_sum[i]
            w = alpha * T
            
            weights_sum[i] += w
            depth[i] += w * t
            image[i] += w * rgb
            
            t += delta
            
            if T < T_thresh:
                terminated = True
                break
                
        rays_t[i] = -1 if terminated else t
```

### Parameters
*   `T_thresh`: Float, default $10^{-2}$. Threshold for transmittance $T$. If $T < T\_thresh$, the ray is terminated early [S1, unofficial][S2, unofficial][S5, unofficial].
*   `n_alive`: Integer, number of active rays in the current batch [S5, unofficial].
*   `n_step`: Integer, total number of sampling steps per ray [S5, unofficial].
*   `binarize`: Boolean, flag for binarization (specific to certain implementations) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Zero Delta:** If $\delta_k = 0$, the alpha calculation becomes $1 - \exp(0) = 0$, contributing nothing [S4, unofficial]. The sources indicate a check `if deltas[0] == 0, break` to skip invalid steps [S4, unofficial].
*   **Early Termination:** Rays terminated early must have their `rays_t` set to $-1$ to indicate termination, preventing further processing in subsequent steps [S4, unofficial].
*   **Precision:** Density values $\sigma$ are often exponentiated (e.g., via `trunc_exp`) before compositing to ensure positivity and stability [S5, unofficial]. The compositing itself uses float32 precision [S5, unofficial].
*   **In-place Updates:** The buffers `weights_sum`, `depth`, and `image` are updated in-place [S4, unofficial].

### Subtopics
*   **Ambient Light Compositing:** Extends standard compositing to include ambient lighting contributions [S2, unofficial]. [G] Useful for scenes with significant indirect illumination or when explicit light transport is not computed per-step. [G] Choose when ambient lighting is pre-computed or approximated. See [Ray Compositing with Ambient Light (Inference)](5324-brdf-evaluation-kernel.md).
*   **Uncertainty Compositing:** Extends compositing to accumulate uncertainty metrics alongside color [S2, unofficial]. [G] Useful for confidence estimation in neural rendering. [G] Choose when uncertainty quantification is required. See [Ray Compositing for Inference (Uncertainty)](5324-brdf-evaluation-kernel.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Efficient in-place updates, supports early termination, extensible to ambient and uncertainty [S2, unofficial][S4, unofficial].
*   **Limitations:** Requires pre-computed samples from the marching phase. Performance is bound by memory bandwidth for large batches.
*   **When to Use:** Final step in neural volume rendering inference pipelines [S1, unofficial][S4, unofficial].
*   **When Not to Use:** If real-time ray marching is not used, or if different compositing strategies (e.g., path tracing) are employed.

## Background
Inference Ray Compositing is commonly used in frameworks like IDDR-NGP [S5, unofficial] and ER-NeRF [S2, unofficial] for efficient inference. The method leverages GPU parallelism to accelerate the compositing step, which is often a bottleneck in real-time rendering [S2, unofficial][S5, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S3] S-VolSDF: Sparse Multi-View Stereo Regularization of Neural Implicit Surfaces, https://doi.org/10.1109/iccv51070.2023.00329, fetched 2026-10-26
[S4] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S5] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
