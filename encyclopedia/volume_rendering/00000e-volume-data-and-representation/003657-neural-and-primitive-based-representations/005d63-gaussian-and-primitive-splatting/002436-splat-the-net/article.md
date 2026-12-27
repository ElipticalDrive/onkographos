# Splat the Net

Also called: Neural Primitives, Splat the Net: Radiance Fields with Splattable Neural Primitives

## Overview
Splat the Net is a neural primitive-based volume rendering method that replaces Gaussian kernels with MLP-based density fields to represent 3D scenes [S1, unofficial]. It solves the trade-off between representation expressivity and memory efficiency by requiring roughly 10× fewer primitives than 3D Gaussian Splatting (3DGS) for equivalent scene representation, while maintaining real-time rendering speeds exceeding 100 FPS [S1, unofficial]. Unlike its sibling [Neural Primitive Splatting](3300-neural-primitive-splatting.md), Splat the Net specifically utilizes a zero-order Spherical Harmonic (SH) coefficient combined with a temporal Fourier-polynomial expansion for dynamic scenes and a neural color field for relighting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of camera poses and images (static or dynamic) [S1, unofficial].
*   **Outputs:** A rendered image for a given camera pose and time (if dynamic) [S1, unofficial].

**Data Structures:**
Each primitive $i$ stores the following parameters, totaling 99 parameters per primitive [S1, unofficial]:
1.  **Geometry (10 parameters):**
    *   Mean position $\mu \in \mathbb{R}^3$ [S1, unofficial].
    *   Scale $s \in \mathbb{R}^3$ [S1, unofficial].
    *   Orientation quaternion $q \in \mathbb{R}^4$ (normalized) [S1, unofficial].
2.  **Neural Density MLP (41 parameters):**
    *   An 8-neuron MLP mapping 3D position $\mathbf{x}$ to a scalar density value [S1, unofficial].
    *   Weights and biases are stored as learnable parameters [S1, unofficial].
3.  **Appearance (48 parameters):**
    *   Zero-order Spherical Harmonic (SH) coefficient $S_0 \in \mathbb{R}^3$ (RGB color) [S1, unofficial].
    *   For dynamic scenes, coefficients are time-dependent (see Dynamic Novel View Synthesis) [S1, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    *   Uniformly sample $N$ primitives within the scene's volume [S1, unofficial].
    *   For dynamic scenes, $N=100,000$ is used [S1, unofficial].
    *   For static scenes, $N$ is determined by the memory budget (typically half the number of primitives used in 3DGS for fair comparison) [S1, unofficial].

2.  **Density Field Evaluation (Neural Primitive):**
    *   For a query point $\mathbf{x}$, compute the density $\sigma$ using the neural MLP [S1, unofficial].
    *   For static scenes, the density is spatially variant [S1, unofficial].
    *   For dynamic scenes, incorporate temporal variable $\xi_t \in [0, 1]$ into the density field using an Eulerian approach [S1, unofficial]:
        $$ f_*(\mathbf{x}, \xi_t) = W_2 \cos(\omega_0 \cdot W_1(\mathbf{x}) + \xi_t \cdot W_t + \mathbf{b}_1) + \mathbf{b}_2 $$
        where $W_t \in \mathbb{R}^{N_\sigma}$ is a learnable temporal weight vector, and $W_1, W_2, \mathbf{b}_1, \mathbf{b}_2, \omega_0$ are MLP parameters [S1, unofficial].

3.  **Appearance Evaluation:**
    *   **Static:** The color is determined by the zero-order SH coefficient $S_0$ associated with the primitive [S1, unofficial].
    *   **Dynamic:** The zero-order SH coefficient $S(\xi_t)$ is modeled as a function of time $\xi_t$:
        $$ S(\xi_t) = S_0 + P_n(\xi_t) + F_l(\xi_t) $$
        where $P_n(\xi_t) = \sum_{i=1}^n a_i \xi_t^i$ is a polynomial of degree $n$, and $F_l(\xi_t)$ is a Fourier series of order $l$ [S1, unofficial]. In experiments, $n=4$ and $l=4$ [S1, unofficial].
    *   **Relighting:** The primitive color $\mathbf{c}$ per view ray is formulated as:
        $$ \mathbf{c} = \mathbf{c}_{dc} + \mathbf{c}(\mathbf{x}, \mathbf{d}, \mathbf{d}_l) $$
        where $\mathbf{c}_{dc}$ is a constant color, and $\mathbf{c}(\cdot)$ is a neural color function dependent on 3D position $\mathbf{x}$, view direction $\mathbf{d}$, and light direction $\mathbf{d}_l$ [S1, unofficial]. The light direction is computed relative to the center of each primitive [S1, unofficial].

4.  **Rendering (Splatting):**
    *   Project primitives to 2D screen space using standard Gaussian splatting projection [G].
    *   Sort primitives by depth [G].
    *   Perform alpha compositing along view rays [G].
    *   While 3DGS requires approximately 43 FLOPs per integration, Splat the Net requires roughly 769 FLOPs due to the neural density evaluation [S1, unofficial].

5.  **Training and Population Control:**
    *   Optimize all parameters using the Adam optimizer [S1, unofficial].
    *   **Densification:** Add new primitives based on MLP gradient magnitude exceeding a dataset-specific threshold [S1, unofficial].
    *   **Pruning:** Remove primitives based on MLP gradient magnitude falling below a threshold, or scale exceeding a threshold [S1, unofficial].
    *   **Dynamic Scene Training:**
        *   Train over 100,000 iterations [S1, unofficial].
        *   Densification starts at iteration 1,000, continues until 30,000, executed every 500 iterations [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_neural_density(x, W1, b1, W2, b2, omega0, Wt, xi_t):
    """Evaluates f_*(x, xi_t) = W2 cos(omega0 · W1(x) + xi_t · Wt + b1) + b2 [S1, unofficial]."""
    spatial = np.dot(omega0, W1 @ x)
    temporal = xi_t * np.sum(Wt)
    return np.dot(W2, np.cos(spatial + temporal + b1)) + b2

def evaluate_dynamic_color(S0, xi_t, poly_coeffs, fourier_coeffs, order_l):
    """Evaluates S(xi_t) = S0 + P_n(xi_t) + F_l(xi_t) [S1, unofficial]."""
    poly_val = sum(c * (xi_t ** i) for i, c in enumerate(poly_coeffs))
    fourier_val = sum(fourier_coeffs[2 * i - 2] * np.cos(i * xi_t) + fourier_coeffs[2 * i - 1] * np.sin(i * xi_t) for i in range(1, order_l + 1))
    return S0 + poly_val + fourier_val

def project_and_rasterize(primitives, camera, width, height):
    """Projects primitives to screen and rasterizes into an image [G]."""
    image = np.zeros((height, width, 3))
    accum_alpha = np.zeros((height, width))
    sorted_prims = sorted(primitives, key=lambda p: np.dot(p['mean'], camera['view_dir']))
    for prim in sorted_prims:
        screen_x = int((prim['mean'][0] * camera['fx'] / prim['mean'][2]) + width / 2)
        screen_y = int((prim['mean'][1] * camera['fy'] / prim['mean'][2]) + height / 2)
        density = evaluate_neural_density(prim['mean'], prim['W1'], prim['b1'], prim['W2'], prim['b2'], prim['omega0'], prim['Wt'], 0.0)
        color = evaluate_dynamic_color(prim['S0'], 0.0, prim['poly_coeffs'], prim['fourier_coeffs'], prim['order_l'])
        alpha = 1.0 - np.exp(-density * np.prod(prim['scale']))
        if 0 <= screen_x < width and 0 <= screen_y < height:
            if accum_alpha[screen_y, screen_x] < 1.0:
                image[screen_y, screen_x] += color * alpha * (1.0 - accum_alpha[screen_y, screen_x])
                accum_alpha[screen_y, screen_x] += alpha * (1.0 - accum_alpha[screen_y, screen_x])
    return image

def train_step(primitives, images, cameras, optimizer, current_iter, is_dynamic, densify_thresh, prune_thresh, grow_thresh, prune_thresh_scale):
    """Single training iteration with population control [S1, unofficial]."""
    rendered_images = [project_and_rasterize(prims, cam, cam['width'], cam['height']) for prims, cam in zip(primitives, cameras)]
    loss = np.mean(np.abs(np.array(rendered_images) - np.array(images)))
    optimizer.zero_grad()
    loss.backward()
    # Population control executed at intervals [S1, unofficial]
    if current_iter % 500 == 0 and current_iter >= 1000:
        # Densify primitives with gradient magnitude > densify_thresh [S1, unofficial]
        # Prune primitives with MLP gradient magnitude < prune_thresh or scale > prune_thresh_scale [S1, unofficial]
        # Implementation details for densification and pruning are not specified in the sources.
        pass
    optimizer.step()
```

**Parameters and Typical Values:**
*   **MLP Learning Rate:** $10^{-3}$ [S1, unofficial].
*   **Primitive Means Learning Rate:** $1.6 \times 10^{-4}$ [S1, unofficial].
*   **Primitive Scales Learning Rate:** $5 \times 10^{-3}$ [S1, unofficial].
*   **Primitive Quaternions Learning Rate:** $10^{-3}$ [S1, unofficial].
*   **SH Coefficients Learning Rate:** $2.5 \times 10^{-3}$ [S1, unofficial].
*   **Growing Scale Threshold:** $10^{-2}$ [S1, unofficial].
*   **Pruning Scale Threshold:** $0.5$ [S1, unofficial].
*   **Polynomial Degree ($n$) and Fourier Order ($l$):** 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The neural density evaluation involves higher FLOPs (~769 vs ~43 for 3DGS), which may impact performance on low-end hardware despite fewer primitives [S1, unofficial].
*   **Boundaries:** Initialization within the scene volume is critical; improper bounds may lead to empty regions or artifacts [S1, unofficial].
*   **Degenerate Input:** For dynamic scenes, the temporal variable $\xi_t$ must be normalized to $[0, 1]$ to ensure stable Fourier and polynomial evaluations [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering speed is comparable to 3DGS (>100 FPS) despite higher per-primitive computational cost (~769 FLOPs vs ~43 FLOPs) because it uses roughly 10× fewer primitives [S1, unofficial].
*   **Memory Complexity:** Requires roughly half the number of primitives compared to 3DGS for the same memory budget, resulting in lower total memory usage [S1, unofficial].
*   **Measured Performance:** On the Blender Synthetic Dataset, Splat the Net (5k primitives) achieves higher PSNR than 3DGS (10k primitives) under limited memory budgets (e.g., 31.24 vs 29.19 on Chair) [S1, unofficial].
*   **Strengths:** High expressivity with fewer primitives; real-time performance; supports dynamic and relighting tasks natively [S1, unofficial].
*   **Limitations:** Higher per-primitive FLOP count; requires careful tuning of densification thresholds which vary by dataset (e.g., $10^{-4}$ for Mip-NeRF360 vs $10^{-5}$ for BlenderNeRF) [S1, unofficial].
*   **When to Use:** When memory is constrained but high fidelity is required, or when dynamic/relighting capabilities are needed without switching representations [S1, unofficial].
*   **When Not to Use:** When maximum possible FPS is required on extremely low-end hardware where the overhead of neural density evaluation is prohibitive, or when static scenes with simple geometry where 3DGS suffices [S1, unofficial].

## Background
Splat the Net was introduced in the paper "Splat the Net: Radiance Fields with Splattable Neural Primitives" [S1, unofficial]. It builds upon the success of 3D Gaussian Splatting by addressing its limitations in representation efficiency [S1, unofficial]. The method was developed to demonstrate that neural primitives can outperform Gaussian primitives under the same memory budget, highlighting greater expressivity [S1, unofficial]. It extends the family of splattable representations to include dynamic and relighting applications through modular neural field additions [S1, unofficial].

## Sources
[S1] Splat the Net: Radiance Fields with Splattable Neural Primitives, https://doi.org/10.48550/arxiv.2510.08491, fetched 2026-10-26 (unofficial)
