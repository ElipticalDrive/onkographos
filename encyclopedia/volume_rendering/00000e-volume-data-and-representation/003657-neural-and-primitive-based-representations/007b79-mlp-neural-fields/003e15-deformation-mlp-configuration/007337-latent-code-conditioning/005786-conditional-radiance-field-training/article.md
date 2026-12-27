# Conditional Radiance Field Training

Also called: Instance-conditioned NeRF

## Overview
Conditional Radiance Field Training is a method for modeling shape and appearance variations across a dataset of 3D instances by training a single shared neural field conditioned on per-instance latent codes [S1]. It solves the problem of efficiently representing multiple distinct objects without training independent models for each, while maintaining rendering quality comparable to single-instance baselines [S1]. It differs from sibling methods by explicitly separating shape and color conditioning codes and injecting them into the radiance field's embedding layers, rather than relying solely on concatenation or hypernetworks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset of $K$ instances, where each instance $k$ provides a set of training rays $R_k$ with associated ground truth colors $C(r)$ [S1].
*   **Output:** A trained conditional radiance field model consisting of two networks ($F_{coarse}, F_{fine}$) and learned latent codes for each instance [S1].

**Data Structures:**
*   **Shape Code ($z_k^{(s)}$):** A 32-dimensional vector for instance $k$ [S1].
*   **Color Code ($z_k^{(c)}$):** A 32-dimensional vector for instance $k$ [S1].
*   **Coarse Network ($F_{coarse}$):** An MLP with 4 layers, 256 channels width, ReLU activations, and 256-dimensional output features [S1].
*   **Fine Network ($F_{fine}$):** An MLP with 4 layers, 256 channels width, ReLU activations, and 256-dimensional output features [S1].
*   **Architecture Details:** The networks use skip connections from the input coordinates to the output, similar to the original NeRF architecture [S1]. The shape code is embedded and concatenated with the positional/directional embeddings [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize $F_{coarse}$, $F_{fine}$, and the latent codes $z_k^{(s)}$ and $z_k^{(c)}$ for all $k \in \{1, \dots, K\}$ [S1].
2.  **Instance Sampling:** During each training iteration, sample an object instance $k$ from $\{1, \dots, K\}$ [S1].
3.  **Code Retrieval:** Retrieve the corresponding shape code $z_k^{(s)}$ and color code $z_k^{(c)}$ for the sampled instance [S1].
4.  **Ray Sampling:** Sample a batch of training rays $r$ from the set $R_k$ belonging to instance $k$ [S1].
5.  **Coarse Rendering:**
    *   Use stratified sampling to sample points along ray $r$ [S1].
    *   Compute positional and directional embeddings for these points [G].
    *   Inject $z_k^{(s)}$ and $z_k^{(c)}$ wherever positional or directional embeddings are injected in the original NeRF model [S1].
    *   Pass the embedded coordinates through $F_{coarse}$ to estimate density and color [S1].
    *   Render the coarse color $\hat{C}_{coarse}(r, z_k^{(s)}, z_k^{(c)})$ [S1].
6.  **Hierarchical Sampling:** Use the density outputs from $F_{coarse}$ to sample a hierarchical volume of points for the fine network [S1].
7.  **Fine Rendering:**
    *   Inject $z_k^{(s)}$ and $z_k^{(c)}$ into the fine network's input embeddings [S1].
    *   Pass the embedded coordinates through $F_{fine}$ to estimate density and color [S1].
    *   Render the fine color $\hat{C}_{fine}(r, z_k^{(s)}, z_k^{(c)})$ [S1].
8.  **Loss Calculation:** Compute the photometric loss using the sum of squared Euclidean distances between predicted and ground truth colors for both coarse and fine networks [S1].
9.  **Optimization:** Update the network parameters and latent codes using the Adam optimizer [S1].

**Formulas:**
The training loss $L_{train}$ is defined as [S1]:

$$
L_{train} = \sum_{k=1}^{K} \sum_{r \in R_k} \left( \|\hat{C}_{coarse}(r, z_k^{(s)}, z_k^{(c)}) - C(r)\|_2^2 + \|\hat{C}_{fine}(r, z_k^{(s)}, z_k^{(c)}) - C(r)\|_2^2 \right)
$$

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $10^{-4}$ for training [S1].
*   **Beta1:** 0.9 [S1].
*   **Beta2:** 0.999 [S1].
*   **Epsilon:** $10^{-8}$ [S1].
*   **Training Duration:** Until convergence, averaging around 1 million iterations [S1].
*   **Code Dimension:** 32 dimensions for both shape and color codes [S1].
*   **Network Width:** 256 channels (increased in ablations to match parameter counts of other methods) [S1].

**Edge Cases and Pitfalls:**
*   **Editing:** When editing a trained instance, the coarse network is kept fixed, and only the fine network $F_{fine}$ and the instance codes are optimized [S1]. The learning rate is increased to $10^{-2}$ for 100 iterations [S1].
*   **Regularization:** Without regularization, the model may exhibit inconsistent color across views for a single instance (view-dependent artifacts) [S1]. Regularization techniques (e.g., using a single view per instance during training) can mitigate this [S1].
*   **Parameter Count:** In ablation studies, layer widths are increased to keep the number of parameters approximately equal across experiments, ensuring fair comparison [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def embed(x, D_pos=10):
    """Standard NeRF positional embedding [G]."""
    scales = np.array([2**i for i in range(D_pos)])
    xb = np.reshape((x - 0.5) * scales, (len(x), -1))
    return np.concatenate([np.sin(xb), np.cos(xb)], axis=-1)

def inject_codes(embedded_coords, z_s, z_c):
    """Concatenate shape and color codes to embedded coordinates [S1]."""
    return np.concatenate([embedded_coords, z_s, z_c], axis=-1)

def mlp_forward(params, x):
    """4-layer MLP with ReLU and skip connections [S1]."""
    h = x
    for i, (W, b) in enumerate(params):
        h = h @ W.T + b
        if i < 3:
            h = np.maximum(0, h)
        if i == 0:
            h = h + x
    return h

def volume_render(rays, points, density, color):
    """Standard volume rendering integral [G]."""
    deltas = np.diff(np.concatenate([rays[:, 0:1], points[:, :, 0:1], rays[:, 1:2]], axis=1), axis=1)
    alpha = 1.0 - np.exp(-np.relu(density) * deltas)
    T = np.exp(-np.cumsum(np.relu(density) * deltas, axis=1))
    A = alpha * T
    return np.sum(A[..., None] * color, axis=1)

def stratified_sample_along_rays(rays, num_samples=64):
    """Sample points along rays using stratified sampling [G]."""
    near, far = rays[:, 0], rays[:, 1]
    t_vals = np.linspace(0.0, 1.0, num_samples)
    t_vals = t_vals + np.random.uniform(0.0, 1.0 / num_samples, size=(len(t_vals), 1)).T
    return np.expand_dims(near + t_vals * (far - near), axis=1)

def hierarchical_sample(points_coarse, density_coarse, rays):
    """Inverse CDF sampling for fine network based on coarse density [G]."""
    deltas = np.diff(np.concatenate([rays[:, 0:1], points_coarse[:, :, 0:1], rays[:, 1:2]], axis=1), axis=1)
    weights = density_coarse * deltas
    weights = weights / (np.sum(weights, axis=1, keepdims=True) + 1e-8)
    # Sample new t values based on weights (simplified for pseudocode)
    t_new = np.random.uniform(0, 1, size=(len(rays), 64))
    return np.expand_dims(rays[:, 0] + t_new * (rays[:, 1] - rays[:, 0]), axis=1)

def train_conditional_radiance_field(instances, rays_per_instance, num_iterations):
    K = len(instances)
    F_coarse_params = [np.random.randn(256, 256) for _ in range(3)] + [np.random.randn(3, 256)]
    F_fine_params = [np.random.randn(256, 256) for _ in range(3)] + [np.random.randn(3, 256)]
    shape_codes = {k: np.random.randn(32) for k in range(K)}
    color_codes = {k: np.random.randn(32) for k in range(K)}

    optimizer = Adam(learning_rate=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    optimizer.initialize_parameters([F_coarse_params, F_fine_params, shape_codes, color_codes])

    for iteration in range(num_iterations):
        k = np.random.randint(0, K)
        z_s = shape_codes[k]
        z_c = color_codes[k]
        rays = instances[k].sample_rays(rays_per_instance)
        C_gt = instances[k].get_ground_truth_colors(rays)

        points_coarse = stratified_sample_along_rays(rays, num_samples=64)
        emb_coarse = embed(points_coarse)
        emb_coarse = inject_codes(emb_coarse, z_s, z_c)
        density_coarse, color_coarse = mlp_forward(F_coarse_params, emb_coarse)
        C_hat_coarse = volume_render(rays, points_coarse, density_coarse, color_coarse)

        points_fine = hierarchical_sample(points_coarse, density_coarse, rays)
        emb_fine = embed(points_fine)
        emb_fine = inject_codes(emb_fine, z_s, z_c)
        density_fine, color_fine = mlp_forward(F_fine_params, emb_fine)
        C_hat_fine = volume_render(rays, points_fine, density_fine, color_fine)

        loss = np.mean((C_hat_coarse - C_gt) ** 2) + np.mean((C_hat_fine - C_gt) ** 2)
        optimizer.step(loss, [F_coarse_params, F_fine_params, shape_codes, color_codes])

    return F_coarse_params, F_fine_params, shape_codes, color_codes
```

## Subtopics

### Concatenation Conditioning
Concatenates the latent code directly to the input coordinates before the MLP [G]. [Link](12582-concatenation-conditioning.md)

### HyperNetwork Conditioning
Uses a hypernetwork to generate the weights of the radiance field based on the latent code [G]. [Link](12585-hypernetwork-conditioning.md)

### Autoencoder/Autodecoder Conditioning
Uses an encoder to predict the latent code from input images (Autoencoder) or optimizes the code directly (Autodecoder) [G]. [Link](12588-autoencoder-autodecoder-conditioning.md)

### Global Conditioning
Uses a single global latent code for the entire scene or object, rather than per-instance codes [G]. [Link](12589-global-conditioning.md)

### Conditional Radiance Field with Shared Branch
Uses a shared branch for shape and a separate branch for color, conditioned on different codes [G]. [Link](15964-conditional-radiance-field-with-shared-branch.md)

### Conditional Radiance Field
A general term for radiance fields conditioned on latent codes [G]. [Link](15965-conditional-radiance-field.md)

### Image Encoding
Predicts the latent code from input images using an encoder network [G]. [Link](16847-image-encoding.md)

### Mask Prediction Network
Predicts segmentation masks to guide the conditioning of the radiance field [G]. [Link](19912-mask-prediction-network.md)

## Operating characteristics
*   **Time Complexity:** Training time is proportional to the number of instances $K$ and the number of iterations (average 1M) [S1]. Each iteration involves forward passes through two networks ($F_{coarse}, F_{fine}$) and backpropagation [S1].
*   **Memory Complexity:** Memory usage scales with the number of instances $K$ due to the storage of latent codes ($2 \times 32$ floats per instance) and the shared network parameters [S1].
*   **Measured Performance:** On the PhotoShapes dataset, the method matches the performance of training independent NeRF models for each instance in terms of PSNR and LPIPS metrics [S1]. When training with all 626 instances of the PhotoShape dataset, the method achieves reconstruction quality (exact metric value not provided in sources) [S1].
*   **Scaling:** The method scales well to more training instances [S1].
*   **Strengths:** Efficiently models shape and appearance differences across instances; matches independent NeRF performance; supports editing of individual instances [S1].
*   **Limitations:** Requires joint optimization of codes and network parameters; may suffer from view-dependent artifacts without regularization [S1].
*   **When to use:** When you have a dataset of multiple 3D instances and want to model them with a single shared model that can be edited or queried per instance.
*   **When not to use:** When instances are highly diverse and require distinct architectural capacities, or when real-time inference with many instances is required without caching codes.

## Background
Conditional Radiance Field Training was introduced in the paper "Editing Conditional Radiance Fields" [S1]. It builds on the original NeRF architecture [S1] and aims to accurately model shape and appearance differences across instances by training a conditional radiance field on datasets like PhotoShapes and Aubry chairs [S1]. The method was evaluated using PSNR and LPIPS metrics on held-out views [S1].

## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
