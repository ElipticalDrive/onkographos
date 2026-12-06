# NeRV Training
Also called: NeRV loss minimization, NeRV optimization

## Overview
NeRV training optimizes a continuous volumetric representation that decouples scene geometry (shape) from material properties (reflectance) and visibility, enabling efficient relighting and view synthesis [S1]. It distinguishes itself from standard NeRF training by introducing a separate "visibility MLP" that predicts visibility and expected termination depth, supervised by consistency losses against the primary shape MLP rather than ground-truth labels, thereby avoiding the need for expensive ray tracing during the optimization loop [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of posed RGB images $\mathcal{I}$ and corresponding environment lighting maps $\mathcal{E}$ for a single scene.
*   **Outputs:** Trained parameters $\theta$ for the Shape/Reflectance MLPs and $\phi$ for the Visibility MLP.

**Data Structures:**
1.  **Shape/Reflectance MLP ($\theta$):**
    *   Architecture: 8 fully-connected ReLU layers, 256 channels each.
    *   Input: Concatenated positional encoding of 3D coordinate $\mathbf{x}$ (max freq $2^7$) and direction $\boldsymbol{\omega}$ (max freq $2^4$).
    *   Output: Volume density $\sigma$ and view-dependent color $\mathbf{c}$ (or BRDF parameters).
2.  **Visibility MLP ($\phi$):**
    *   Architecture:
        *   Stage 1: 8 fully-connected ReLU layers, 256 channels each. Input: Encoded 3D coordinate $\mathbf{x}$. Output: 8-dimensional feature vector $\mathbf{f}$.
        *   Stage 2: 4 fully-connected ReLU layers, 128 channels each. Input: Concatenation of $\mathbf{f}$ and encoded direction $\boldsymbol{\omega}$.
    *   Output: Predicted visibility $\tilde{V}$ and expected termination depth $\tilde{D}$.

**Numbered Steps:**
1.  **Positional Encoding:** Map input 3D coordinates $\mathbf{x}$ and direction vectors $\boldsymbol{\omega}$ using NeRF's positional encoding [S1]. Max frequency is $2^7$ for $\mathbf{x}$ and $2^4$ for $\boldsymbol{\omega}$ [S1].
2.  **Ray Sampling:**
    *   Sample a batch of 512 pixel rays $\mathcal{R}$ from the input images [S1].
    *   Sample 256 random rays $\mathcal{R}'$ that intersect the volume [S1].
3.  **Forward Pass (Shape/Reflectance):**
    *   For each ray $\mathbf{r} \in \mathcal{R}$, render the color $L(\mathbf{r})$ using the Shape/Reflectance MLP parameters $\theta$ and the current environment lighting [S1]. This involves stratified sampling (256 samples per ray) and volume rendering integration [S1].
    *   For each ray $\mathbf{r}' \in \mathcal{R}'$, compute the ground-truth (implicit) visibility $V_\theta(\mathbf{r}'(t))$ and expected termination depth $D_\theta(\mathbf{r}'(t))$ implied by the shape MLP's density field $\sigma_\theta$ [S1]. These are computed using the standard volume rendering transmittance and weight definitions [G].
4.  **Forward Pass (Visibility):**
    *   For each ray $\mathbf{r}' \in \mathcal{R}'$, query the Visibility MLP with parameters $\phi$ to get predicted visibility $\tilde{V}_\phi$ and predicted depth $\tilde{D}_\phi$ [S1].
5.  **Loss Computation:**
    *   Compute the rendering loss on pixel rays $\mathcal{R}$:
        $$ \mathcal{L}_{\text{render}} = \sum_{\mathbf{r} \in \mathcal{R}} \left\| \tau(\tilde{L}(\mathbf{r})) - \tau(L(\mathbf{r})) \right\|_2^2 $$
        where $\tau(x) = x/(1+x)$ is a tone-mapping operator [S1]. Note: The source notation $\tilde{L}$ in the loss formula likely refers to the rendered color from the current model state, consistent with standard supervised learning notation where the target is the ground truth image.
    *   Compute the consistency loss on random rays $\mathcal{R}' \setminus \mathcal{R}_{\text{ret}}$ (rays not in the pixel batch):
        $$ \mathcal{L}_{\text{consist}} = \lambda \sum_{\mathbf{r}' \in \mathcal{R}' \setminus \mathcal{R}_{\text{ret}}} \left( \left\| \tilde{V}_\phi(\mathbf{r}'(t)) - V_\theta(\mathbf{r}'(t)) \right\|_2^2 + \left\| \tilde{D}_\phi(\mathbf{r}'(t)) - D_\theta(\mathbf{r}'(t)) \right\|_2^2 \right) $$
        where $\lambda = 20$ [S1].
    *   Total Loss: $\mathcal{L} = \mathcal{L}_{\text{render}} + \mathcal{L}_{\text{consist}}$ [S1].
6.  **Gradient Update:**
    *   Apply a stop-gradient to $V_\theta$ and $D_\theta$ in the consistency loss terms to prevent the shape MLP from degrading to match the visibility MLP [S1].
    *   Update parameters $\theta$ and $\phi$ using Adam optimizer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax
import jax.numpy as jnp
from jax import grad, value_and_grad

# Hyperparameters
BATCH_SIZE_PIXEL = 512
BATCH_SIZE_RANDOM = 256
LAMBDA = 20
LR_INIT = 1e-5
LR_DECAY = 1e-6
BETA_1 = 0.9
BETA_2 = 0.999
EPSILON = 1e-8
MAX_FREQ_COORD = 2**7
MAX_FREQ_DIR = 2**4

def positional_encoding(x, max_freq):
    """Standard NeRF positional encoding."""
    # Implementation details omitted for brevity, assumed available
    pass

def render_ray(ray_origin, ray_dir, shape_params, lighting, num_samples=256):
    """
    Renders a single ray using the Shape/Reflectance MLP.
    Returns rendered color L.
    """
    # 1. Stratified sampling along ray
    t_vals = jnp.linspace(0, 1, num_samples)
    # Add jitter for stratification
    t_vals = t_vals + jnp.random.uniform(0, 1/num_samples, size=num_samples.shape)
    
    # 2. Query Shape/Reflectance MLP
    # x = ray_origin + t * ray_dir
    # sigma, color = shape_mlp(x, direction)
    # Volume rendering integration
    # ... (standard differentiable volume rendering)
    return L

def compute_visibility_and_depth(ray_origin, ray_dir, shape_params, num_samples=256):
    """
    Computes implicit visibility and expected termination depth
    implied by the shape MLP's density field.
    """
    # 1. Stratified sampling
    t_vals = jnp.linspace(0, 1, num_samples)
    t_vals = t_vals + jnp.random.uniform(0, 1/num_samples, size=num_samples.shape)
    
    # 2. Query density
    x = ray_origin + t_vals[:, None] * ray_dir[None, :]
    sigma = shape_mlp_density(x, shape_params)
    
    # 3. Compute transmittance and weights
    delta = t_vals[1:] - t_vals[:-1]
    alpha = 1 - jnp.exp(-sigma * delta)
    T = jnp.cumprod(1 - alpha, axis=0)
    T = jnp.concatenate([jnp.ones_like(T[:1]), T[:-1]])
    weights = T * alpha
    
    # 4. Visibility is integral of alpha (or sum of weights)
    visibility = jnp.sum(weights)
    
    # 5. Expected termination depth
    depth = jnp.sum(weights * t_vals)
    
    return visibility, depth

def visibility_mlp_forward(x, direction, vis_params):
    """
    Forward pass of the Visibility MLP.
    Returns predicted visibility and depth.
    """
    # Stage 1: Encode x
    x_enc = positional_encoding(x, MAX_FREQ_COORD)
    h = x_enc
    for i in range(8):
        h = jax.nn.relu(jnp.dot(h, vis_params['fc1_w'][i]) + vis_params['fc1_b'][i])
    feature_vec = h[:8] # 8-dimensional feature vector
    
    # Stage 2: Concatenate with direction and process
    dir_enc = positional_encoding(direction, MAX_FREQ_DIR)
    concat_input = jnp.concatenate([feature_vec, dir_enc])
    
    h = concat_input
    for i in range(4):
        h = jax.nn.relu(jnp.dot(h, vis_params['fc2_w'][i]) + vis_params['fc2_b'][i])
        
    # Output layer (assumed linear or specific activation not specified, 
    # assuming raw output for regression)
    pred_visibility = h[0]
    pred_depth = h[1]
    
    return pred_visibility, pred_depth

def tone_mapping(x):
    return x / (1 + x)

def loss_fn(shape_params, vis_params, pixel_rays, random_rays, lighting):
    """
    Computes the total NeRV training loss.
    """
    # 1. Rendering Loss on Pixel Rays
    L_render_sum = 0.0
    for ray in pixel_rays:
        L_rendered = render_ray(ray.origin, ray.direction, shape_params, lighting)
        L_target = ray.target_color # Ground truth color
        L_render_sum += jnp.sum((tone_mapping(L_rendered) - tone_mapping(L_target))**2)
        
    loss_render = L_render_sum
    
    # 2. Consistency Loss on Random Rays
    loss_consist_sum = 0.0
    for ray in random_rays:
        # Compute implicit values from Shape MLP (Stop Gradient applied here conceptually)
        V_implicit, D_implicit = compute_visibility_and_depth(ray.origin, ray.direction, shape_params)
        
        # Compute predicted values from Visibility MLP
        V_pred, D_pred = visibility_mlp_forward(ray.origin, ray.direction, vis_params)
        
        # Note: V_implicit and D_implicit should have stop-gradient in actual implementation
        # to prevent shape MLP from being updated by this term.
        V_implicit_sg = jax.lax.stop_gradient(V_implicit)
        D_implicit_sg = jax.lax.stop_gradient(D_implicit)
        
        loss_consist_sum += jnp.sum((V_pred - V_implicit_sg)**2)
        loss_consist_sum += jnp.sum((D_pred - D_implicit_sg)**2)
        
    loss_consist = LAMBDA * loss_consist_sum
    
    return loss_render + loss_consist

# Training Loop
# Initialize shape_params and vis_params
# Initialize Adam optimizer state
for step in range(1_000_000):
    # Sample rays
    pixel_rays = sample_pixel_rays(images, BATCH_SIZE_PIXEL)
    random_rays = sample_random_rays(volume, BATCH_SIZE_RANDOM)
    
    # Compute loss and gradients
    loss, grads = value_and_grad(loss_fn)(shape_params, vis_params, pixel_rays, random_rays, lighting)
    
    # Update parameters
    shape_params, vis_params, opt_state = update_adam(shape_params, vis_params, grads, opt_state, lr=lr_schedule(step))
```

**Parameters:**
*   **Batch Size (Pixel Rays):** 512 [S1].
*   **Batch Size (Random Rays):** 256 [S1].
*   **Loss Weight ($\lambda$):** 20 [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** Starts at $10^{-5}$, decays exponentially to $10^{-6}$ [S1].
*   **Adam Hyperparameters:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ [S1].
*   **Training Iterations:** 1,000,000 [S1].

**Edge Cases and Pitfalls:**
*   **Stop Gradient:** It is critical to apply a stop-gradient to the visibility and depth terms derived from the shape MLP ($V_\theta, D_\theta$) in the consistency loss. Without this, the shape MLP may degrade its rendering quality to better match the visibility MLP's predictions, which are themselves ungrounded approximations [S1].
*   **Ray Sampling:** Random rays must intersect the volume. Failure to ensure intersection may lead to undefined behavior or gradients from empty space [S1].
*   **Tone Mapping:** The rendering loss uses a tone-mapping operator $\tau(x) = x/(1+x)$ to handle high dynamic range values, preventing large gradients from bright pixels [S1].

## Operating characteristics
*   **Time Complexity:** The method reduces the computational complexity of computing direct and indirect illumination from quadratic and cubic (in full path tracing) to linear, enabling the simulation of direct illumination from environment lighting and one-bounce indirect illumination within the training loop [S1].
*   **Memory Complexity:** Requires storing parameters for two MLPs (Shape/Reflectance and Visibility). The Visibility MLP has a similar capacity to the Shape MLP but with a different final layer structure.
*   **Performance:** Trained on 128 TPU cores [S1].
*   **Strengths:** Enables efficient relighting and view synthesis by decoupling geometry and visibility, avoiding expensive ray tracing during training [S1].
*   **Limitations:** Relies on the consistency between the visibility MLP and the shape MLP, which may not perfectly capture complex global illumination effects beyond one-bounce indirect lighting [S1].

## Background
*   **Origin:** NeRV (Neural Reflectance and Visibility Fields) was introduced in the paper "NeRV: Neural Reflectance and Visibility Fields for Relighting and View Synthesis" [S1].
*   **History:** The method was developed to address the computational bottlenecks of training relightable volumetric scenes by approximating the volume rendering integral and decoupling visibility from density [S1].
*   **Usage:** Used for relighting and view synthesis tasks, particularly where environment lighting changes are required [S1].

## Sources
[S1] NeRV: Neural Reflectance and Visibility Fields for Relighting and View Synthesis, https://doi.org/10.1109/cvpr46437.2021.00741, fetched 2026-10-26
