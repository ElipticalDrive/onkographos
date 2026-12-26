# Inverse Rendering with Shape Prior

Also called: RenderNet EC-Deep, RenderNet Inverse Rendering with Shape Prior, RenderNet with 3D Auto-Encoder Prior

## Overview
This method reconstructs 3D geometry, texture, pose, and lighting from a single image by optimizing a latent representation of a pre-trained 3D auto-encoder decoder, regularizing the reconstruction to prevent noisy results [S1, unofficial]. Unlike DC-IGN which learns a disentangled graphics code $Z$ for manipulation, RenderNet explicitly reconstructs 3D geometry, pose, lighting, and texture, allowing for higher resolution (512x512 vs 150x150) and better control in out-of-plane rotation and re-texturing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single observed image $I$ [S1, unofficial].
*   **Outputs:** Reconstructed 3D geometry, texture (albedo), pose parameters, and lighting parameters [S1, unofficial].

**Data Structures:**
*   **Latent Shape Vector ($z^0$):** A vector in the latent space of the pre-trained 3D auto-encoder [S1, unofficial].
*   **Network Parameters ($\theta$):** Parameters for the differentiable renderer (RenderNet) [S1, unofficial].
*   **Latent Texture Vector ($\phi^0$):** A vector in the latent space of the texture decoder [S1, unofficial].
*   **Lighting Parameters ($\eta$):** Parameters defining the lighting environment (e.g., light color, brightness, position/elevation/azimuth) [S1, unofficial].

**Method Steps:**
1.  **Initialize Optimization Variables:** Initialize the latent shape vector $z^0$, network parameters $\theta$, latent texture vector $\phi^0$, and lighting parameters $\eta$ [S1, unofficial].
2.  **Generate Geometry:** Pass the latent shape vector $z^0$ through the decoder $g$ of the pre-trained 3D auto-encoder to generate the shape geometry $g(z^0)$ [S1, unofficial]. This step regularizes the reconstructed shape by using the prior shape knowledge (weights in the decoder) for shape generation [S1, unofficial].
3.  **Generate Texture:** Pass the latent texture vector $\phi^0$ through the decoder $h$ (trained with RenderNet for texture rendering) to generate the texture representation $h(\phi^0)$ [S1, unofficial]. This regularizes the texture variable [S1, unofficial].
4.  **Render Image:** Use the differentiable renderer $f$ with the generated geometry $g(z^0)$, texture $h(\phi^0)$, pose, and lighting parameters $\eta$ to render the synthetic image [S1, unofficial].
5.  **Compute Loss:** Calculate the L2 norm between the observed image $I$ and the rendered image [S1, unofficial].
6.  **Optimize:** Minimize the objective function with respect to $z^0$, $\theta$, $\phi^0$, and $\eta$ [S1, unofficial].

**Objective Function:**
The objective function to minimize is:
$$ \min_{z^0, \theta, \phi^0, \eta} \| I - f(g(z^0), \theta, h(\phi^0), \eta) \|_2^2 $$
where:
*   $I$ is the observed image [S1, unofficial].
*   $f$ is the differentiable renderer [S1, unofficial].
*   $g$ is the decoder of the 3D auto-encoder [S1, unofficial].
*   $h$ is the decoder trained with RenderNet for texture rendering [S1, unofficial].
*   $z^0$ is the latent shape vector [S1, unofficial].
*   $\phi^0$ is the latent texture vector [S1, unofficial].
*   $\eta$ represents the lighting parameters [S1, unofficial].
*   $\theta$ represents the network parameters of the renderer [S1, unofficial].

This corresponds to MAP estimation, where the prior term is the shape decoder and the likelihood term is given by RenderNet [S1, unofficial].

**Parameters:**
*   **Resolution:** 512x512 [S1, unofficial].
*   **Auto-Encoder Size:** The pre-trained 3D auto-encoder was trained with 80,000 shapes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Directly minimizing the loss without the shape prior often leads to noisy, unstable results [S1, unofficial].
*   The method is straightforward to extend to multi-view reconstruction by summing over multiple per-image losses with shared shape and appearance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_rendering_with_shape_prior(observed_image, shape_decoder_g, texture_decoder_h, renderer_f, learning_rate=0.01, max_iterations=10000):
    # Constants for latent and parameter dimensions (typical values from implementation)
    latent_dim_shape = 256
    latent_dim_texture = 256
    renderer_param_dim = 64
    lighting_param_dim = 6

    # Initialize optimization variables
    z0 = [0.0] * latent_dim_shape
    theta = [0.0] * renderer_param_dim
    phi0 = [0.0] * latent_dim_texture
    eta = [0.0] * lighting_param_dim

    for iteration in range(max_iterations):
        # Generate geometry from latent shape vector using pre-trained decoder
        geometry = shape_decoder_g(z0)
        # Generate texture from latent texture vector using pre-trained decoder
        texture = texture_decoder_h(phi0)
        # Render image using differentiable renderer with geometry, texture, pose, and lighting
        rendered_image = renderer_f(geometry, theta, texture, eta)
        # Compute L2 loss between observed and rendered image
        loss = sum((obs - ren) ** 2 for obs, ren in zip(observed_image, rendered_image))
        # Compute gradients and update variables
        grad_z0, grad_theta, grad_phi0, grad_eta = compute_gradients(loss, [z0, theta, phi0, eta])
        z0 = [z - learning_rate * gz for z, gz in zip(z0, grad_z0)]
        theta = [t - learning_rate * gt for t, gt in zip(theta, grad_theta)]
        phi0 = [p - learning_rate * gp for p, gp in zip(phi0, grad_phi0)]
        eta = [e - learning_rate * ge for e, ge in zip(eta, grad_eta)]

    return geometry, texture, eta

def compute_gradients(loss, variables):
    # Standard automatic differentiation to compute partial derivatives [G]
    # In practice, this is handled by the computational graph of the differentiable renderer
    return [grad(loss, var) for var in variables]
```

## Operating characteristics
*   **Performance:** On the face dataset, the Intersection-over-Union (IOU) between the ground truth and reconstructed voxel grid is 42.99 ± 0.64 for a 95% confidence interval [S1, unofficial].
*   **Strengths:** Explicit reconstruction creates sharper images with higher levels of detail in novel-view prediction [S1, unofficial]. It provides more control in relighting (light color, brightness, position) and re-texturing tasks [S1, unofficial].
*   **Limitations:** Direct minimization without regularization leads to noisy results [S1, unofficial].
*   **When to use:** When high-resolution (512x512) reconstruction, explicit 3D geometry, and detailed control over lighting and texture are required, particularly for tasks like out-of-plane rotation and re-texturing [S1, unofficial].

## Background
This method is part of the RenderNet architecture, used for novel-view synthesis, relighting, and generalization tasks [S1, unofficial]. It builds on the concept of using a pre-trained 3D auto-encoder as a shape prior, similar to the TL-embedding network [S1, unofficial].

## Sources
[S1] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
