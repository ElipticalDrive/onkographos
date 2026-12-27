# Last Layer Re-training

Also called: Instant NeRF Editing, Last Layer Fine-tuning

## Overview
Last Layer Re-training is a technique for instantly propagating a color edit from a single user-provided view to an entire pre-trained Neural Radiance Field (NeRF) by selectively retraining only the final layer of the color Multi-Layer Perceptron (MLP) [S1]. It distinguishes itself from full MLP retraining by preserving existing view-dependent information and drastically reducing the number of parameters requiring modification [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model (specifically the color MLP $MLP_c$ and density MLP $MLP_\sigma$) and a single edited view image $I_{edit} \in \mathbb{R}^{W \times H \times 3}$ [S1].
*   **Output:** An updated NeRF model with modified color parameters that reflects the edit across all views [S1].

**Data Structures and Layout:**
The color MLP $MLP_c$ takes as input the concatenation of position-based features and view direction encoding [S1].
1.  **Position Features ($f_x$):** For Instant-NGP style implementations, this is a concatenation of multi-resolution hash grid features: $f_x = \{f_{x,0} \oplus f_{x,1} \oplus \dots \oplus f_{x,L}\}$ [S1].
2.  **View Direction Encoding ($\gamma(\theta)$):** A positional encoding of the view direction $\theta$ [S1].
3.  **Hidden Vector ($h_{x,\theta}$):** The output of the penultimate layer of the color MLP, which depends on both position $x$ and view direction $\theta$ [S1].
4.  **Last Layer Parameters ($\phi'_{last}$):** The weights and biases of the final linear layer mapping $h_{x,\theta}$ to color [S1].

**Algorithm Steps:**
1.  **Freeze Pre-trained Weights:** Keep all parameters of the pre-trained NeRF fixed, including the density MLP and all layers of the color MLP except the last one [S1].
2.  **Initialize Last Layer:** Initialize a new set of parameters $\phi'_{last}$ for the last layer of the color MLP [S1].
3.  **Forward Pass:** For each pixel $ij$ in the edited image $I_{edit}$: Cast a ray and perform volume rendering to obtain the hidden vector $h_{x,\theta}$ at the sampled points [S1]. Compute the new color prediction $c'_{x,\theta}$ using the last layer:
    $$MLP_{last}(h_{x,\theta}, \phi'_{last}) = c'_{x,\theta}$$
    where $c'_{x,\theta}$ is the predicted color [S1].
4.  **Loss Calculation:** Compute the Mean Squared Error (MSE) loss between the volume-rendered color $C'_{ij}$ and the original RGB value from the training image $C_{ij}$ [S1]:
    $$L = \sum \|C_{ij} - C'_{ij}\|^2$$
5.  **Optimization:** Update $\phi'_{last}$ using the Adam optimizer to minimize $L$ [S1].
6.  **Iteration:** Repeat steps 3-5 for 200 iterations per scene [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** 0.01 (constant) [S1].
*   **Iterations:** 200 iterations per scene [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def last_layer_retraining(pretrained_model, edited_image, num_iterations=200, lr=0.01):
    # 1. Freeze pre-trained weights
    for param in pretrained_model.parameters():
        param.requires_grad = False
    # 2. Initialize last layer parameters phi'_last
    last_layer = pretrained_model.color_mlp[-1]
    for param in last_layer.parameters():
        param.requires_grad = True

    # 3-6. Iterative optimization
    for _ in range(num_iterations):
        total_loss = 0.0
        for y in range(edited_image.shape[0]):
            for x in range(edited_image.shape[1]):
                # Cast ray for pixel (x, y)
                ray_origin, ray_direction = generate_camera_ray(x, y, edited_image.shape)
                # Sample points along ray
                samples = sample_points_along_ray(ray_origin, ray_direction, num_samples=128)
                # Volume rendering to get C'_{ij} and collect h_{x,theta}
                rendered_color = 0.0
                accumulated_alpha = 0.0
                last_layer_inputs = []
                for sample in samples:
                    # Position features: f_x = {f_{x,0} ⊕ ... ⊕ f_{x,L}}
                    pos_feat = concatenate_hash_grids(pretrained_model.hash_grids, sample.position)
                    # View direction encoding
                    view_enc = positional_encoding(ray_direction)
                    # Forward through frozen layers to get penultimate output h_{x,theta}
                    h = mlp_forward_frozen(pretrained_model.frozen_weights, pos_feat, view_enc)
                    # Compute density
                    density = compute_density(sample.position, pretrained_model.density_mlp)
                    # Compute volume weight
                    weight = compute_volume_weight(density, sample.t_near, sample.t_far)
                    # Apply last layer: c'_{x,theta} = MLP_last(h_{x,theta}, phi'_last)
                    color = linear_forward(h, last_layer.weight, last_layer.bias)
                    # Accumulate for volume rendering
                    rendered_color += weight * color
                    accumulated_alpha += weight
                    last_layer_inputs.append(h)
                # Compute loss: L = sum ||C_{ij} - C'_{ij}||^2
                target_color = edited_image[y, x]
                pixel_loss = sum((target_color - rendered_color) ** 2)
                total_loss += pixel_loss
        # Update last layer parameters
        adam_step(last_layer.parameters(), lr, total_loss)
    return pretrained_model

# Helper definitions
def generate_camera_ray(x, y, image_shape):
    # Standard pinhole camera projection
    return (origin, direction)

def sample_points_along_ray(origin, direction, num_samples):
    # Uniform sampling along ray segment
    return [Sample(position=origin + t * direction, t_near=t, t_far=t+dt) for t in linspace(t_min, t_max, num_samples)]

def concatenate_hash_grids(grids, position):
    return concat([grid.lookup(position) for grid in grids])

def positional_encoding(direction):
    # Standard sine/cosine frequency mapping
    return concat([sin(2**i * pi * direction), cos(2**i * pi * direction) for i in range(levels)])

def mlp_forward_frozen(weights, pos_feat, view_enc):
    # Standard linear + activation forward pass through frozen layers
    x = concat(pos_feat, view_enc)
    for layer in weights[:-1]:
        x = activation(linear_forward(x, layer.weight, layer.bias))
    return x

def compute_density(position, density_mlp):
    return exp(density_mlp(position))

def compute_volume_weight(density, t_near, t_far):
    dt = t_far - t_near
    alpha = 1.0 - exp(-density * dt)
    return alpha

def linear_forward(x, weight, bias):
    return x @ weight.T + bias

def adam_step(parameters, lr, loss):
    # Standard Adam optimizer update step
    for param in parameters:
        param.grad = autograd(loss, param)
        param.data -= lr * param.grad
```

**Edge Cases and Pitfalls:**
*   **Color Bleeding:** Since the color MLP encodes global information, retraining only the last layer may cause edits to propagate to undesired regions if not constrained [S1]. This is addressed by introducing a 3D segmentation step to selectively apply edits only in target regions [S1].
*   **View-Dependent Effects:** Naive retraining of the full MLP can destroy view-dependent effects like specularities [S1]. By freezing the earlier layers, this method preserves the pre-trained view-dependent features, ensuring multi-view consistency for such effects [S1].

## Subtopics

### [IReNe](13549-irene.md)
IReNe is a method for instant 360-degree recoloring of pre-trained Neural Radiance Fields (NeRFs) using a single user-edited image. It addresses the limitations of prior methods by preventing color bleeding at object boundaries and ensuring multi-view consistency for view-dependent effects, such as specularities. Unlike ICE-NeRF, which suffers from color bleeding, or Palette-NeRF, which requires hours to train, IReNe achieves high-quality edits rapidly by selectively fine-tuning only the diffuse neurons in the last layer of the color MLP.

## Operating characteristics
*   **Time Complexity:** Significantly faster than full NeRF retraining because only the last layer parameters are updated, drastically reducing the number of parameters requiring modification [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Trained on a single NVIDIA RTX 3090 GPU using 200 iterations with a constant learning rate of 0.01 [S1].
*   **Strengths:** Preserves view-dependent effects (specularities) by freezing earlier layers, and restricts edits to target regions using a lightweight 3D segmentation step [S1].
*   **Limitations:** Edits may propagate to undesired regions if the segmentation constraint is omitted [S1].
*   **When to use:** When instant, interactive recoloring of a NeRF is required and view-dependent effects must be preserved [S1].
*   **When not to use:** Not given in the sources.

## Background
Last Layer Re-training was introduced in the context of the IReNe (Instant Recoloring of Neural Radiance Fields) method by Mazzucchelli et al. in 2024 [S1]. It addresses the need for near real-time NeRF editing, overcoming the limitations of prior methods that were either too slow or suffered from visual artifacts like color bleeding [S1]. The method leverages the observation that neuron activations in the last layer of the color MLP show strong evidence of local color coherence, allowing for effective editing through last-layer optimization [S1].

## Sources
[S1] IReNe: Instant Recoloring of Neural Radiance Fields, https://openaccess.thecvf.com/content/CVPR2024/papers/Mazzucchelli_IReNe_Instant_Recoloring_of_Neural_Radiance_Fields_CVPR_2024_paper.pdf, fetched 2026-10-29
