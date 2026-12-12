# Last Layer Re-training

Also called: Instant NeRF Editing, Last Layer Fine-tuning

## Overview
Last Layer Re-training is a technique for instantly propagating a color edit from a single user-provided view to an entire pre-trained Neural Radiance Field (NeRF) by selectively fine-tuning only the final layer of the color Multi-Layer Perceptron (MLP) [S1]. It addresses the computational cost and visual artifacts (such as color bleeding and loss of view-dependent effects) associated with full model retraining [S1]. Unlike full retraining, which modifies all parameters and risks overwriting existing geometric or view-dependent information, this method preserves the pre-trained feature representations while adapting only the color mapping [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model (specifically its color MLP weights $\phi_c$ and density MLP weights $\phi_\sigma$) and a single edited image $I_{edit} \in \mathbb{R}^{W \times H \times 3}$ representing the desired color change in one view [S1].
*   **Output:** Updated NeRF parameters where the color MLP's last layer weights $\phi'_{last}$ are optimized to match the edited image, while the rest of the network remains frozen [S1].

**Data Structures and Layout:**
The color MLP takes as input the concatenation of multiresolution hash grid features $f_x$ and a view direction encoding $\gamma(\theta)$ [S1]. The features $f_x$ are formed by concatenating features from $L$ resolution levels:
$$ f_x = \{f_{x,0} \oplus f_{x,1} \oplus \dots \oplus f_{x,L}\} $$
where $\oplus$ denotes concatenation [S1]. The MLP structure consists of a penultimate layer producing a hidden vector $h_{x,\theta}$ (dependent on position $x$ and view direction $\theta$) and a final linear layer mapping $h_{x,\theta}$ to the output color $c_{x,\theta}$ [S1].

**Algorithm Steps:**
1.  **Freeze Pre-trained Weights:** Keep the density MLP weights $\phi_\sigma$ and all layers of the color MLP except the last one fixed. Specifically, the penultimate layer output $h_{x,\theta}$ is computed using the original pre-trained weights [S1].
2.  **Initialize Last Layer:** Initialize the new last layer weights $\phi'_{last}$ (typically by copying the original last layer weights or initializing randomly, though the source implies direct optimization of $\phi'_{last}$) [S1].
3.  **Forward Pass (Rendering):** For each pixel $(i,j)$ in the edited image $I_{edit}$, render the color $C'_{ij}$ using the volume rendering integral with the frozen pre-trained features and the current $\phi'_{last}$ [S1]. The color prediction is given by:
    $$ C'_{ij} = MLP_{last}(h_{x,\theta}, \phi'_{last}) $$
    where $h_{x,\theta}$ is the output of the penultimate layer for the ray corresponding to pixel $(i,j)$ [S1].
4.  **Loss Computation:** Calculate the Mean Squared Error (MSE) between the rendered color $C'_{ij}$ and the target edited color $C_{ij}$ from $I_{edit}$ [S1]:
    $$ L = \sum_{i,j} \| C_{ij} - C'_{ij} \|^2 $$
    where $C_{ij}$ is the original RGB value from the training image (the edited view) [S1].
5.  **Backward Pass and Update:** Compute gradients $\nabla_{\phi'_{last}} L$ and update $\phi'_{last}$ using the Adam optimizer [S1].
6.  **Iteration:** Repeat steps 3-5 for a fixed number of iterations [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** 0.01 (constant) [S1].
*   **Iterations:** 200 iterations per scene [S1].
*   **Hardware:** Single NVIDIA RTX 3090 GPU [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def last_layer_retraining(pretrained_nerf, edited_image, iterations=200, lr=0.01):
    """
    Retrains only the last layer of the color MLP to match an edited view.
    
    Args:
        pretrained_nerf: Object containing frozen MLP weights and feature grids.
        edited_image: Tensor of shape (H, W, 3) representing the target color edit.
        iterations: Number of optimization steps.
        lr: Learning rate for Adam optimizer.
        
    Returns:
        updated_nerf: NeRF object with updated last layer weights.
    """
    # Extract the frozen penultimate layer output function
    # h(x, theta) depends on position x and view direction theta
    get_penultimate_output = pretrained_nerf.get_penultimate_layer_output
    
    # Initialize new last layer weights (copy from original or random)
    # In IReNe, this is the only set of parameters being optimized
    last_layer_weights = pretrained_nerf.color_mlp.last_layer.weights.clone()
    last_layer_weights.requires_grad = True
    
    # Create optimizer for the last layer only
    optimizer = torch.optim.Adam([last_layer_weights], lr=lr)
    
    # Rendered image tensor to store results during training
    # Shape: (H, W, 3)
    rendered_image = torch.zeros_like(edited_image)
    
    for step in range(iterations):
        optimizer.zero_grad()
        
        # Render the scene using the frozen pre-trained features and current last layer weights
        # This involves sampling rays for each pixel (i, j) in the edited image
        # and computing the volume rendering integral.
        # The color for each ray is computed as:
        # C' = MLP_last(h(x, theta), last_layer_weights)
        
        # Note: The exact rendering loop depends on the specific differentiable renderer
        # implementation (e.g., Instant-NGP). Here we assume a function that
        # renders the current parameters to an image.
        rendered_image = render_image(
            get_penultimate_output, 
            last_layer_weights, 
            edited_image.shape
        )
        
        # Compute MSE loss between rendered image and edited image
        loss = torch.mean((rendered_image - edited_image) ** 2)
        
        # Backward pass
        loss.backward()
        
        # Update last layer weights
        optimizer.step()
        
    # Return the updated NeRF structure with the new last layer weights
    updated_nerf = pretrained_nerf
    updated_nerf.color_mlp.last_layer.weights = last_layer_weights.detach()
    return updated_nerf
```

**Edge Cases and Pitfalls:**
*   **Color Bleeding:** Since the color MLP encodes global information, modifying only the last layer can cause edits to propagate to undesired regions of the scene [S1]. The source notes that IReNe addresses this with a "Soft 3D Segmentation" step (Section 4.3), but the core Last Layer Re-training method itself does not include this segmentation logic [S1].
*   **View-Dependent Effects:** Naive full retraining can destroy existing view-dependent effects (e.g., specularities) [S1]. By freezing the earlier layers, this method preserves the pre-trained view-dependent information encoded in the penultimate layer outputs $h_{x,\theta}$ [S1].
*   **Single View Ambiguity:** The edit is based on a single view, which may lead to inconsistencies in other views if not constrained by the pre-trained geometry/features [S1].

## Subtopics

### [IReNe](13549-irene.md)
A specific implementation of Last Layer Re-training that adds soft 3D segmentation to prevent color bleeding and ensures multi-view consistency for view-dependent effects, achieving edits in under 5 seconds.

## Operating characteristics
*   **Time Complexity:** Significantly faster than full NeRF retraining because only the last layer parameters are optimized, reducing the number of parameters requiring modification [S1].
*   **Memory Complexity:** Low, as it does not require storing gradients for the entire network, only the last layer [S1].
*   **Performance:** Achieves high-quality edits in under 5 seconds per scene on a single NVIDIA RTX 3090 GPU [S1].
*   **Strengths:** Preserves existing view-dependent information (specularities) and geometric consistency from the pre-trained model; rapid editing speed [S1].
*   **Limitations:** May cause color bleeding into unedited regions if not combined with segmentation techniques; quality depends on the quality of the pre-trained feature representations [S1].
*   **When to use:** When instant recoloring of a pre-trained NeRF is required, and preserving view-dependent effects is important.
*   **When not to use:** When the edit requires significant geometric changes or when the pre-trained model's feature representations are insufficient to support the desired color change without artifacts.

## Background
Last Layer Re-training was introduced in the context of Instant NeRF Editing, specifically in the IReNe method [S1]. It was proposed to overcome the limitations of prior methods like ICE-NeRF (which suffers from color bleeding) and Palette-NeRF (which requires hours to train) [S1]. The method leverages the observation that neuron activations in the last layer of the color MLP show strong evidence of similar color patterns in 3D space, allowing for effective color propagation by only updating the final mapping [S1].

## Sources
[S1] IReNe: Instant Recoloring of Neural Radiance Fields, https://openaccess.thecvf.com/content/CVPR2024/papers/Mazzucchelli_IReNe_Instant_Recoloring_of_Neural_Radiance_Fields_CVPR_2024_paper.pdf, fetched 2026-10-29
