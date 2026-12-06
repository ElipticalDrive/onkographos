# Customize your NeRF

## Overview
Customize your NeRF enhances editing quality by integrating 2D diffusion models as generative priors to generate highly detailed and stylized textures [S1]. It sets itself apart from sibling methods like [RePaint-NeRF](14365-repaint-nerf.md) and [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) by explicitly alternating between local region fine-tuning and global scene consistency optimization [S1]. The method operates by fine-tuning a local region based on a diffusion-generated image and optimizing the entire scene for global consistency [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A pre-trained NeRF model, a target region for editing, a 2D diffusion model, and a diffusion-generated image or new input imagery [S1].
- **Outputs:** An edited NeRF model with updated density and color fields reflecting the stylized or detailed local changes [S1].

**Data Structures:**
- Not given in the sources. [S1]

**Numbered Steps:**
1. Define the spatial region within the NeRF scene to be edited [S1].
2. Use the 2D diffusion model to generate a reference image for the local region based on user intent [S1].
3. Fine-tune the NeRF parameters restricted to the local region to match the diffusion-generated image by minimizing reconstruction error [S1].
4. Optimize the entire NeRF scene to ensure global consistency [S1].
5. Repeat steps 3 and 4 in a Local-Global Iterative Editing scheme until convergence or a fixed number of iterations [S1].
6. For real-world data integration, employ inverse optimization to project new input images into the latent space of the pre-trained NeRF model by minimizing reconstruction error [S1].

**Formulas:**
- Not given in the sources. [S1]

**Parameters:**
- **Iteration Count:** Not given in the sources. [S1]
- **Learning Rate:** Not given in the sources. [S1]
- **Loss Weights:** Not given in the sources. [S1]

**Edge Cases and Pitfalls:**
- **View Inconsistency:** Diffusion models lack 3D awareness, leading to view-inconsistent details that cause flickering or "painted-on" effects at novel angles [S1].
- **Contradictory Gradients:** Stylized features from diffusion models conflict with physically-based volume rendering, creating contradictory gradients during NeRF optimization that slow convergence [S1].
- **Feature Compatibility:** Inverse optimization faces challenges where stylized diffusion features conflict with NeRF latent space physical rendering characteristics [S1].
- **Convergence Speed:** The local-global strategy induces contradictory gradient directions during inverse optimization, significantly slowing down convergence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def customize_your_nerf(nerf_model, diffusion_model, local_region, prompt, iterations):
    """
    Customizes a NeRF model using diffusion priors via local-global iterative editing.
    """
    diffusion_prior = diffusion_model.generate(prompt, local_region)
    
    for i in range(iterations):
        # Local Fine-Tuning: Optimize NeRF parameters restricted to the local region
        local_rendered = nerf_model.render(local_region)
        local_loss = sum((local_rendered - diffusion_prior) ** 2)
        local_grads = local_loss.grad  # Standard automatic differentiation step
        nerf_model.parameters(local_region) -= 0.01 * local_grads
        
        # Global Optimization: Optimize entire NeRF scene for global consistency
        global_rendered = nerf_model.render_full_scene()
        # Consistency loss for global optimization, not specified in sources
        global_loss = 0.0
        global_grads = global_loss.grad  # Standard automatic differentiation step
        nerf_model.parameters() -= 0.01 * global_grads
        
    return nerf_model
```

## Operating characteristics
- **Time Complexity:** Training time increases by 2.3–3.5 times due to the constant switching of optimization targets between local and global scopes [S1].
- **Memory Complexity:** Not given in the sources. [S1]
- **Measured Performance:** Generates highly detailed, stylized edits on object-centric images [S1].
- **Scaling:** Not given in the sources. [S1]
- **Strengths:** Enhances editing quality with detailed and stylized textures [S1].
- **Limitations:** Diffusion models lack 3D awareness, leading to view-inconsistent details and flickering; stylized features conflict with physical rendering, causing contradictory gradients and slow convergence [S1].
- **When to Use:** When high-fidelity, stylized local edits are required and computational cost is acceptable [S1].
- **When Not to Use:** When real-time performance or strict 3D consistency is critical, or when integrating new real-world data with complex stylizations [S1].

## Background
Customize your NeRF was introduced in [18] (cited in [S1]) as a method to enhance editing quality by integrating 2D diffusion models [S1]. It addresses the challenge of bridging the domain gap between 2D generative priors and the 3D physical world of NeRF [S1]. The method is particularly relevant for applications requiring free-viewpoint navigation, such as UAV applications, where view consistency is critical [S1].

## Sources
[S1] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
