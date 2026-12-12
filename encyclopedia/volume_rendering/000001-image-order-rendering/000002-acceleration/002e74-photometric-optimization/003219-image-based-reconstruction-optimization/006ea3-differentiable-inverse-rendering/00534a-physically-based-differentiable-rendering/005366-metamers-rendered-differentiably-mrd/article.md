# Metamers Rendered Differentiably (MRD)


## Overview
Metamers Rendered Differentiably (MRD) is a method that uses physically based differentiable rendering (PBDR) to probe vision models' implicit understanding of generative 3D scene properties by searching for 3D scene parameters that are physically different but produce the same model activation (model metamers) [S1, unofficial]. Unlike pixel-based gradient ascent methods that directly adjust image pixels, MRD optimizes physical scene parameters, ensuring reconstructions are grounded in physical descriptions and allowing decomposition of model activations into specific physical causes [S1, unofficial]. It builds on [Physically Based Differentiable Rendering](14937-physically-based-differentiable-rendering.md) to handle the complex gradients required for inverse rendering of 3D geometry and materials.

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\pi$: Target scene parameters (e.g., geometry, material, lighting) defining the ground-truth scene [S1, unofficial].
    *   $NN(\cdot)$: A frozen neural network used to extract latent representations from rendered images [S1, unofficial].
    *   $f(\cdot)$: A physically based differentiable rendering function that maps scene parameters to rendered views [S1, unofficial].
    *   Camera positions sampled on the unit sphere [S1, unofficial].
*   **Outputs:**
    *   $\pi^*$: Optimized scene parameters that constitute a model metamer (physically different from $\pi$ but yielding similar latent activations) [S1, unofficial].

**Data Structures:**
*   Scene parameters $\pi$ and $\pi'$ are represented as vectors or structured objects containing geometry (e.g., mesh vertices, shape primitives), material properties (e.g., BSDF parameters), and lighting configurations [S1, unofficial].
*   Latent representations $z$ and $z'$ are vectors output by the frozen network $NN$ [S1, unofficial].

**Numbered Steps:**
1.  **Reference Rendering:** Sample camera positions on the unit sphere. Render a set of views for the target scene using the differentiable rendering function $f(\pi)$ with known parameters $\pi$ [S1, unofficial].
2.  **Initialization:** Initialize a new scene from a different state $\pi'$ (e.g., a different shape or material configuration) [S1, unofficial].
3.  **Candidate Rendering:** Render the initialized scene using $f(\pi')$ from the same camera positions [S1, unofficial].
4.  **Feature Extraction:** Pass both sets of rendered images through the frozen neural network $NN(\cdot)$ to obtain latent representations $z = NN(f(\pi))$ and $z' = NN(f(\pi'))$ [S1, unofficial].
5.  **Loss Computation:** Compute the optimization objective as the distance (e.g., mean squared error) between the latent representations $z$ and $z'$, rather than between raw pixels [S1, unofficial].
6.  **Gradient Backpropagation:** Compute the gradient of the latent loss with respect to the scene parameters $\pi'$ and backpropagate through the differentiable renderer $f$ [S1, unofficial].
7.  **Parameter Update:** Update the target scene parameters $\pi'$ using gradient descent while holding other parameters (e.g., lighting) constant if only specific properties (like geometry) are being probed [S1, unofficial].
8.  **Convergence Check:** Repeat steps 3-7 until convergence or a maximum iteration count is reached. The resulting $\pi'$ is a model metamer if it is physically distinct from $\pi$ but yields equivalent latent activations [S1, unofficial].

**Formulas:**
The loss is defined as the distance between latent representations:
$$
\mathcal{L}(z, z') = \| z - z' \|^2
$$
where $z = NN(f(\pi))$ and $z' = NN(f(\pi'))$ [S1, unofficial].

The gradient is computed with respect to the optimized scene parameters $\pi'$:
$$
\frac{\partial \mathcal{L}(z, z')}{\partial \pi'}
$$
This gradient is used to update $\pi'$ via gradient descent [S1, unofficial].

**Parameters:**
*   $\pi$: Target scene parameters (geometry, material, lighting) [S1, unofficial].
*   $\pi'$: Initialized scene parameters to be optimized [S1, unofficial].
*   $NN(\cdot)$: Frozen neural network (e.g., CLIP, DINO, ResNet-50, LPIPS) [S1, unofficial].
*   $f(\cdot)$: Physically based differentiable rendering function [S1, unofficial].

**Pitfalls:**
*   Discontinuities arising from changes in lighting or geometric edges can interfere with or bias gradients, making convergence challenging [S1, unofficial].
*   The method requires a robust PBDR implementation that correctly handles these discontinuities, as standard automatic differentiation may yield physically incorrect gradients [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mrd_optimize(target_params, frozen_network, renderer, camera_positions, learning_rate, max_iterations):
    """
    Optimizes scene parameters to find a model metamer.
    
    Args:
        target_params: Known parameters pi of the ground-truth scene.
        frozen_network: NN(·) frozen neural network for feature extraction.
        renderer: f(·) physically based differentiable rendering function.
        camera_positions: List of camera positions on the unit sphere.
        learning_rate: Step size for gradient descent.
        max_iterations: Maximum number of optimization steps.
        
    Returns:
        optimized_params: Optimized parameters pi' constituting a model metamer.
    """
    # Step 2: Initialize new scene parameters pi'
    # [G] Initialization strategy not specified in sources; typically random or 
    # from a different shape class (e.g., sphere instead of dragon).
    current_params = initialize_random_scene(target_params)
    
    # Step 1: Render reference views for ground-truth scene
    # [G] Assumes renderer returns a batch of images or features directly.
    reference_images = renderer(target_params, camera_positions)
    reference_latents = frozen_network(reference_images)
    
    for iteration in range(max_iterations):
        # Step 3: Render candidate views
        candidate_images = renderer(current_params, camera_positions)
        
        # Step 4: Extract latent representations
        candidate_latents = frozen_network(candidate_images)
        
        # Step 5: Compute loss between latents
        # [G] Using Mean Squared Error as per source description.
        loss = mean_squared_error(reference_latents, candidate_latents)
        
        # Step 6: Compute gradient and backpropagate
        # [G] Assumes automatic differentiation framework (e.g., PyTorch, JAX)
        # is used with the differentiable renderer.
        gradients = compute_gradients(loss, current_params)
        
        # Step 7: Update parameters
        # [G] Simple gradient descent update.
        current_params = current_params - learning_rate * gradients
        
        # Optional: Check for convergence or metamer criteria
        if iteration % 100 == 0:
            print(f"Iteration {iteration}, Loss: {loss}")
            
    return current_params
```

## Operating characteristics
*   **Time Complexity:** High, due to the need for physically based differentiable rendering (PBDR) which involves path tracing or similar global illumination algorithms, combined with backpropagation through the neural network [S1, unofficial].
*   **Memory Complexity:** Depends on the resolution of rendered images and the size of the neural network's latent space [S1, unofficial].
*   **Strengths:**
    *   Enables targeted probing of a neural network’s understanding of specific scene properties (e.g., shape vs. material) by separating physical causes [S1, unofficial].
    *   Reconstructions are grounded in physical scene descriptions, allowing for meaningful analysis of model invariance or equivalence classes [S1, unofficial].
*   **Limitations:**
    *   Computationally expensive and slow compared to local illumination techniques [S1, unofficial].
    *   Susceptible to gradient bias from geometric and lighting discontinuities [S1, unofficial].
    *   Convergence can be challenging due to the non-convex nature of the optimization landscape [S1, unofficial].
*   **When to use:** When investigating how vision models (e.g., CLIP, DINO, ResNet) implicitly represent 3D properties like shape or material appearance [S1, unofficial].
*   **When not to use:** When real-time performance is required or when the goal is standard image reconstruction rather than model probing [S1, unofficial].

## Background
*   **Origin:** Introduced by Benjamin Beilharz and Thomas S. A. Wallis from the Perception Lab, Centre for Cognitive Science, Technical University of Darmstadt, and the Center for Mind, Brain and Behavior (CMBB) [S1, unofficial].
*   **Paper:** "MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding" (arXiv:2512.12307v5, July 30, 2026) [S1, unofficial].
*   **History:** The method addresses the difficulty of understanding and explaining the representations of deep learning models, which are typically trained on 2D inputs but are assumed to develop implicit 3D scene representations [S1, unofficial]. It builds on advances in physically based differentiable rendering (PBDR) using tools like Mitsuba3 and nvdiffrast [S1, unofficial].
*   **Usage:** Applied to probe vision models (CLIP, DINO, ResNet-50, ResNet-50-SIN, LPIPS) for 3D scene understanding, specifically investigating material appearance (BSDF) and shape recovery [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
