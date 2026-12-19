# Neural Radiosity

Also called: Full-gradient method, Residual-based optimization

## Overview
Neural Radiosity is a method for solving the rendering equation by representing the outgoing radiance field as a neural network and optimizing its parameters by minimizing the squared norm of the rendering equation's residual [S1, S3, unofficial]. Unlike differentiable path tracing which computes gradients via backpropagation through a stochastic simulation graph, Neural Radiosity treats the radiance field as a direct function approximation problem [S3, unofficial]. It distinguishes itself from semi-gradient variants by including the partial derivative of the right-hand side (RHS) in the gradient update, which pulls the RHS towards the left-hand side (LHS) but introduces bias and high variance [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene geometry (meshes), material properties (BRDF $f_r$, emission $E$), and initial network parameters $\theta$ [S2, S3, unofficial].
*   **Output:** Optimized network parameters $\theta^*$ representing the radiance field $L_\theta(x, \omega_o)$ [S1, S3, unofficial].

**Data Structures:**
*   **Neural Network:** A Multi-Layer Perceptron (MLP) with parameters $\theta$ [S3, unofficial].
    *   **Architecture:** Typically 6 fully-connected layers with 512 neurons per hidden layer [S3, unofficial].
    *   **Inputs:** Surface location $x$, outgoing direction $\omega_o$, surface normal, diffuse reflectance, specular reflectance [S3, unofficial].
    *   **Auxiliary Data:** Multi-resolution learnable feature vectors stored in sparse grids (e.g., hash grids) to capture high-frequency details [S1, S3, unofficial].
*   **Scene Representation:** Union of all scene vertices $V$ and triangular faces [S1, unofficial].

**Formulas:**
The rendering equation residual $r_\theta(x, \omega_o)$ is defined as the difference between the LHS (outgoing radiance) and RHS (emission + reflected radiance) [S1, S3, unofficial]:

$$ r_\theta(x, \omega_o) = \partial_p L_\theta(x, \omega_o) - \partial_p E(x, \omega_o) - \int_{H^2} f_r(x, \omega_i, \omega_o) \partial_p L_\theta(x'(x, \omega_i), -\omega_i) (n \cdot \omega_i) d\omega_i $$

where:
*   $L_\theta(x, \omega_o)$ is the neural network prediction [S1, S3, unofficial].
*   $E(x, \omega_o)$ is the emitted radiance [S1, S3, unofficial].
*   $f_r$ is the BRDF [S1, S3, unofficial].
*   $x'(x, \omega_i)$ is the closest surface intersection of the ray from $x$ in direction $\omega_i$ [S1, S3, unofficial].
*   $H^2$ is the hemisphere of incoming directions [S1, S3, unofficial].
*   $\partial_p$ denotes the derivative with respect to scene parameters $p$ for inverse rendering; for forward radiosity, $\partial_p$ is omitted or set to 1 [S3, unofficial].

The loss function $\mathcal{L}(\theta)$ is the squared $L_2$ norm of the residual integrated over the scene surface $M$ and hemisphere $H^2$ [S3, unofficial]:

$$ \mathcal{L}(\theta) = \| r_\theta(x, \omega_o) \|_2^2 = \int_M \int_{H^2} r_\theta(x, \omega_o)^2 d\omega_o dx $$

**Numbered Steps:**
1.  **Initialize:** Set network parameters $\theta$ and learning rate $\eta$ [S2, unofficial].
2.  **Sample:** For each iteration, sample $N$ location vectors $\{x_j\}_{j=1}^N$ uniformly on scene meshes and $N$ outgoing directions $\{\omega_{o,j}\}_{j=1}^N$ uniformly over the hemisphere (or sphere for two-sided BSDFs) [S2, S3, unofficial].
3.  **Sample Incident Directions:** For each sample $(x_j, \omega_{o,j})$, sample $M$ incident directions $\{\omega_{i,j,k}\}_{k=1}^M$ uniformly over the hemisphere [S2, unofficial].
4.  **Evaluate Residual:** Compute the residual $r_\theta(x_j, \omega_{o,j})$ using Monte Carlo integration for the integral term [S1, S3, unofficial]:
    $$ r_\theta(x_j, \omega_{o,j}) \approx \partial_p L_\theta(x_j, \omega_{o,j}) - \partial_p E(x_j, \omega_{o,j}) - \frac{1}{M} \sum_{k=1}^M \frac{f_r(x_j, \omega_{i,j,k}, \omega_{o,j}) \partial_p L_\theta(x'(x_j, \omega_{i,j,k}), -\omega_{i,j,k})}{p(\omega_{i,j,k})} $$
    *Note: In the baseline forward case, $\partial_p$ is omitted, yielding $r_\theta = L_\theta - E - \text{Integral}$ [S3, unofficial].*
5.  **Compute Loss:** Estimate the loss using the Monte Carlo estimator [S3, unofficial]:
    $$ \mathcal{L}(\theta) \approx \frac{1}{N} \sum_{j=1}^N \frac{r_\theta(x_j, \omega_{o,j})^2}{p(x_j, \omega_{o,j})} $$
6.  **Compute Gradient:** Calculate the gradient $\nabla_\theta \mathcal{L}(\theta)$ [S3, unofficial]:
    $$ \nabla_\theta \mathcal{L}(\theta) \approx \frac{1}{N} \sum_{j=1}^N \frac{2 r_\theta(x_j, \omega_{o,j}) \nabla_\theta r_\theta(x_j, \omega_{o,j})}{p(x_j, \omega_{o,j})} $$
    where $\nabla_\theta r_\theta$ involves the gradient of the LHS and the gradient of the RHS integral [S3, unofficial]:
    $$ \nabla_\theta r_\theta(x_j, \omega_{o,j}) = \nabla_\theta (\partial_p L_\theta(x_j, \omega_{o,j})) - \frac{1}{M} \sum_{k=1}^M \frac{f_r(x_j, \omega_{i,j,k}, \omega_{o,j}) \nabla_\theta (\partial_p L_\theta(x'(x_j, \omega_{i,j,k}), -\omega_{i,j,k}))}{p(\omega_{i,j,k})} $$
7.  **Update:** Update parameters using gradient descent: $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}(\theta)$ [S2, unofficial].
8.  **Repeat:** Until convergence [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_surface_and_directions(scene, N):
    """Uniformly samples N surface locations and outgoing directions."""
    x_samples = [scene.sample_surface() for _ in range(N)]
    omega_o_samples = [sample_hemisphere() for _ in range(N)]
    return x_samples, omega_o_samples

def sample_hemisphere():
    """Samples a direction uniformly over the unit hemisphere."""
    # Standard uniform hemisphere sampling [G]
    u1, u2 = random.uniform(0, 1), random.uniform(0, 1)
    r = math.sqrt(u1)
    theta = 2 * math.pi * u2
    return (r * math.cos(theta), r * math.sin(theta), math.sqrt(1 - u1))

def neural_radiosity_optimization(scene, network, num_iterations, learning_rate, num_samples, num_incident_samples):
    """
    Optimizes neural network parameters to minimize the rendering equation residual.
    
    Args:
        scene: Object containing geometry (meshes), materials (BRDF, emission).
        network: Neural network model L_theta(x, omega_o).
        num_iterations: Total training steps.
        learning_rate: Step size for gradient descent.
        num_samples: Number of surface/direction samples per iteration (N).
        num_incident_samples: Number of incident direction samples per surface sample (M).
        
    Returns:
        network: Optimized network parameters.
    """
    # 1. Initialize parameters
    # network.parameters are initialized randomly or via Xavier/He init [G]
    
    for iteration in range(num_iterations):
        loss_sum = 0.0
        grad_sum = None
        
        # 2. Sample locations and outgoing directions
        x_samples, omega_o_samples = sample_surface_and_directions(scene, num_samples)
        pdf_surface = 1.0 / scene.total_surface_area()  # Uniform surface PDF [G]
        
        for j in range(num_samples):
            x_j = x_samples[j]
            omega_o_j = omega_o_samples[j]
            
            # 3. Sample incident directions
            omega_i_samples = [sample_hemisphere() for _ in range(num_incident_samples)]
            pdf_incident = 1.0 / (2.0 * math.pi)  # Uniform hemisphere PDF [G]
            
            # 4. Evaluate Residual r_theta(x_j, omega_o_j)
            # LHS: Predicted outgoing radiance
            L_lhs = network.forward(x_j, omega_o_j)
            
            # Emission term
            E_term = scene.get_emission(x_j, omega_o_j)
            
            # RHS Integral: Reflected radiance
            reflected_radiance_sum = 0.0
            grad_reflected_sum = None
            
            for k in range(num_incident_samples):
                omega_i_k = omega_i_samples[k]
                
                # Ray intersection
                x_prime = scene.ray_intersect(x_j, omega_i_k)
                
                # BRDF evaluation
                f_r = scene.get_brdf(x_j, omega_i_k, omega_o_j)
                
                # Incident radiance query (recursive network call)
                L_incident = network.forward(x_prime, -omega_i_k)
                
                # Contribution to integral: f_r * L_theta(x', -omega_i) / pdf
                contribution = (f_r * L_incident) / pdf_incident
                reflected_radiance_sum += contribution
                
                # Gradient of the RHS term w.r.t network parameters
                grad_L_incident = network.backward(x_prime, -omega_i_k)
                grad_contribution = (f_r / pdf_incident) * grad_L_incident
                
                if grad_reflected_sum is None:
                    grad_reflected_sum = grad_contribution
                else:
                    grad_reflected_sum += grad_contribution
            
            # Average the integral
            reflected_radiance = reflected_radiance_sum / num_incident_samples
            grad_reflected = grad_reflected_sum / num_incident_samples
            
            # Residual: r = L_lhs - E - Reflected
            residual = L_lhs - E_term - reflected_radiance
            
            # 5. Compute Loss contribution
            # Gradient of residual: dr/d_theta = d(L_lhs)/d_theta - d(Reflected)/d_theta
            grad_lhs = network.backward(x_j, omega_o_j)
            grad_residual = grad_lhs - grad_reflected
            
            # Gradient of loss for this sample: d(Loss)/d_theta = 2 * r * dr/d_theta / p(x, wo)
            grad_loss_sample = 2.0 * residual * grad_residual / pdf_surface
            
            # Accumulate gradients
            if grad_sum is None:
                grad_sum = grad_loss_sample
            else:
                grad_sum += grad_loss_sample
                
            loss_sum += residual ** 2
            
        # 6. Average gradients and loss
        avg_grad = grad_sum / num_samples
        avg_loss = loss_sum / num_samples
        
        # 7. Update parameters
        network.apply_gradient(avg_grad, learning_rate)
        
    return network
```

**Parameters:**
*   **Network Depth/Width:** 6 layers, 512 neurons [S3, unofficial].
*   **Sampling:** Uniform sampling on surfaces and hemispheres [S3, unofficial].
*   **Incident Samples ($M$):** Typically 2048 for high-quality gradients in inverse rendering contexts [S3, unofficial].
*   **Optimizer:** Stochastic Gradient Descent (SGD) or Adam [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Bias and Variance:** The baseline gradient estimator is biased and has high variance because it uses the same Monte Carlo samples for both factors in the gradient estimation ($E[ab] \neq E[a]E[b]$) [S2, S3, unofficial]. This leads to slow training and occasionally darkened renders [S2, unofficial].
*   **Memory Intensity:** Storing the full computation graph for automatic differentiation of the Monte Carlo integration is memory-intensive, making it prohibitive for complex scenes [S3, unofficial].
*   **Correlation Bias:** Using the same incident direction samples for both the radiance query and the BRDF derivative (if applicable) introduces correlation bias [S3, unofficial].

## Subtopics

### [Differentiable Neural Radiosity](7410-differentiable-neural-radiosity.md)
A variant that pre-trains a neural network to cache the differential radiance distribution, enabling view-independent gradient computation with constant time and memory complexity relative to path length, avoiding the quadratic complexity of Radiative Backpropagation.

### [Adapted Radiosity for Gaussian Surfels](23269-adapted-radiosity-for-gaussian-surfels.md)
A forward rendering technique that represents the radiance field with explicit Gaussian surfels instead of a single neural network, assuming constant emission and BRDF within each kernel.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ per iteration, where $N$ is the number of surface samples and $M$ is the number of incident direction samples [S3, unofficial].
*   **Memory Complexity:** High, due to the need to store the computation graph for automatic differentiation of the Monte Carlo integration [S3, unofficial].
*   **Performance:** Slow convergence compared to semi-gradient methods due to high variance and bias in the gradient estimates [S2, unofficial].
*   **Strengths:** Simple implementation; leverages radiometric priors; lightweight neural networks can model global illumination [S1, unofficial].
*   **Limitations:** High variance leads to noisy gradients; memory intensive; prone to darkened renders [S2, S3, unofficial].
*   **When to use:** When a simple residual-based optimization is desired and computational resources for memory-intensive AD are available [S3, unofficial].
*   **When not to use:** When fast convergence is required or memory is constrained; consider semi-gradient methods instead [S2, unofficial].

## Background
Neural Radiosity was introduced by Hadadan et al. in 2021 [S1, S3, unofficial]. It addresses the complexity of solving the rendering equation by using a neural network to predict outgoing radiance and optimizing it by minimizing the residual between the LHS and RHS of the equation [S1, unofficial]. The method leverages multi-resolution learnable feature vectors in sparse grids to capture high-frequency details [S1, S3, unofficial]. It is implemented in Mitsuba2 with Python bindings, using its differentiable megakernel for automatic differentiation [S3, unofficial].

## Sources
[S1] Vertex Features for Neural Global Illumination, https://arxiv.org/abs/2508.07852, fetched 2026-10-27 (unofficial)
[S2] Fast and Accurate Neural Rendering Using Semi-Gradients, https://doi.org/10.48550/arXiv.2410.10149, fetched 2026-10-29 (unofficial)
[S3] Differentiable Neural Radiosity, https://arxiv.org/abs/2201.13190, fetched 2026-10-29 (unofficial)
