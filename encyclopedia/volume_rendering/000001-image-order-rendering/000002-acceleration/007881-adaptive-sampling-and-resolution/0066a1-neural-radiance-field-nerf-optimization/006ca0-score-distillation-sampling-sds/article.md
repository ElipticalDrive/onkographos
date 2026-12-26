# Score Distillation Sampling (SDS)
Also called: LSDS, LSDS gradient, SDS Gradient Derivation, Score Distillation Sampling (SDS) Gradient Derivation

## Overview
Score Distillation Sampling (SDS) is an optimization technique that leverages a frozen, pretrained 2D text-to-image diffusion model as a loss function to optimize a parameterized 3D scene (e.g., a Neural Radiance Field or NeRF), enabling 3D generation using only 2D supervision [S1, unofficial][S2]. It differs from direct minimization of the diffusion training loss by omitting the Jacobian of the diffusion U-Net, which is expensive to compute and poorly conditioned, thereby allowing stable gradient-based optimization of the 3D parameters without backpropagating through the diffusion model itself [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A frozen pretrained diffusion model (e.g., Imagen U-Net) with parameters $\phi$, a text prompt $y$, a differentiable image generator $g$ (e.g., a NeRF renderer) with parameters $\theta$, and a weighting function $w(t)$ [S1, unofficial].
- **Outputs:** Optimized parameters $\theta$ for the 3D scene [S1, unofficial].

**Data Structures:**
- **NeRF Representation:** The scene is parameterized by a Multi-Layer Perceptron (MLP) that outputs volumetric density $\tau$ and albedo (color) $\rho$ for any 3D point [S1, unofficial]. Normals $n$ are computed from gradients of the density to enable shading with random lighting directions [S1, unofficial].
- **Diffusion Model:** A frozen U-Net that predicts noise $\hat{\epsilon}_\phi$ given a noisy latent $z_t$, text embedding $y$, and timestep $t$ [S1, unofficial].
- **Diffusion Coefficients:** For a timestep $t \in [0, 1]$, coefficients $\alpha_t$ and $\sigma_t$ are used such that $\alpha_t^2 + \sigma_t^2 = 1$ [S1, unofficial].

**Parameters:**
- **Guidance Scale ($\omega$):** A scalar used in Classifier-Free Guidance (CFG) to alter the score function to prefer regions where the ratio of conditional to unconditional density is large [S1, unofficial]. A large value improves sample fidelity at the cost of diversity [S1, unofficial].
- **Weighting Function ($w(t)$):** A function of the timestep $t$ [S1, unofficial]. The specific form is not detailed in the sources, but the method is noted to be relatively robust to its choice [S1, unofficial].

**Numbered Steps:**
1. Initialize the generator parameters $\theta$ (e.g., NeRF weights) and optimizer state [S1, unofficial]. Load the pretrained diffusion model [S1, unofficial].
2. For each optimization iteration:
    a. Sample a random camera position and angle [S1, unofficial].
    b. Render the current 3D scene using the differentiable generator $g$ to obtain an image $x = g(\theta)$ [S1, unofficial][S2].
    c. Sample a timestep $t$ uniformly from $[0, 1]$ and noise $\epsilon$ from a standard normal distribution $N(0, I)$ with shape matching $x$ [S1, unofficial].
    d. Compute the noisy latent $z_t$ using the diffusion coefficients: $z_t = \alpha_t x + \sigma_t \epsilon$ [S1, unofficial].
    e. Compute the conditional noise prediction $\epsilon_\phi(z_t; y, t)$ and unconditional noise prediction $\epsilon_\phi(z_t; t)$ using the frozen diffusion model [S1, unofficial].
    f. Apply Classifier-Free Guidance (CFG) to obtain the guided noise prediction:
       $$ \hat{\epsilon}_\phi(z_t; y, t) = (1 + \omega)\epsilon_\phi(z_t; y, t) - \omega\epsilon_\phi(z_t; t) $$
       [S1, unofficial]
    g. Compute the gradient term using the "Sticking-the-Landing" trick, treating $\epsilon$ as a control variate for $\hat{\epsilon}_\phi$:
       $$ \text{grad\_term} = \text{stopgrad}[\hat{\epsilon}_\phi(z_t; y, t) - \epsilon] $$
       [S1, unofficial]
    h. Compute the gradient of the SDS loss with respect to $\theta$ by backpropagating the grad\_term through the generator $g$:
       $$ \nabla_\theta L_{SDS} = \mathbb{E}_{t,\epsilon} \left[ w(t) \cdot \text{grad\_term} \cdot \frac{\partial x}{\partial \theta} \right] $$
       [S1, unofficial]
       *Note: The expectation is approximated by a single sample per iteration [S1, unofficial].*
    i. Update $\theta$ using the computed gradient and the optimizer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def init_params():
    return {"weights": random.uniform(size=(10, 256))}

def init_optimizer(p):
    return {"params": p, "lr": 0.01}

def load_diffusion_model():
    return {"model": "frozen_Imagen_U_Net"}

def get_coeffs(t):
    alpha_t = math.sqrt(1.0 - t)
    sigma_t = math.sqrt(t)
    return alpha_t, sigma_t

def predict_noise(model, z, text, t):
    return model.forward(z, text, t)

def render(params, camera):
    return params["renderer"](params["weights"], camera)

def stop_gradient(x):
    return x.detach()

def update_optimizer(opt, g):
    opt["params"]["weights"] -= opt["lr"] * g
    return opt

def weight_function(t):
    return 1.0

params = init_params()
opt_state = init_optimizer(params)
diffusion_model = load_diffusion_model()
text_prompt = "given text"
guidance_scale = 7.5
max_iterations = 1000

for _ in range(max_iterations):
    camera = random.uniform(size=(3,))
    x = render(params, camera)
    t = random.uniform(0.0, 1.0)
    alpha_t, sigma_t = get_coeffs(t)
    eps = random.normal(size=x.shape)
    z_t = alpha_t * x + sigma_t * eps
    eps_cond = predict_noise(diffusion_model, z_t, text_prompt, t)
    eps_uncond = predict_noise(diffusion_model, z_t, None, t)
    eps_hat = (1 + guidance_scale) * eps_cond - guidance_scale * eps_uncond
    grad_term = stop_gradient(eps_hat - eps)
    w_t = weight_function(t)
    # Compute gradient via Vector-Jacobian Product (VJP) through the renderer
    # g = matmul(w_t * grad_term, grad(x, params))
    grad = compute_gradient(w_t * (grad_term * x).sum(), params)
    opt_state = update_optimizer(opt_state, grad)
return params
```

**Edge Cases and Pitfalls:**
- **U-Net Jacobian:** Directly minimizing the diffusion training loss $L_{Diff}$ requires backpropagating through the U-Net Jacobian $\frac{\partial z_t}{\partial x}$ (or $\frac{\partial \hat{\epsilon}}{\partial x}$) [S1, unofficial]. This term is expensive to compute and poorly conditioned for small noise levels because the U-Net approximates the scaled Hessian of the marginal density [S1, unofficial]. Omitting it via `stopgrad` is essential for stability [S1, unofficial].
- **Identity DIP:** Minimizing $L_{Diff}$ directly with respect to generated datapoints $x=g(\theta)$ does not produce realistic samples even with an identity DIP, due to the issues with the U-Net Jacobian mentioned above [S1, unofficial].
- **Variance:** The term $\epsilon$ acts as a control variate for $\hat{\epsilon}_\phi$ [S1, unofficial]. Including it in the gradient term $(\hat{\epsilon}_\phi - \epsilon)$ reduces variance compared to using $\hat{\epsilon}_\phi$ alone, speeding up optimization [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Per iteration, the cost is dominated by one forward pass through the NeRF (rendering) and one forward pass through the frozen diffusion U-Net [S1, unofficial]. Backpropagation is only through the NeRF [S1, unofficial]. This is significantly cheaper than backpropagating through the diffusion model [S1, unofficial].
- **Memory Complexity:** Requires storing the NeRF parameters and the frozen diffusion model weights [S1, unofficial]. No gradients for the diffusion model are stored [S1, unofficial].
- **Performance:** SDS enables high-fidelity 3D generation from text prompts without requiring 3D training data [S2]. SDS enables new transfer learning applications because it operates in parameter space [S1, unofficial].
- **Strengths:** Bypasses the need for 3D training data [S2]; robust to the choice of weighting function $w(t)$ [S1, unofficial]; easy to implement as the diffusion model acts as a frozen critic [S1, unofficial].
- **Limitations:** Optimization is iterative and requires many gradient steps; quality depends on the pretrained 2D diffusion model [S1, unofficial].

## Background
- **Origin:** Introduced by Ben Poole, Ajay Jain, Jonathan T. Barron, and Ben Mildenhall in the paper "DreamFusion: Text-to-3D using 2D Diffusion" (arXiv:2209.14988v1, 29 Sep 2022) [S1, unofficial].
- **History:** The method was popularized by DreamFusion and is central to modern generative 3D pipelines [S2]. It builds on the concept of Differentiable Image Parameterization (DIP) and probability density distillation [S1, unofficial].
- **Usage:** Used for text-to-3D and image-to-3D tasks [S2].

## Sources
[S1] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S2] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29
