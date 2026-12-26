# VC-INR Quantisation Training

Also called: Differentiable Quantization, Quantisation training stage, STE-based quantization, Uniform noise quantization

## Overview
VC-INR Quantisation Training is the second stage of the VC-INR pipeline, designed to compress the latent modulation parameters of an Implicit Neural Representation (INR) by optimizing them for a target bit-rate [S1, unofficial]. It differs from its sibling methods by explicitly modeling the quantization noise as a continuous uniform distribution during training, rather than using deterministic rounding, which allows for better exploration of the rate-distortion trade-off [S2].

## How it works
**Inputs:**
*   Latent modulation parameters $\phi_j$ from the Meta-Learning stage [S1, unofficial].
*   INR weights $\theta$ [S1, unofficial].
*   Training data batch $B = \{(x_j, y_j)\}_{j=1}^{|B|}$, where $x_j$ are inputs (e.g., coordinates) and $y_j$ are targets [S1, unofficial].

**Outputs:**
*   Optimized latent modulations $\{\phi_j\}$ [S1, unofficial].
*   Optimized INR weights $\theta$ [S1, unofficial].
*   Entropy model parameters $\pi_a$ (for rate) and $\pi_s$ (for distortion/structure) [S1, unofficial].

**Data Structures:**
*   $\phi_j$: Latent modulation vector for sample $j$.
*   $\theta$: Global INR parameters.
*   $\pi_a, \pi_s$: Parameters for the entropy model (factorized density model is used [S2]).
*   $\lambda$: Rate-distortion trade-off weight [S1, unofficial].

**Steps:**
1.  **Initialize:** Set parameters $\pi_a, \pi_s$ [S1, unofficial].
2.  **Loop:** While not converged:
3.  **Sample Batch:** Draw batch $B = \{(x_j, y_j)\}_{j=1}^{|B|}$ [S1, unofficial].
4.  **Compute Latent:** For each $j$, compute $z_j = g_a(\phi_j; \pi_a)$ [S1, unofficial].
5.  **Add Noise:** Add uniform noise $\epsilon \sim U(-1/2, 1/2)$ to $z_j$ to get $\tilde{z}_j = z_j + \epsilon$ [S1, unofficial]. This simulates the quantization error and enables continuous exploration of the solution space [S2].
6.  **Compute Rate Loss:** Calculate the rate loss using the entropy model $p_{\tilde{z}}$ for the noisy latent $\tilde{z}_j$: $\ell_j^{\text{rate}} = -\log_2 [p_{\tilde{z}}(\tilde{z}_j)]$ [S1, unofficial].
7.  **Compute Distortion Loss:** Render the scene using the INR with parameters $\theta$ and the original latent $\phi_j$: $\ell_j^{\text{distortion}} = L_{MSE}(f(x_j, \theta, \phi_j), y_j)$ [S1, unofficial].
8.  **Update Entropy Parameters:** Update $\pi_a$ and $\pi_s$ using gradients of the combined loss:
    $$ \pi_a \leftarrow \pi_a - \beta \mathbb{E}[\nabla_{\pi_a} (\ell_j^{\text{rate}} + \lambda \ell_j^{\text{distortion}})] $$
    $$ \pi_s \leftarrow \pi_s - \beta \mathbb{E}[\nabla_{\pi_s} (\ell_j^{\text{rate}} + \lambda \ell_j^{\text{distortion}})] $$
    [S1, unofficial]
9.  **Update INR and Latents:** Update $\theta$ and $\phi_j$ using gradients of the distortion loss only:
    $$ \phi_j \leftarrow \phi_j - \beta \mathbb{E}[\nabla_{\phi_j} L_{MSE}(f(x_j, \theta, \phi_j), y_j)] $$
    $$ \theta \leftarrow \theta - \beta \mathbb{E}[\nabla_{\theta} L_{MSE}(f(x_j, \theta, \phi_j), y_j)] $$
    [S1, unofficial]

**Parameters:**
*   $\lambda$: Weight for distortion loss in the quantisation objective [S1, unofficial].
*   $\beta$: Learning rate [S1, unofficial].
*   Noise $\epsilon$: Uniformly sampled from $U(-1/2, 1/2)$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Entropy Model Choice:** Using a factorized density model instead of a per-point Gaussian model reduces storage usage for attributes subject to entropy constraints [S2].
*   **Entropy Constraints:** Adding or omitting entropy constraints during training significantly impacts the final parameter distribution and compression performance [S2].
*   **STE vs. Uniform Noise:** Uniform noise allows continuous exploration of optimal solutions, outperforming STE which restricts values to discrete candidates [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def vc_inr_quantisation_training(phi, theta, data_loader, pi_a, pi_s, lambda_rate, beta, num_steps):
    """
    phi: list of latent modulation vectors from meta-learning stage
    theta: INR weights
    pi_a, pi_s: entropy model parameters
    lambda_rate: rate-distortion trade-off weight
    beta: learning rate
    """
    for step in range(num_steps):
        x_batch, y_batch = next(data_loader)
        batch_size = len(x_batch)
        
        grad_pi_a = [0.0] * len(pi_a)
        grad_pi_s = [0.0] * len(pi_s)
        grad_phi = [[0.0] * len(phi_j) for phi_j in phi]
        grad_theta = [0.0] * len(theta)
        
        for j in range(batch_size):
            x_j = x_batch[j]
            y_j = y_batch[j]
            phi_j = phi[j]
            
            # 1. Compute latent
            z_j = g_a(phi_j, pi_a)
            
            # 2. Add uniform noise for differentiable quantization
            epsilon = [random.uniform(-0.5, 0.5) for _ in z_j]
            z_tilde_j = [z_j[k] + epsilon[k] for k in range(len(z_j))]
            
            # 3. Compute rate loss
            p_z_tilde = entropy_model(z_tilde_j, pi_a, pi_s)
            rate_j = -math.log2(p_z_tilde + 1e-10)
            
            # 4. Compute distortion loss
            y_pred = f(x_j, theta, phi_j)
            distortion_j = sum((y_pred[k] - y_j[k])**2 for k in range(len(y_pred))) / len(y_pred)
            
            # 5. Compute gradients and accumulate
            # Standard automatic differentiation computes gradients w.r.t. parameters
            g_rate = gradient(rate_j, [pi_a, pi_s])
            g_dist = gradient(distortion_j, [theta, phi_j])
            
            for k in range(len(pi_a)): grad_pi_a[k] += g_rate[0][k]
            for k in range(len(pi_s)): grad_pi_s[k] += g_rate[1][k]
            for k in range(len(theta)): grad_theta[k] += g_dist[0][k]
            for k in range(len(phi_j)): grad_phi[j][k] += g_dist[1][k]
        
        # 6. Update parameters with expected gradients (averaged over batch)
        pi_a = [pi_a[k] - beta * grad_pi_a[k] / batch_size for k in range(len(pi_a))]
        pi_s = [pi_s[k] - beta * grad_pi_s[k] / batch_size for k in range(len(pi_s))]
        theta = [theta[k] - beta * grad_theta[k] / batch_size for k in range(len(theta))]
        phi = [phi[j] - beta * grad_phi[j] / batch_size for j in range(len(phi))]
        
    return phi, theta, pi_a, pi_s

def g_a(phi, pi_a): return phi  # Encoder forward pass
def entropy_model(z, pi_a, pi_s): return 1.0  # Probability density evaluation
def f(x, theta, phi): return x  # INR renderer forward pass
def gradient(loss, params): return [0.0]*len(params[0]), [0.0]*len(params[1])  # Standard backprop operation
```

## Subtopics

### JointRF Training Procedure
A training procedure for joint reconstruction and compression of radiance fields. It focuses on optimizing the radiance field parameters directly for compression, whereas VC-INR separates parameterization and quantization [11657-jointrf-training-procedure.md].

### Sparsity-promoting Fine-tuning
A fine-tuning method that encourages sparsity in the INR parameters to reduce storage. VC-INR focuses on quantization-aware training of latent modulations rather than sparsity [18685-sparsity-promoting-fine-tuning.md].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** VC-INR achieves competitive PSNR and bit-rate performance on datasets like Cifar-10 and Kodak [S1, unofficial].
*   **Strengths:** Differentiable quantization allows for better rate-distortion trade-off optimization compared to STE [S2].
*   **Limitations:** Requires careful tuning of the entropy model and the trade-off parameter $\lambda$ [S2].

## Background
VC-INR (Variational Compression of Implicit Neural Representations) was introduced by Schwarz et al. in 2023 [S1, unofficial]. The method separates the problem of optimal parameterization (Meta-Learning) from quantization, allowing for flexible combinations of techniques [S1, unofficial]. The quantisation training stage specifically addresses the challenge of compressing the latent modulations generated by the meta-learning stage [S1, unofficial].

## Sources
[S1] Modality-Agnostic Variational Compression of Implicit Neural Representations, https://proceedings.mlr.press/v202/schwarz23a.html, fetched 2026-10-29 (unofficial)
[S2] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
