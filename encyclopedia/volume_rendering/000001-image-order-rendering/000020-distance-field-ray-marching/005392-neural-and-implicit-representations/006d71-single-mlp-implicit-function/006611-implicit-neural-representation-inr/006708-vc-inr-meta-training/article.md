# VC-INR Meta-Training
Also called: INR Meta-training stage

## Overview
VC-INR Meta-Training is the pre-training phase for Variational Compression of Implicit Neural Representations (VC-INR), designed to learn a shared network parameterization and a latent modulation initialization that enables rapid adaptation to new data instances [S1, unofficial]. It solves the problem of initializing an Implicit Neural Representation (INR) such that a small set of latent parameters can quickly adapt the shared weights to fit specific data (e.g., images or audio) with minimal storage overhead [S1, unofficial]. Unlike standard INR training which optimizes weights for a single instance, this method uses meta-learning to optimize the initialization itself, allowing the model to generalize across a distribution of data types [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset $\{x_i, y_i\}_{i=1}^N$ where $x$ represents input coordinates (e.g., pixel positions, audio samples) and $y$ represents target values (e.g., pixel intensities, audio amplitudes) [S1, unofficial].
*   **Output:** A shared network parameter vector $\theta$ and a latent modulation initialization vector $\phi_0$ [S1, unofficial].

**Data Structures:**
*   **Shared Network ($\theta$):** A neural network $f(x, \theta, \phi)$ parameterized by $\theta$ [S1, unofficial].
*   **Latent Modulation Initialization ($\phi_0$):** A vector of parameters that modulate the shared network [S1, unofficial].
*   **Adapted Latent Modulation ($\phi_j$):** The result of adapting $\phi_0$ for a specific instance $j$ [S1, unofficial].

**Parameters:**
*   $\alpha$: Inner-loop step size (meta-learned, known as MetaSGD) [S1, unofficial].
*   $\beta$: Outer-loop step size [S1, unofficial].
*   $B$: Batch size for sampling [S1, unofficial].

**Algorithm:**
The method minimizes the expected loss after one step of inner-loop adaptation [S1, unofficial]. The inner loop adapts the latent modulation $\phi_0$ to create an instance-specific $\phi_j$, and the outer loop updates the shared parameters $\theta$ and the initialization $\phi_0$ to minimize the loss on the adapted model [S1, unofficial].

1.  Initialise shared network $\theta$ and latent modulation initialisation $\phi_0$ [S1, unofficial].
2.  While not converged: Sample batch $B = \{x_j, y_j\}_{j=1}^B$ [S1, unofficial].
3.  For each $j$ in $B$: Adapt $\phi_j \leftarrow \phi_0 - \alpha \nabla_{\phi_0} L_{MSE}(f(x_j, \theta, \phi_0), y_j)$ [S1, unofficial].
4.  Update $\phi_0 \leftarrow \phi_0 - \beta \mathbb{E}_{j \in B}[\nabla_{\phi_0} L_{MSE}(f(x_j, \theta, \phi_j), y_j)]$ [S1, unofficial].
5.  Update $\theta \leftarrow \theta - \beta \mathbb{E}_{j \in B}[\nabla_{\theta} L_{MSE}(f(x_j, \theta, \phi_j), y_j)]$ [S1, unofficial].

**Formulas:**
*   Inner-loop adaptation step: $\phi_j = \phi_0 - \alpha \nabla_{\phi_0} L_{MSE}(\theta, \phi_0, x_j)$, where $\alpha$ is the step size used in the inner loop [S1, unofficial].
*   Outer-loop objective: $\theta, \phi_0 = \arg\min_{\theta, \phi_0} \mathbb{E}_{x \sim p(x)} L_{MSE}(\theta, \phi_0 - \alpha \nabla_{\phi_0} L_{MSE}(\theta, \phi_0, x), x)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vc_inr_meta_training(dataset, theta_init, phi_0_init, alpha, beta, batch_size, max_iterations):
    theta = list(theta_init)
    phi_0 = list(phi_0_init)

    for _ in range(max_iterations):
        batch = sample_batch(dataset, batch_size)
        grad_phi_0_sum = [0.0] * len(phi_0)
        grad_theta_sum = [0.0] * len(theta)

        for x_j, y_j in batch:
            # Inner-loop adaptation
            loss_phi_0 = mse_loss(f(x_j, theta, phi_0), y_j)
            grad_phi_0_phi_0 = grad(loss_phi_0, phi_0, retain_graph=True)
            phi_j = [phi_0[k] - alpha * grad_phi_0_phi_0[k] for k in range(len(phi_0))]

            # Outer-loop gradients at adapted phi_j
            loss_phi_j = mse_loss(f(x_j, theta, phi_j), y_j)
            grad_phi_0_phi_j = grad(loss_phi_j, phi_0, retain_graph=True)
            grad_theta_phi_j = grad(loss_phi_j, theta)

            for k in range(len(phi_0)):
                grad_phi_0_sum[k] += grad_phi_0_phi_j[k]
            for k in range(len(theta)):
                grad_theta_sum[k] += grad_theta_phi_j[k]

        batch_size_actual = len(batch)
        for k in range(len(phi_0)):
            phi_0[k] -= beta * (grad_phi_0_sum[k] / batch_size_actual)
        for k in range(len(theta)):
            theta[k] -= beta * (grad_theta_sum[k] / batch_size_actual)

    return theta, phi_0

def sample_batch(dataset, batch_size):
    # [G] Uniform random sampling without replacement
    return random.sample(dataset, batch_size)

def mse_loss(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(target)

def grad(loss, params, retain_graph=False):
    # [G] Standard automatic differentiation returning a list of gradients
    return [0.0] * len(params)
```

**Edge Cases and Pitfalls:**
*   **Instability:** Meta-learning becomes highly unstable by default, especially with larger dimensions of $\phi$, requiring extensive hyperparameter search [S1, unofficial].
*   **LayerNorm:** LayerNorm is used to smooth the loss landscape and bound the norm of $\phi$, preventing divergence when the inner loop gradient norm is large [S1, unofficial].
*   **Step Size:** The step size $\alpha$ is meta-learned (MetaSGD) and acts as a pre-conditioner for the gradient [S1, unofficial].

## Subtopics

### [Geometric Implicit Neural Representation](21468-geometric-implicit-neural-representation.md)
A Geometric Implicit Neural Representation (Geometric INR) is a neural network $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ that approximates a Signed Distance Function (SDF) of a regular surface $S$, characterized by the property that the magnitude of its gradient is approximately unity ($\|\nabla f\| \approx 1$). It solves the problem of reconstructing 3D geometry from sparse or noisy input data (such as oriented point clouds or posed images) by enforcing geometric constraints, specifically the Eikonal equation and normal alignment, during training. Unlike standard INRs that may only fit data values, Geometric INRs explicitly regularize the differential properties of the implicit function to ensure the zero-level set represents a clean, regular surface without spurious components.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** VC-INR achieves compression performance comparable to JPEG and JPEG-2000 on standard benchmarks like Kodak and CIFAR-10, with PSNR values ranging from 22.76 to 48.32 depending on the bit-per-pixel (bpp) rate [S1, unofficial].
*   **Strengths:** Effectively utilizes increasing network capacity (width), unlike methods like Functa which show decreasing performance for non-linear mappings from latent parameters to modulations [S1, unofficial].
*   **Limitations:** Highly sensitive to hyperparameters due to instability; requires LayerNorm for stable training [S1, unofficial].

## Background
VC-INR Meta-Training was introduced in the paper "Modality-Agnostic Variational Compression of Implicit Neural Representations" by Schwarz et al. (2023) [S1, unofficial]. It builds upon the MAML (Model-Agnostic Meta-Learning) framework, adapting it for implicit neural representations to enable efficient compression by learning a good initialization for latent modulations [S1, unofficial]. The method is part of a broader effort to compress INRs for storage and transmission, leveraging the fact that a small number of bits can encode a latent code that adapts a shared network to a specific instance [S1, unofficial].

## Sources
[S1] Modality-Agnostic Variational Compression of Implicit Neural Representations, https://proceedings.mlr.press/v202/schwarz23a.html, fetched 2026-10-29 (unofficial)
