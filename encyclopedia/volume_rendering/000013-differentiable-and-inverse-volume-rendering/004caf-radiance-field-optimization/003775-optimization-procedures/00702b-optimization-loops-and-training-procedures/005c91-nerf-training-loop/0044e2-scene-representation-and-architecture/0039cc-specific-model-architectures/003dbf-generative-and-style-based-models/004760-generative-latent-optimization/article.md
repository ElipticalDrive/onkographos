# Generative Latent Optimization
## Overview
Generative Latent Optimization (GLO) is a training procedure for generative radiance fields where a set of latent codes is jointly optimized with the generator's parameters to reconstruct a dataset of images [S1]. It addresses the problem of learning a generative model without a discriminator, effectively functioning as a "Discriminator-less GAN" [S1]. Unlike standard NeRF training which optimizes a single scene representation, GLO learns a mapping from a latent space to the radiance field, allowing the model to capture the distribution of a scene class [S1]. It is distinguished from sibling methods like [StyleNeRF](8659-stylenerf.md) by its explicit joint optimization of latent codes $z_i$ alongside network weights, rather than relying solely on a fixed prior or adversarial feedback [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A dataset of $N$ images $\{I_1, \dots, I_N\}$ and a generator network $G_\theta$ (the radiance field) [S1].
*   **Outputs:** Optimized generator parameters $\theta$ and a set of latent codes $\{z_1, \dots, z_N\}$ corresponding to each image [S1].

**Data Structures:**
*   **Latent Codes:** A set of vectors $z_i \in \mathbb{R}^d$, typically sampled from a normal distribution $\mathcal{N}(0, I)$ initially [S1].
*   **Generator Parameters:** $\theta$, representing the weights of the neural network defining the radiance field [S1].

**Algorithm:**
1.  **Initialization:** Sample $N$ latent codes $\{z_1, \dots, z_N\}$ from a prior distribution (e.g., standard normal) [S1]. Initialize generator parameters $\theta$ [S1].
2.  **Optimization Loop:** Minimize the reconstruction loss over the joint space of $\theta$ and $\{z_i\}$:
    $$ \min_{G, z_1, \dots, z_N} \sum_{i=1}^{N} \mathcal{L}(G(z_i, u_i), I_i) $$
    where $\mathcal{L}$ is a reconstruction loss such as $L_2$ [S1].
3.  **Conditioning Inputs:** For NeRF-based generators, $u_i$ represents auxiliary inputs not optimized over (e.g., camera poses) [S1]. For other models, $u_i$ may be empty or fixed [S1].
4.  **Gradient Update:** Compute gradients with respect to both $\theta$ and $z_i$ and update using an optimizer (e.g., Adam) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generative_latent_optimization(images, generator, latent_dim, num_steps, lr, auxiliary_inputs):
    """
    Jointly optimize latent codes and generator parameters.
    
    Args:
        images: List of target images [I_1, ..., I_N].
        generator: Radiance field model G_theta.
        latent_dim: Dimensionality of the latent code z.
        num_steps: Number of optimization steps.
        lr: Learning rate for the optimizer.
        auxiliary_inputs: List of non-optimized inputs u_i for each image [S1].
        
    Returns:
        theta: Optimized generator parameters.
        z: Optimized latent codes.
    """
    N = len(images)
    # Initialize latent codes from standard normal distribution [S1]
    z = [random_normal_vector(latent_dim) for _ in range(N)]
    
    # Initialize generator parameters theta [S1]
    theta = generator.get_parameters()
    
    optimizer = AdamOptimizer(parameters=[theta] + z, lr=lr)
    
    for step in range(num_steps):
        optimizer.zero_grad()
        
        total_loss = 0.0
        for i in range(N):
            # u_i represents other inputs not optimized over (e.g., camera poses) [S1]
            u_i = auxiliary_inputs[i]
            
            # Generate image from latent code z_i and auxiliary input u_i [S1]
            generated_image = generator.forward(z[i], u_i)
            
            # Compute reconstruction loss (e.g., L2) [S1]
            loss = mean_squared_error(generated_image, images[i])
            total_loss += loss
            
        total_loss.backward()
        optimizer.step()
        
    return theta, z

def random_normal_vector(dim):
    """Returns a vector of random values from N(0, 1). [G]"""
    return [random.gauss(0, 1) for _ in range(dim)]

def mean_squared_error(pred, target):
    """Computes L2 reconstruction loss. [G]"""
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(target)
```

**Parameters:**
*   **Learning Rate:** Not specified in [S1]. [S2] uses 0.001 for inversion steps.
*   **Optimizer:** Adam [S1].
*   **Loss Function:** $L_2$ (Mean Squared Error) [S1].

**Edge Cases and Pitfalls:**
*   **Auxiliary Inputs:** In NeRF contexts, failing to correctly pass camera poses ($u_i$) will result in incorrect rendering [S1].
*   **Optimization Scope:** The method jointly optimizes over both the generator weights and the latent codes, which increases the dimensionality of the optimization problem compared to standard NeRF training [S1].

## Subtopics

### Patch-based Latent Code Initialization
An optimization-based initialization procedure used to find a good starting latent code for finetuning a generative radiance field [S2]. It solves the problem of poor convergence by initializing the latent code via reconstruction of random image patches rather than random sampling [S2].
*   **Procedure:** In each optimization step, sample 8 random patches of size $32 \times 32$ from all available input views [S2]. Initialize the new latent code vector with zeros [S2]. Optimize the latent code using Adam with $\beta_1=0.9$, $\beta_2=0.999$, and a fixed learning rate of $0.001$ for $1,500$ steps [S2]. This process takes approximately 10 minutes on 4 TPUs [S2].

## Operating characteristics
*   **Time Complexity:** The optimization is performed over the joint space of latent codes and network weights, which can be computationally expensive [S1]. [S2] notes that related inversion/optimization steps can take significant time (e.g., 10 minutes for 1,500 steps on 4 TPUs) [S2].
*   **Memory Complexity:** Requires storing gradients for both the network parameters and the latent codes for all $N$ images [S1].
*   **Strengths:** Avoids the complexity and instability of training a discriminator [S1]. Allows for explicit control over the latent code for each view [S1].
*   **When to use:** When training a generative radiance field without a discriminator, or when explicit latent code optimization is required for tasks like inversion [S1, S2].

## Background
Generative Latent Optimization was introduced as a method to train generative models by jointly optimizing latent codes and generator parameters [S1]. It is described as a "Discriminator-less GAN" [S1]. In the context of NeRF, GLO is commonly used to optimize latent codes for models that condition the radiance field on latent variables, such as appearance or transient embeddings [S1]. While many NeRF models use latent codes, GLO is specifically cited when the latent code is optimized jointly with the scene model for reconstruction [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
