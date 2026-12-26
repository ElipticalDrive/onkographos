# Autoencoder/Autodecoder Conditioning

Also called: Auto-decoder training setup for shape space learning, Conditional Neural Field, Latent vector optimization, Multi-shape architecture

## Overview
Autoencoder/Autodecoder Conditioning represents multiple distinct instances using a shared neural field decoder $f_\theta$ conditioned on instance-specific latent codes $z_i$ [S1, unofficial][S2, unofficial]. It solves multi-instance representation by either optimizing a learnable latent vector per instance (Autodecoder) or predicting it via an encoder network (Autoencoder) [S1, unofficial][S2, unofficial]. It is distinguished from [Concatenation Conditioning](12582-concatenation-conditioning.md) by injecting the latent code as a separate input dimension rather than concatenating it to the spatial coordinate, and from [HyperNetwork Conditioning](12585-hypernetwork-conditioning.md) by directly optimizing the latent vector rather than generating decoder weights [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Spatial coordinates $x \in \mathbb{R}^3$ (and optionally viewing direction $d$); instance index $i$; for Autoencoder: input data $I_i$ (e.g., point cloud, image) [S1, unofficial][S2, unofficial].
*   **Outputs:** Volumetric properties (density $\sigma$, color $c$) or geometric values (SDF/DF) from the decoder $f_\theta(x, z_i)$ [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Latent Code ($z_i$):** A vector $z_i \in \mathbb{R}^L$ [S1, unofficial].
    *   For shape reconstruction: $L=0$ (no latent code) [S1, unofficial].
    *   For shape space learning: $L=256$ [S1, unofficial].
    *   Initialized to zero vector $\mathbf{0} \in \mathbb{R}^L$ for each training example $j \in J$ [S1, unofficial].
*   **Decoder Network ($f_\theta$):** An MLP with specific architecture details below [S1, unofficial].

**Network Architecture:**
The decoder accepts concatenated input $[x; z_i]$ (or just $x$ if $L=0$) [S1, unofficial]. The layer sequence is:
1.  Input dimension: $3 + L$.
2.  Layer 1: `FC+` (Fully Connected + Softplus) [S1, unofficial].
3.  Layer 2: `FC+`.
4.  Layer 3: `FC+`.
5.  Layer 4: `FC+`.
6.  Layer 5: Linear layer with 512 units.
7.  Layer 6: `FC+`.
8.  Layer 7: `FC+`.
9.  Layer 8: Linear layer (output).
*   **Skip Connection:** A direct connection from the input to the 4th layer [S1, unofficial].
*   **Activation:** Softplus with $\beta = 100$. Formula: $x \mapsto \frac{1}{\beta} \ln(1 + e^{\beta x})$ [S1, unofficial].

**Training Procedure (Autodecoder):**
1.  Initialize $z_j = \mathbf{0}$ for all $j \in J$ [S1, unofficial].
2.  For each batch $B \subset J$:
    a. Use pre-extracted point and normal data for each shape $j \in B$ [S1, unofficial].
    b. Compute loss $\mathcal{L} = \frac{1}{|B|} \sum_{j \in B} \ell(\theta, z_j) + \alpha \|z_j\|_2$ [S1, unofficial].
    c. $\ell$ is the task-specific loss (e.g., SDF/DF loss, depth loss, silhouette loss) [S1, unofficial].
    d. $\alpha = 0.01$ [S1, unofficial].
    e. Update $\theta$ and $z_j$ using an optimizer (e.g., Adam) [S1, unofficial].
3.  **Test Time:** For a new test shape, optimize $z$ for 800 iterations using the loss $\ell$ to obtain the final reconstruction [S1, unofficial].

**Training Procedure (Autoencoder):**
1.  Train an encoder network to produce $z_i$ from input data $I_i$ [S2, unofficial].
2.  Jointly optimize encoder parameters, decoder parameters $\theta$, and potentially $z_i$ if using a hybrid approach [S2, unofficial].

**Latent Code Regularizer:**
*   **Definition:** L2 norm regularizer $\mathcal{L}_l(z) = \|z\|_2$ [S3].
*   **Purpose:** Keeps latent codes close to zero, ensuring similarity between different shapes in the autodecoder framework [S3].
*   **Pitfall:** SDF and DDF models share the same latent code for a given shape [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_autodecoder(decoder, dataset, num_iterations=100000, lr=0.0001, alpha=0.01, latent_dim=256):
    # Initialize latent codes for each shape j in dataset
    latent_codes = {j: np.zeros(latent_dim) for j in range(len(dataset))}
    # Optimizer state for decoder weights and latent codes
    optimizer_state = {'params': list(decoder.weights.values()) + list(latent_codes.values()), 
                       'velocity': {id(p): np.zeros_like(p) for p in list(decoder.weights.values()) + list(latent_codes.values())}, 
                       'lr': lr}

    for iteration in range(num_iterations):
        batch_indices = np.random.choice(len(dataset), size=32, replace=False)
        total_loss = 0.0
        for j in batch_indices:
            z_j = latent_codes[j]
            # Use pre-extracted point and normal data for shape j
            x_j = dataset[j].points[np.random.randint(0, len(dataset[j].points), size=128**2)]
            # Concatenate coordinates and latent code
            input_coords = np.concatenate([x_j, np.tile(z_j, (128**2, 1))], axis=1)
            predictions = decoder.forward(input_coords)

            # Compute task loss (e.g., SDF/DF, depth, silhouette)
            task_loss = compute_task_loss(predictions, x_j, dataset[j])
            # Add L2 regularizer on latent code
            latent_reg = alpha * np.linalg.norm(z_j)
            total_loss += task_loss + latent_reg

        total_loss /= len(batch_indices)
        # Gradient descent step
        update_optimizer(optimizer_state, total_loss)

def test_reconstruction(decoder, test_points, num_opt_iterations=800, lr=0.0001, alpha=0.01, latent_dim=256):
    z_test = np.zeros(latent_dim)
    optimizer_state = {'params': [z_test], 'velocity': {id(z_test): np.zeros_like(z_test)}, 'lr': lr}

    for iteration in range(num_opt_iterations):
        input_coords = np.concatenate([test_points, np.tile(z_test, (test_points.shape[0], 1))], axis=1)
        predictions = decoder.forward(input_coords)
        task_loss = compute_task_loss(predictions, test_points, None)
        latent_reg = alpha * np.linalg.norm(z_test)
        loss = task_loss + latent_reg

        update_optimizer(optimizer_state, loss)
    return z_test

def update_optimizer(state, loss):
    # Compute gradients using automatic differentiation (e.g., PyTorch autograd)
    grads = compute_gradients(loss, state['params'])
    for p in state['params']:
        pid = id(p)
        state['velocity'][pid] = 0.9 * state['velocity'][pid] - state['lr'] * grads[pid]
        p += state['velocity'][pid]

def compute_gradients(loss, params):
    # The sources do not specify the exact gradient computation method.
    # In practice, this is handled by frameworks like PyTorch/TensorFlow.
    return {id(p): np.zeros_like(p) for p in params}

def compute_task_loss(predictions, points, shape_data):
    # Uses task-specific loss l from Eq. 2 of [S1, unofficial]
    # Combines SDF/DF, depth, and silhouette losses as needed
    return np.mean((predictions - points) ** 2)
```

## Subtopics

### [Two-Stage Unpaired Generative Modelling](17908-two-stage-unpaired-generative-modelling.md)
This method is a two-stage architecture for 3D-to-2D translation that generates photorealistic images from unpaired 3D shape data and 2D image data. It decouples geometry learning from texture synthesis: Stage 1 trains a Variational Autoencoder (VAE) to map 3D point clouds to a latent shape vector using a Conditional Probabilistic Directed Distance Field (CPDDF). Stage 2 employs a Generative Adversarial Network (GAN) to translate rendered surface normals (derived from the latent shape) into RGB images, conditioned on a separate latent texture vector. It is distinguished from paired translation methods by its ability to train on unpaired datasets, and from pure 2D GANs by its explicit 3D-aware geometric representation.

### [VAE Decoder Architecture](18745-vae-decoder-architecture.md)
The VAE Decoder Architecture serves as the generative component in conditional Variational Auto-Encoder (cVAE) frameworks for texture synthesis and neural field decoding. It maps a latent code $z$ and auxiliary conditioning inputs (such as shape embeddings or feature maps) to a target output, typically an RGB image or texture field. It is distinguished from sibling methods like [Two-Stage Unpaired Generative Modelling](17908-two-stage-unpaired-generative-modelling.md) by its direct probabilistic mapping from a learned latent distribution to pixel space, often utilizing a fully convolutional structure to support arbitrary input resolutions and integration of multi-scale features.

### Latent Code Regularizer
**Definition:** L2 norm regularizer on latent codes to keep them close to zero and ensure similarity between different shapes in the autodecoder framework [S3].
**Parameter:** $z$: Latent code for a given shape [S3].
**Pitfall:** SDF and DDF share the same latent code for a given shape [S3].

## Operating characteristics
*   **Time Complexity:** Training requires optimizing latent codes for all instances. Test-time reconstruction requires iterative optimization of $z$ (e.g., 800 iterations) [S1, unofficial].
*   **Memory Complexity:** Stores one latent vector $z_i \in \mathbb{R}^L$ per instance [S1, unofficial].
*   **Performance:** Effective for learning shape spaces and generalizing to unseen shapes when trained on diverse datasets (e.g., D-Faust) [S1, unofficial].
*   **Strengths:** Enables multi-instance representation with a single shared decoder; latent space interpolation allows for shape blending [S1, unofficial].
*   **Limitations:** Test-time inference requires optimization [S1, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Originated in the context of implicit geometric regularization for learning shapes [S1, unofficial]. The auto-decoder setup was introduced by Park et al. (2019) [S1, unofficial]. It has been used for shape reconstruction and learning shape spaces from raw scans (e.g., D-Faust dataset) [S1, unofficial]. The method is part of the broader family of Neural Fields [S2, unofficial].

## Sources
[S1] Implicit Geometric Regularization for Learning Shapes, https://doi.org/10.48550/arxiv.2002.10099, fetched 2026-10-26 (unofficial)
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
[S3] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
