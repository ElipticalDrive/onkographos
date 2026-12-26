# Deep Image Prior Reconstruction

Also called: DIP Reconstruction, DRP Denoising

## Overview
Deep Image Prior Reconstruction is an iterative tomographic reconstruction method that employs a neural network as an implicit regularizer to solve the inverse problem of volume reconstruction from sparse sinograms [S1, unofficial]. It alternates between updating an intermediate latent variable $z$ via a data consistency step and optimizing the network weights to fit the measured sinogram data [S1, unofficial]. The method initializes the latent variable with Filtered Back Projection (FBP) and optimizes the network parameters using Adam [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Sparse sinogram $p$ (projection data) and a differentiable forward projector $\mathcal{P}$ with its adjoint $\mathcal{P}^T$ [S1, unofficial].
- **Output:** Reconstructed volume computed as $\text{PriorModel}(z)$ [S1, unofficial].

**Data Structures:**
The method maintains the following state:
- `PriorModel`: A neural network that maps a latent code $z$ to the image space [S1, unofficial]. The parameters $\theta$ of this model are optimized [S1, unofficial].
- `z`: A latent variable tensor of the same spatial dimensions as the reconstruction volume [S1, unofficial]. It is initialized via Filtered Back Projection (FBP) and detached from the computation graph to prevent gradient flow into it during the weight optimization step [S1, unofficial].
- `optimizer`: An Adam optimizer instance configured with the parameters of `PriorModel` [S1, unofficial].
- `loss`: Mean Squared Error (MSE) loss function [S1, unofficial].

**Parameters:**
- `epochs`: Number of outer optimization epochs. Default: 250 [S1, unofficial].
- `inner_steps`: Number of Adam optimization steps on `PriorModel` weights per outer epoch. Default: 50 [S1, unofficial].
- `beta`: Step size (learning rate) for the gradient update on the latent variable $z$. Default: 0.25 [S1, unofficial].
- `lr`: Learning rate for the Adam optimizer on `PriorModel` weights. Not given in the sources.

**Algorithm Steps:**
1. Initialize `PriorModel` (if not provided) and move to the target device [S1, unofficial].
2. Initialize the Adam `optimizer` with `PriorModel`'s parameters and learning rate `lr` [S1, unofficial].
3. Compute the initial latent variable $z$ by applying Filtered Back Projection (FBP) to the sparse sinogram $p$ and detaching it from the computation graph: $z = \text{FBP}(p).\text{detach()}$ [S1, unofficial].
4. For each epoch from $0$ to `epochs` - 1:
   a. Compute the current image estimate: $x = \text{PriorModel}(z)$ [S1, unofficial].
   b. Compute the data consistency residual: $\delta = \mathcal{P}^T(p - \mathcal{P}(x))$ [S1, unofficial].
   c. Update the latent variable: $z = x + \beta \cdot \delta$ [S1, unofficial].
   d. For each inner step from $0$ to `inner_steps` - 1:
      i. Compute the forward projection of the current estimate: $\hat{p} = \mathcal{P}(\text{PriorModel}(z))$ [S1, unofficial].
      ii. Compute the loss: $\mathcal{L} = \text{MSE}(\hat{p}, p)$ [S1, unofficial].
      iii. Perform backpropagation to compute gradients of $\mathcal{L}$ with respect to the `PriorModel` parameters [S1, unofficial].
      iv. Perform one step of the Adam optimizer to update the `PriorModel` parameters [S1, unofficial].
5. After all epochs, return the final reconstruction: $\text{output} = \text{PriorModel}(z)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def fbp(sinogram):
    # [G] Standard Filtered Back Projection implementation using ramp filter and backprojection.
    # Returns a tensor of the same spatial dimensions as the reconstruction volume.
    return torch.zeros_like(sinogram)

def create_default_prior_network():
    # [G] Standard convolutional neural network architecture (e.g., U-Net) initialization.
    return nn.Sequential()

def deep_image_prior_reconstruction(sinogram_p, projector, prior_model=None, 
                                    epochs=250, inner_steps=50, beta=0.25, lr=None):
    if prior_model is None:
        prior_model = create_default_prior_network()
    prior_model = prior_model.to(sinogram_p.device)
    
    optimizer = optim.Adam(prior_model.parameters(), lr=lr)
    
    z = fbp(sinogram_p)
    z = z.detach()
    
    for epoch in range(epochs):
        x = prior_model(z)
        p_pred = projector.forward(x)
        delta = projector.backward(sinogram_p - p_pred)
        z = x + beta * delta
        
        for _ in range(inner_steps):
            p_pred = projector.forward(prior_model(z))
            loss = nn.functional.mse_loss(p_pred, sinogram_p)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    return prior_model(z)
```

## Subtopics

### Unsupervised Gradient-Domain Neural Reconstruction
This variant applies the unsupervised neural network concept to gradient-domain volumetric photon density estimation, specifically for volumetric photon mapping [S2]. It utilizes a variant of GradNet with an encoded shift connection and a separated auxiliary feature branch that includes volume-based auxiliary features such as transmittance and photon density [S2]. The network is designed to smooth images at a global scale while preserving high-frequency details on a small scale [S2]. It produces higher-quality results than previous works such as L1, L2, or standard GradNet [S2]. However, it cannot reconstruct images with strong noise and tends to over-blur some features [S2]. While originally designed for volumetric photon mapping, the approach is noted as straightforward to extend to other tasks like beam radiance estimation [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Optimizes network weights directly against the measured sinogram using MSE loss, requiring no paired training data for the reconstruction step itself [S1, unofficial].
- **Limitations:** The method may struggle with very noisy data, as indicated by the related gradient-domain variant [S2].

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
Deep Image Prior Reconstruction was introduced as an iterative reconstruction method that uses a neural network as an implicit regularizer [S1, unofficial]. The method and its implementation details are documented in the DiffTomo repository [S1, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
