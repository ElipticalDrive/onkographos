# DeepSDF Training Loop

Also called: DeepSDF Optimization Loop, DeepSDF Training

## Overview
The DeepSDF Training Loop optimizes a neural network to predict signed distance function (SDF) values for 3D points, conditioned on a shape-specific latent code [S1, S2, unofficial]. It solves the problem of learning a continuous implicit surface representation for a dataset of shapes by jointly optimizing the network weights and the latent codes [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset of shapes, where each shape $i$ has a set of query points $P_i$ and corresponding ground-truth SDF values $D_i$ [S1, S2, unofficial].
*   **Output:** Optimized DeepSDF network parameters $\theta$ and shape-specific latent codes $z_i$ [S1, S2, unofficial].

**Data Structures:**
*   **Latent Embedding Table:** An `nn.Embedding` layer with `num_embeddings` equal to the number of shapes in the dataset and `embedding_dim` equal to `latent_dim` [S1, unofficial]. Initialized with normal distribution $\mathcal{N}(0, 1/\sqrt{latent\_dim})$ [S1, unofficial].
*   **DeepSDF Model:** An MLP with an input layer, `n_hidden_layers` hidden layers, and an output layer [S1, unofficial].
*   **Optimizer:** Adam optimizer with separate learning rates for the network parameters and the embedding parameters [S1, unofficial].
*   **Scheduler:** StepLR scheduler applied after each epoch [S2, unofficial].

**Parameters:**
*   `latent_dim`: 512 [S1, unofficial].
*   `hidden_dim`: 512 [S1, unofficial].
*   `n_hidden_layers`: 8 [S1, unofficial].
*   `learning_rate_model`: $5 \times 10^{-4}$ [S1, unofficial].
*   `learning_rate_embedding`: $1 \times 10^{-3}$ [S1, unofficial].
*   `batch_size`: 24 [S1, unofficial].
*   `epochs`: 2000 [S1, unofficial].
*   `scheduler_step_size`: 500 [S1, unofficial].
*   `scheduler_gamma`: 0.5 [S1, unofficial].
*   `model_save_frequency`: 100 epochs [S1, unofficial].

**Algorithm:**
1.  **Initialization:**
    *   Initialize the latent embedding table $E$ with random values from $\mathcal{N}(0, 1/\sqrt{latent\_dim})$ [S1, unofficial].
    *   Initialize the DeepSDF network parameters $\theta$ [G].
    *   Create two Adam optimizers: one for $\theta$ with `learning_rate_model`, and one for $E$ with `learning_rate_embedding` [S1, unofficial].
    *   Create a StepLR scheduler for the network optimizer with `step_size` and `gamma` [S2, unofficial].
    *   Load the dataset into a DataLoader with `batch_size` and `shuffle=True` [S2, unofficial].
2.  **Training Loop:**
    For each epoch $e$ from 0 to `epochs` - 1:
    1.  Set the model to training mode.
    2.  Initialize `epoch_loss = 0`.
    3.  For each batch $(P_{batch}, D_{batch}, I_{batch})$ in the DataLoader:
        a.  Move $P_{batch}$ and $D_{batch}$ to the computation device [S2, unofficial].
        b.  Retrieve latent codes: $Z_{batch} = E(I_{batch})$ [S1, unofficial].
        c.  Forward pass: Compute predicted SDFs $P_{sdf} = \text{DeepSDF}(Z_{batch}, P_{batch})$ [S1, unofficial].
        d.  Reshape $P_{sdf}$ and $D_{batch}$ to 1D tensors of size `real_batch_size` $\times$ `num_points_per_shape` [S2, unofficial].
        e.  Compute loss: $L = \text{L1Loss}(P_{sdf}, D_{batch})$ with `reduction="sum"` [S1, unofficial].
        f.  Zero gradients for both optimizers.
        g.  Backward pass: Compute gradients of $L$ with respect to $\theta$ and $E$ [G].
        h.  Step both optimizers [S2, unofficial].
        i.  Accumulate $L.\text{item}()$ to `epoch_loss` [S2, unofficial].
    4.  Step the scheduler [S2, unofficial].
    5.  If $e \pmod{\text{model\_save\_frequency}} == 0$:
        a.  Save the MLP weights as `voxel_sdf_epoch_{e}.param` [S2, unofficial].
        b.  Save the embedding table weights as `embeddings_epoch_{e}.param` [S2, unofficial].
        c.  Save the `epoch_loss` to a `losses.npy` array [S2, unofficial].

**Pitfalls:**
*   Resuming training requires verifying that both the model and embedding `.param` files exist for the computed latest epoch; if missing, the epoch index must be decremented by 100 until a valid checkpoint is found or training starts from 0 [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

def train_deepsdf(deepsdf_model, dataset, epochs=2000, batch_size=24,
                  latent_dim=512, hidden_dim=512, n_hidden_layers=8,
                  lr_model=5e-4, lr_embedding=1e-3, step_size=500, gamma=0.5,
                  save_freq=100, device='cuda'):
    # Initialize latent embedding table
    num_shapes = len(dataset)
    embeddings = nn.Embedding(num_shapes, latent_dim)
    torch.nn.init.normal_(embeddings.weight.data, 0, 1 / (latent_dim ** 0.5))
    
    embeddings = embeddings.to(device)
    deepsdf_model = deepsdf_model.to(device)
    
    # Create optimizers
    optimizer_model = optim.Adam(deepsdf_model.parameters(), lr=lr_model)
    optimizer_embedding = optim.Adam(embeddings.parameters(), lr=lr_embedding)
    
    # Create scheduler for the model optimizer
    scheduler = optim.lr_scheduler.StepLR(optimizer_model, step_size=step_size, gamma=gamma)
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Loss function
    criterion = nn.L1Loss(reduction='sum')
    
    losses = []
    
    for epoch in range(epochs):
        deepsdf_model.train()
        embeddings.train()
        epoch_loss = 0.0
        
        for points, sdfs, indices in dataloader:
            points = points.to(device)
            sdfs = sdfs.to(device)
            indices = indices.to(device)
            
            # Retrieve latent codes
            latent_codes = embeddings(indices)
            
            # Forward pass
            sdf_preds = deepsdf_model(latent_codes, points)
            
            # Reshape to 1D for loss computation
            sdf_preds_flat = sdf_preds.view(-1)
            sdfs_flat = sdfs.view(-1)
            
            # Compute loss
            loss = criterion(sdf_preds_flat, sdfs_flat)
            
            # Zero gradients
            optimizer_model.zero_grad()
            optimizer_embedding.zero_grad()
            
            # Backward pass
            loss.backward()
            
            # Step optimizers
            optimizer_model.step()
            optimizer_embedding.step()
            
            epoch_loss += loss.item()
        
        # Step scheduler
        scheduler.step()
        
        # Save model if needed
        if epoch % save_freq == 0:
            torch.save(deepsdf_model.state_dict(), f"voxel_sdf_epoch_{epoch}.param")
            torch.save(embeddings.state_dict(), f"embeddings_epoch_{epoch}.param")
            losses.append(epoch_loss)
            np.save("losses.npy", np.array(losses))
            
        yield epoch, losses

def resume_training(deepsdf_model, dataset, start_epoch=0, device='cuda'):
    # Load losses to determine latest epoch
    if os.path.exists("losses.npy"):
        losses = np.load("losses.npy")
        latest_epoch = len(losses) // 100 * 100
    else:
        latest_epoch = 0
        
    # Verify files exist
    while latest_epoch > 0:
        model_path = f"voxel_sdf_epoch_{latest_epoch}.param"
        embed_path = f"embeddings_epoch_{latest_epoch}.param"
        if os.path.exists(model_path) and os.path.exists(embed_path):
            break
        latest_epoch -= 100
        
    if latest_epoch > 0:
        deepsdf_model.load_state_dict(torch.load(model_path, map_location=device))
        num_shapes = len(dataset)
        embeddings = nn.Embedding(num_shapes, 512)
        embeddings.load_state_dict(torch.load(embed_path, map_location=device))
        start_epoch = latest_epoch
        
    return start_epoch
```

## Subtopics

### [VoxelSDF Training Loop](5534-voxelsdf-training-loop.md)
The VoxelSDF Training Loop optimizes a VoxelSDF decoder and its learnable voxelized latent embedding grid using L1 loss, the Adam optimizer with separate learning rates, and a StepLR scheduler. It builds on the DeepSDF framework by replacing the single global latent code with a grid embedding indexed by shape identifier.

### H3D
H3D trains an SDF network on a large dataset of 3D scans, then fixes its parameters [S3]. It then trains an implicit neural rendering model using the fixed SDF as a prior [S3]. After convergence, it unfreezes the SDF parameters and continues training for fine-tuning [S3].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Trained for 2000 epochs with a batch size of 24 [S1, unofficial]. Uses a StepLR scheduler with step size 500 and gamma 0.5 [S1, unofficial].
**Scaling:** Not given in the sources.
**Strengths and Limitations:** Not given in the sources.
**When to Use:** Not given in the sources.
**When Not to Use:** Not given in the sources.

## Background
The training procedure for the DeepSDF model is documented in [S1, unofficial] and [S2, unofficial] as a joint optimization of network weights and shape-specific latent codes using L1 loss [S1, S2, unofficial]. The H3D variant [S3] extends this by pre-training an SDF on a large dataset, freezing its parameters for implicit neural rendering, and unfreezing for fine-tuning after convergence [S3].

## Sources
[S1] TurtleJayWang/VC-SDFGen2, https://github.com/TurtleJayWang/VC-SDFGen2, fetched 2026-10-28 (unofficial)
[S2] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
[S3] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
