# VoxelSDF Training Loop

Also called: Training Procedure (L1 Loss + Adam + StepLR), VoxelSDF Training Procedure

## Overview
The VoxelSDF Training Loop optimizes a VoxelSDF decoder and its learnable voxelized latent embedding grid using L1 loss, the Adam optimizer with separate learning rates, and a StepLR scheduler [S1, unofficial]. It builds on the DeepSDF framework by replacing the single global latent code with a grid embedding indexed by shape identifier [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Batches of 3D points, ground-truth SDF values, and shape indices from a dataloader (e.g., ShapeNetSDF) [S1, unofficial].
*   **Output:** Updated parameters for the VoxelSDF decoder (MLP) and the GridEmbedding tensor [S1, unofficial].

**Data Structures:**
*   **GridEmbedding:** A learnable tensor storing latent codes for each shape, accessed via `embeddings(index)` [S1, unofficial].
*   **Model:** The VoxelSDF decoder network that takes latent codes and 3D points as input [S1, unofficial].
*   **Optimizer State:** Maintained by Adam optimizer with two parameter groups: model parameters and embedding parameters [S1, unofficial].

**Numbered Steps:**
1.  Initialize the `GridEmbedding` tensor for the dataset size [S1, unofficial].
2.  Initialize the Adam optimizer with separate learning rates for the model and embeddings [S1, unofficial].
3.  Initialize a StepLR scheduler with `step_size` epochs [S1, unofficial].
4.  For each epoch from `start_epoch` to `epochs`:
    a. Iterate through the dataloader [S1, unofficial].
    b. Move `points`, `sdfs`, and `index` to the target device [S1, unofficial].
    c. Retrieve latent codes: `latent_codes = embeddings(index)` [S1, unofficial].
    d. Forward pass: `sdf_pred = model(latent_codes, points)` [S1, unofficial].
    e. Reshape `sdf_pred` and `sdfs` to `(real_batch_size, -1)` [S1, unofficial].
    f. Compute L1 loss between predicted and target SDFs [S1, unofficial].
    g. Zero gradients, perform backward pass, and step the optimizer [S1, unofficial].
    h. Accumulate the epoch loss [S1, unofficial].
5.  Step the learning rate scheduler after each epoch [S1, unofficial].
6.  Save the model state dict and embedding state dict every 100 epochs [S1, unofficial].
7.  Log the epoch loss [S1, unofficial].

**Formulas:**
*   **L1 Loss:** $L = \frac{1}{N} \sum_{i=1}^{N} | \hat{y}_i - y_i |$, where $\hat{y}_i$ is the predicted SDF and $y_i$ is the ground truth SDF [S1, unofficial].

**Parameters:**
*   **Learning Rate (Model):** $1 \times 10^{-4}$ [S1, unofficial].
*   **Learning Rate (Embeddings):** $1 \times 10^{-2}$ [S1, unofficial].
*   **Step Size (Scheduler):** 100 epochs (default) [S1, unofficial].
*   **Batch Size:** Not given in the sources.
*   **Total Epochs:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Device Placement:** Points, SDFs, and indices must be moved to the correct device before computation [S1, unofficial].
*   **Reshaping:** Predictions and targets must be reshaped to `(real_batch_size, -1)` before loss computation to match the batch dimension [S1, unofficial].
*   **Gradient Zeroing:** Gradients must be zeroed before each backward pass to prevent accumulation [S1, unofficial].
*   **Checkpointing:** Models are saved every 100 epochs; intermediate epochs are not saved by default [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np
import os

class VoxelSDFTrainer:
    def __init__(self, model, embeddings, dataloader, epochs=1000, start_epoch=0, result_dir="./results"):
        self.model = model
        self.embeddings = embeddings
        self.dataloader = dataloader
        self.epochs = epochs
        self.start_epoch = start_epoch
        self.result_dir = result_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize optimizer with separate learning rates
        self.optimizer = torch.optim.Adam([
            {"params": self.model.parameters(), "lr": 1e-4},
            {"params": self.embeddings.parameters(), "lr": 1e-2}
        ])
        
        # gamma not specified in sources [G]
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=100)
        
        # Initialize criterion
        self.criterion = nn.L1Loss()
        
        self.losses = []

    def train(self):
        for e in range(self.start_epoch, self.epochs + 1):
            epoch_loss = 0
            for points, sdfs, index in self.dataloader:
                # Move data to device
                points = points.to(self.device)
                sdfs = sdfs.to(self.device)
                index = index.to(self.device)
                
                real_batch_size = index.shape[0]
                
                # Forward pass
                latent_codes = self.embeddings(index)
                sdf_pred = self.model(latent_codes, points)
                
                # Reshape for loss computation
                sdf_pred = sdf_pred.view(real_batch_size, -1)
                sdfs = sdfs.view(real_batch_size, -1)
                
                # Compute loss
                loss = self.criterion(sdf_pred, sdfs)
                
                # Backward pass and optimization
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
            # Step scheduler after each epoch
            self.scheduler.step()
            
            # Save model every 100 epochs
            if e % 100 == 0:
                self.save_model(e)
                np.save(os.path.join(self.result_dir, "losses.npy"), np.array(self.losses))
                
            self.losses.append(epoch_loss)
            yield e, self.losses

    def save_model(self, epoch):
        model_path = os.path.join(self.result_dir, f"voxel_sdf_epoch_{epoch}.param")
        embedding_path = os.path.join(self.result_dir, f"embeddings_epoch_{epoch}.param")
        torch.save(self.model.state_dict(), model_path)
        torch.save(self.embeddings.state_dict(), embedding_path)

    def load_model(self, epoch):
        model_path = os.path.join(self.result_dir, f"voxel_sdf_epoch_{epoch}.param")
        embedding_path = os.path.join(self.result_dir, f"embeddings_epoch_{epoch}.param")
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.embeddings.load_state_dict(torch.load(embedding_path, weights_only=True))
```

## Subtopics

### [MetaSDF](19189-metasdf.md)
MetaSDF is a method for learning a prior over signed distance function (SDF) shape spaces by treating shape reconstruction as a meta-learning problem, where a neural network is specialized to a new shape via few steps of gradient descent on context observations. It sets itself apart from auto-decoder frameworks by performing specialization in the forward pass via a fixed number of gradient steps, making it an order of magnitude faster at inference, and from pooling-based set-encoders by avoiding the underfitting of context sets.

### [SDF Training Step](19737-sdf-training-step.md)
The SDF Training Step optimizes a VoxelSDF decoder that predicts Signed Distance Function (SDF) values for 3D points by interpolating features from a voxelized latent embedding grid. It differs from global implicit representations like DeepSDF by conditioning the network on localized voxel features rather than a single global latent code.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method is implemented in the VC-SDFGen repository [S1, unofficial]. It extends the DeepSDF framework by introducing a voxelized latent code structure instead of a single global latent code [S1, unofficial].

## Sources
[S1] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
