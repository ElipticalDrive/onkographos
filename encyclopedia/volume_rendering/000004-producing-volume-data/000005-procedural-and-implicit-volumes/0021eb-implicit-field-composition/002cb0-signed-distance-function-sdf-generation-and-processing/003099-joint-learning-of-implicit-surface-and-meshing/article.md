# Joint Learning of Implicit Surface and Meshing

Also called: End-to-end SDF and Mesh Learning, Joint SDF-Mesh Optimization

## Overview
This method jointly optimizes a Signed Distance Function (SDF) and a reconstructed mesh in an end-to-end pipeline, predicting surface meshes directly from input images without relying on explicit mesh training data or proxy meshes [S1].

## How it works
**Inputs and Outputs:** The input consists of one or more images of the target object, and the output is the reconstructed surface mesh $M$ [S1].

**Data Structures:** The pipeline operates on a latent vector $\lambda$ encoding shape identity, a 3D regular grid $G$ of query points $\mathbf{x}$, the predicted SDF field $S_G = f_\theta(G)$, and the output mesh $M$ [S1].

**Architecture Components:** An image encoder (ResNet-18) maps input images to $\lambda$ [S1]. An implicit shape network (DeepSDF) conditioned on $\lambda$ predicts the SDF value $d(\mathbf{x})$ for any point $\mathbf{x}$ [S1]. A meshing network (SDC) takes $S_G$ as input and outputs mesh vertices and connectivity via a forward pass [S1].

**Training Schedule:** Phase 1 trains the DeepSDF network (with the image encoder) and the SDC network independently [S1]. Phase 2 jointly fine-tunes both networks for 200 epochs, using an image as input and the mesh $M$ as output [S1].

**Loss Function:** The joint optimization minimizes $\mathcal{L}_{\text{SVR}} = \mathcal{L}_{\text{SDF}} + \alpha_3 \mathcal{L}_{\text{SDR}} + \alpha_4 \mathcal{L}_{\text{D}}$ [S1]. $\mathcal{L}_{\text{SDF}}$ reconstructs the implicit representation (Eq. 8 in [S1]), $\mathcal{L}_{\text{SDR}}$ regularizes it (Eq. 7 in [S1]), and $\mathcal{L}_{\text{D}}$ trains the SDC network (Eq. 3 in [S1]). $\alpha_3$ and $\alpha_4$ are weighting hyperparameters [S1].

**Pitfalls:** The normal consistency loss $\mathcal{L}_N$ is explicitly omitted during joint training because noisy SDF evaluations cause instability [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
encoder = ResNet18()  # Maps images to latent vector lambda
deep_sdf = DeepSDF()  # Conditioned on lambda, predicts SDF d(x)
sdc_net = SDCNetwork()  # Takes SDF field SG, outputs mesh M

# Phase 1: Independent Training
# Train encoder + deep_sdf on image-to-SDF task
# Train sdc_net on SDF-to-mesh task
# (Detailed independent training steps are not provided in the sources)

# Phase 2: Joint Fine-tuning
optimizer = Optimizer(params=encoder.parameters() + deep_sdf.parameters() + sdc_net.parameters())
alpha_3 = 1.0  # Weight for SDF regularization
alpha_4 = 1.0  # Weight for SDC training
training_images = [...]  # Dataset of input images
ground_truth_sdf = [...]  # Ground truth SDF values for reconstruction
ground_truth_mesh = [...]  # Ground truth mesh for SDC training

for epoch in range(200):
    for image in training_images:
        # 1. Encode image to latent vector
        lambda_vec = encoder(image)

        # 2. Define query grid G
        G = create_regular_grid()  # Standard 3D grid of query points x

        # 3. Predict SDF values on grid
        sdf_values = deep_sdf(G, lambda_vec)

        # 4. Reconstruct mesh using SDC
        mesh = sdc_net(sdf_values)

        # 5. Compute Loss
        # L_SDF computes reconstruction loss per Eq. 8 in [S1]
        loss_sdf = 0.0  # Not given in the sources
        # L_SDR computes regularization loss per Eq. 7 in [S1]
        loss_sdr = 0.0  # Not given in the sources
        # L_D computes SDC training loss per Eq. 3 in [S1]
        loss_d = 0.0  # Not given in the sources

        # Combined Loss
        loss = loss_sdf + alpha_3 * loss_sdr + alpha_4 * loss_d

        # 6. Backpropagate
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Subtopics

### [SDF Fusion](22631-sdf-fusion.md)
SDF Fusion fuses multi-view depth and normal data into a Truncated Signed Distance Function (TSDF) volume and a weighted color volume by raycasting from camera to voxel centers, accumulating signed distances and colors via weighted averaging. It is distinguished by its application in joint learning pipelines where SMPL body priors provide rough features and multi-view inputs provide detailed features, which are fused to jointly learn the SDF for 3D reconstruction.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Eliminates the need for explicit mesh data or proxy meshes during training, allowing for end-to-end optimization of both the implicit field and the mesh geometry [S1].
*   **Limitations:** The method is sensitive to noisy SDF evaluations, necessitating the exclusion of normal consistency losses which can destabilize training [S1].
*   **When to use:** When predicting meshes directly from images is required without access to explicit mesh annotations or proxy generation steps [S1].

## Background
This method was introduced in the paper "Self-Supervised Dual Contouring" [S1]. It builds on the DeepSDF architecture [S1] and the SDC network [S1]. The approach addresses the limitations of existing data-driven meshing methods that rely on explicit mesh data or axiomatically produced proxy meshes [S1].

## Sources
[S1] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
