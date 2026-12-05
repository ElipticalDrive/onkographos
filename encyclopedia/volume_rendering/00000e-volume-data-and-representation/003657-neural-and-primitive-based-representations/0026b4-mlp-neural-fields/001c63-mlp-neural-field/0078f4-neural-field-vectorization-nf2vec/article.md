# Neural Field Vectorization (nf2vec)

Also called: Individual MLP, Individual methods, NF embedding, nf2vec

## Overview
Neural Field Vectorization (nf2vec) is a framework for embedding individual Neural Fields (NFs) into compact, fixed-size latent codes by processing their MLP weights directly, without querying the underlying field function [S1]. It solves the problem of applying standard deep learning pipelines (classification, retrieval, generation) to continuous 3D representations by converting variable-sized, high-dimensional weight matrices into a uniform vector representation [S1]. Unlike methods that require rendering images or point clouds from the NF before processing, nf2vec operates entirely in weight space, enabling constant-time inference regardless of the NF's resolution or complexity [S1]. It differs from [MLP Neural Field](1256-mlp-neural-field.md) by providing a mechanism to compress and process the field's parameters for downstream tasks, rather than just defining the field itself [G].

## How it works
**Inputs and Outputs:**
- **Input:** A Neural Field $f$ parameterized by an MLP with weights $\theta$. The MLP has input dimension $I$, output dimension $O$, $L+1$ hidden layers, and $H$ nodes per hidden layer [S1].
- **Output:** A compact latent embedding vector $z \in \mathbb{R}^{1024}$ [S1].

**Data Structures:**
The core data structure is the input matrix $P$, which stacks all weights and biases of the NF's MLP into a 2D matrix [S1].
- **Layer Matrices:**
  - Input layer: $P_I \in \mathbb{R}^{(I+1) \times H}$, formed by stacking weight matrix $W_I \in \mathbb{R}^{I \times H}$ and transposed bias vector $b_I^T \in \mathbb{R}^{1 \times H}$ [S1].
  - Hidden layers ($i=1 \dots L$): $P_i \in \mathbb{R}^{(H+1) \times H}$, formed by stacking weight matrix $W_i \in \mathbb{R}^{H \times H}$ and transposed bias vector $b_i^T \in \mathbb{R}^{1 \times H}$ [S1].
  - Output layer: $P_O \in \mathbb{R}^{(H+1) \times O}$, formed by stacking weight matrix $W_O \in \mathbb{R}^{H \times O}$ and transposed bias vector $b_O^T \in \mathbb{R}^{1 \times O}$ [S1].
- **Stacked Matrix $P$:**
  - $P_O$ is padded with zeros to match the column dimension $H$ of the other matrices [S1].
  - $P$ is constructed by vertically stacking $P_I$, all $P_i$ for $i=1 \dots L$, and the padded $P_O$ [S1].
  - Dimensions of $P$: $S \times H$, where $S = (I + 1) + L(H + 1) + (H + 1)$ [S1].

**Encoder Architecture:**
The encoder processes $P$ through a series of linear layers with Batch Normalization and ReLU activations, followed by max-pooling [S1].
- **Layers:** Four linear layers with feature dimensions $[512, 512, 1024, 1024]$ [S1].
- **Processing:** Each linear layer processes each row of the input matrix independently.
- **Aggregation:** Final max-pooling compresses all rows of the processed matrix into a single row, producing the 1024-dimensional embedding [S1].

**Decoder (Implicit Decoder):**
Used during training to supervise the encoder [S1]. It takes the embedding $z$ and a spatial coordinate $p$ to predict field values $\hat{f}(p)$ [S1].
- **Architecture:** 5 hidden layers with 512 features each [S1].
- **Note:** For NeRF processing, the decoder's layer dimensions are doubled compared to the standard architecture [S1].

**Training Protocol:**
1. **Pretext Task:** The encoder and implicit decoder are trained jointly [S1]. The encoder produces $z$ from $P$. The decoder predicts field values $\hat{f}(p)$ given $z$ and input coordinates $p$ [S1]. The loss minimizes the difference between $\hat{f}(p)$ and the actual field values $f(p)$ sampled from the NF [S1].
2. **Data Augmentation:** Offline data augmentation is applied to the 3D shapes used to generate the NFs [S1]. This involves random deformations and random color changes to each component of the original shapes [S1]. Online augmentation of weights is not used because there is no direct way to alter weights to augment shapes while preserving semantic meaning [S1].
3. **NF Configuration:** The source NFs typically use 4 hidden layers with 512 nodes each, using the SIREN activation function [S1]. For SIREN MLPs, the input and output layers are discarded when processing with nf2vec, as they do not provide beneficial information for downstream tasks [S1].

**Inference:**
At inference time, the learned encoder performs a single forward pass on the stacked weight matrix $P$ of an unseen NF to obtain the compact embedding $z$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class NF2VecEncoder(nn.Module):
    def __init__(self, hidden_dim: int, embedding_dim: int = 1024):
        super().__init__()
        # Four linear layers with features [512, 512, 1024, 1024]
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU()
        )

    def forward(self, P: torch.Tensor) -> torch.Tensor:
        # P shape: (S, H), where S is number of parameter rows, H is hidden dimension
        x = self.layers(P)
        # Max pool over the first dimension (S) to compress all rows into a single row
        embedding = torch.max(x, dim=0)[0]
        return embedding

def stack_nf_weights(W_in: torch.Tensor, b_in: torch.Tensor,
                     W_hiddens: list, b_hiddens: list,
                     W_out: torch.Tensor, b_out: torch.Tensor) -> torch.Tensor:
    """
    Stacks MLP weights and biases into matrix P.
    W_in: (I, H), b_in: (H,)
    W_hiddens: list of L tensors, each (H, H)
    b_hiddens: list of L tensors, each (H,)
    W_out: (O, H), b_out: (O,)
    Returns P: (S, H)
    """
    H = W_in.shape[1]
    # Input layer: P_I in R^(I+1)xH
    P_I = torch.cat([W_in, b_in.unsqueeze(0)], dim=0)

    # Hidden layers: L matrices P_i in R^(H+1)xH
    P_list = [P_I]
    for W_h, b_h in zip(W_hiddens, b_hiddens):
        P_i = torch.cat([W_h, b_h.unsqueeze(0)], dim=0)
        P_list.append(P_i)

    # Output layer: P_O in R^(H+1)xO, padded to match column dimension H
    P_O = torch.cat([W_out, b_out.unsqueeze(0)], dim=0)
    if P_O.shape[1] < H:
        padding = torch.zeros(P_O.shape[0], H - P_O.shape[1])
        P_O = torch.cat([P_O, padding], dim=1)
    P_list.append(P_O)

    return torch.cat(P_list, dim=0)
```

## Subtopics

### Shape Classification with nf2vec
Classifies point clouds, meshes, and voxel grids using nf2vec embeddings as input to a single unified architecture [S1]. nf2vec embeddings are augmented online with E-Stitchup [S1]. It uses the same simple fully connected classifier (three layers with 1024, 512, and 128 features) for all modalities, whereas baselines require specialized architectures for each modality [S1]. Inference time is 0.001s, one order of magnitude faster than baselines at coarsest resolution (2048 points) [S1].

### Point Cloud Retrieval
A representation learning task using nf2vec embeddings where k-nearest-neighbours are selected and a Precision Score is computed comparing the classes of the query and retrieved shapes [S1]. nf2vec matches or exceeds PointNet++ performance with an average gap of 1.8 mAP [S1].

### Mapping between nf2vec Latent Spaces
Learning a mapping between nf2vec latent spaces for tasks like point cloud completion and surface reconstruction [S1]. This allows transferring information between different NF modalities (e.g., from point clouds to meshes) using the unified latent space [S1].

## Operating characteristics
**Time and Memory Complexity:**
- **Encoding Time:** Constant inference time of 0.001 seconds, regardless of point cloud resolution or NF size [S1].
- **Comparison:** Significantly faster than baseline methods. Total inference time for nf2vec (encoding + classification) is 1.03ms, compared to 97.56ms for ResNet50 multi-view (excluding rendering time) [S1].
- **Memory:** The encoder scales gracefully with input NF size. For a 4-layer 512-neuron NF, the encoder has ~512K parameters, whereas a naive MLP encoder mapping 800K parameters to 1024 dimensions would require ~800M parameters [S1].

**Measured Performance:**
- **Point Cloud Retrieval (ModelNet40):** mAP@1: 81.7, mAP@5: 92.6, mAP@10: 95.1 [S1].
- **Point Cloud Retrieval (ShapeNet10):** mAP@1: 90.6, mAP@5: 96.7, mAP@10: 98.1 [S1].
- **Point Cloud Retrieval (ScanNet10):** mAP@1: 65.2, mAP@5: 87.5, mAP@10: 94.0 [S1].
- **Shape Classification (ModelNet40):** 87.0% accuracy [S1].
- **Shape Classification (ShapeNet10):** 93.3% accuracy [S1].
- **Shape Classification (ScanNet10):** 72.1% accuracy [S1].
- **Shape Classification (Manifold40):** 86.3% accuracy [S1].
- **Shape Classification (ShapeNet10 Voxels):** 93.0% accuracy [S1].

**Strengths and Limitations:**
- **Strengths:** Constant inference time independent of resolution; unified architecture for multiple input modalities (point clouds, meshes, voxels); high-fidelity reconstruction quality preserved in latent space; weight interpolation in latent space produces high-quality, 3D-consistent renderings, whereas averaging NeRF weights results in blurred renderings [S1].
- **Limitations:** Online data augmentation is not obvious for NFs; appearance and geometry are entangled in NeRFs, preventing independent control; performance can be inferior to state-of-the-art solutions on specific discrete representations [S1].

## Background
nf2vec was introduced in the paper "Deep Learning on Object-Centric 3D Neural Fields" [S1]. It addresses the challenge of applying deep learning to individual Neural Fields, which are continuous representations of 3D shapes (e.g., SDF, UDF, OF, RF) parameterized by MLPs [S1]. Prior methods often required rendering discrete representations (images, point clouds) before processing, which was computationally expensive and resolution-dependent [S1]. nf2vec enables direct processing of NF weights, facilitating tasks like classification, retrieval, and generation in a unified manner [S1].

## Sources
[S1] Deep Learning on Object-Centric 3D Neural Fields, https://doi.org/10.1109/tpami.2024.3430101, fetched 2026-10-27
