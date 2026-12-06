# Distributed 3D Gaussian Splatting

Also called: Distributed 3D Gaussian Splatting for Scientific Visualization, Distributed 3D-GS, Multi-GPU 3D-GS

## Overview
Distributed 3D Gaussian Splatting is a multi-GPU extension of the 3D Gaussian Splatting (3D-GS) pipeline designed for scientific visualization [S1]. It solves the problem of single-GPU memory limits that prevent the reconstruction of large-scale scientific datasets (e.g., >11.2M Gaussians) by distributing optimization across multiple GPUs [S1]. Unlike single-GPU methods, it shards the global point cloud and Gaussian parameters across workers, enabling scalable processing of high-resolution data that exceeds the capacity of a single accelerator [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Scientific volume data, number of GPUs $K$, image resolution $R \times R$, number of synthetic views $V$ [S1].
*   **Output:** Distributed set of 3D Gaussian parameters $\{G_i\}$ optimized to match synthetic views, and rendered images [S1].

**Data Structures:**
The method relies on the standard 3D-GS Gaussian representation defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. Each Gaussian $G_i$ is defined by mean $\mu_i$, covariance $\Sigma_i$ (parameterized by rotation $R_i$ and scale $S_i$), opacity $\alpha_i$, and spherical harmonics coefficients $c_{i,lm}$ [S1]. The global set of $N$ Gaussians is partitioned into $K$ shards, where shard $k$ holds a subset of indices $\mathcal{I}_k$ such that $\bigcup_{k=1}^K \mathcal{I}_k = \{1, \dots, N\}$ and $\mathcal{I}_j \cap \mathcal{I}_k = \emptyset$ for $j \neq k$ [S1].

**Steps:**
1.  **Initialization:** Extract an isosurface point cloud directly from the scientific volume data using ParaView [S1]. Use these points to initialize the means $\mu_i$ of the Gaussian primitives, bypassing image-based reconstruction [S1].
2.  **View Generation:** Generate a set of synthetic camera views in a structured orbit [S1]. The number of views $V$ is set to 448 to support data complexity [S1].
3.  **Distribution:** Distribute the global point cloud and Gaussian parameters across $K$ GPUs [S1]. Each GPU $k$ stores the subset of Gaussians $\{G_i\}_{i \in \mathcal{I}_k}$ [S1].
4.  **Data Sharding:** Distribute the training data (synthetic views) across the workers [S1].
5.  **Training Loop:**
    a. Each GPU renders its local shard of Gaussians for its assigned views using the splatting algorithm [S1].
    b. Compute the loss (e.g., L1 + D-SSIM) between rendered images and ground truth [S1].
    c. Compute gradients for the local Gaussian parameters [S1].
    d. Synchronize gradients across all GPUs via a fused all-reduce scheme [S1].
    e. Update parameters using the optimizer (e.g., Adam) [S1].
6.  **Iteration:** Repeat step 5 until convergence [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Distributed 3D Gaussian Splatting Training
# Assumptions: distributed communication primitives are available, rank is self.rank, world_size is K

def extract_isosurface_points(volume_data):
    # Extract isosurface point cloud directly from scientific volume data using ParaView [S1]
    # Not given in the sources.
    return points

def init_gaussian_params(points):
    # Initialize Gaussian parameters from points [S1]
    # Not given in the sources.
    return gaussians

def shard_list(data, rank, world_size):
    # Distribute data across workers by index modulo world_size
    return [data[i] for i in range(len(data)) if i % world_size == rank]

def generate_synthetic_views(num_views, resolution):
    # Generate a set of synthetic camera views in a structured orbit [S1]
    # Not given in the sources.
    return views

def splat_render(gaussians, camera):
    # Project 3D Gaussians to 2D screen space and perform alpha blending [S1]
    # Not given in the sources.
    return rendered_image

def compute_loss(rendered, ground_truth):
    # Compute loss between rendered images and ground truth [S1]
    # Not given in the sources.
    return loss

def sync_gradients(gaussians, rank, world_size):
    # Synchronize gradients across all GPUs via a fused all-reduce scheme [S1]
    for param in gaussians.parameters():
        if param.grad is not None:
            # Sum gradients across all ranks and divide by world_size
            # Not given in the sources. Standard distributed all-reduce communication.
            param.grad = param.grad / world_size

def train_epoch(local_gaussians, local_views, rank, world_size):
    total_loss = 0.0
    for view in local_views:
        rendered_image = splat_render(local_gaussians, view.camera)
        loss = compute_loss(rendered_image, view.gt_image)
        total_loss += loss
        loss.backward()
    sync_gradients(local_gaussians, rank, world_size)
    # Update parameters using an optimizer (e.g., Adam) [S1]
    # Not given in the sources.
    for param in local_gaussians.parameters():
        param.data -= learning_rate * param.grad
    for param in local_gaussians.parameters():
        param.grad = None
    return total_loss / len(local_views)

def main(volume_data, num_gpus, num_views=448, resolution=(2048, 2048)):
    all_gaussians = init_gaussian_params(extract_isosurface_points(volume_data))
    views = generate_synthetic_views(num_views, resolution)
    local_gaussians = shard_list(all_gaussians, rank, world_size)
    local_views = shard_list(views, rank, world_size)
    num_epochs = 1000 # Not given in the sources.
    for epoch in range(num_epochs):
        loss = train_epoch(local_gaussians, local_views, rank, world_size)
        if rank == 0:
            print(f"Epoch {epoch}, Loss: {loss}")
```

**Parameters:**
*   **Number of synthetic views:** 448 [S1].
*   **Image resolutions:** 512x512, 1024x1024, 2048x2048 [S1].
*   **Hardware:** NVIDIA A100 GPUs [S1].

**Edge Cases and Pitfalls:**
*   **Memory Limits:** A single A100 GPU supports up to approximately 11.2M Gaussians [S1]. Datasets larger than this (e.g., Miranda with ~18M Gaussians) are infeasible on a single GPU and require distributed training [S1].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

## Subtopics

### BlitzGS
A method for fast inference. [BlitzGS](15088-blitzgs.md).

### GS-Cache Inference Framework
Optimizes inference caching. [GS-Cache Inference Framework](15588-gs-cache-inference-framework.md).

### Distributed Batched Rendering Loop
Manages batched rendering in distributed settings. [Distributed Batched Rendering Loop](18495-distributed-batched-rendering-loop.md).

### Online Image Rendering Placement
Handles dynamic placement of rendering tasks. [Online Image Rendering Placement](19195-online-image-rendering-placement.md).

### Grendel
The underlying distributed training design adapted from Grendel-GS. [Grendel](19770-grendel.md).

## Operating characteristics
*   **Time Complexity:** Training time decreases with the number of GPUs. For the Kingsnake dataset (4M Gaussians) at 2048x2048 resolution, training time drops from 48.00 minutes (1 GPU) to 8.50 minutes (4 GPUs), a 5.6x speedup [S1].
*   **Memory Complexity:** Scales linearly with the number of Gaussians per GPU. The method enables training of 18M Gaussians on 4 GPUs, whereas a single GPU fails due to memory limits [S1].
*   **Measured Performance:**
    *   **Kingsnake (4M Gaussians, 110.3 MB):** 4 GPUs, 2048x2048: PSNR 29.32, SSIM 0.97, LPIPS 0.03 [S1].
    *   **Miranda (18M Gaussians, 491 MB):** 4 GPUs, 2048x2048: PSNR 36.37, SSIM 0.99, LPIPS 0.011 [S1].
*   **Strengths:** Enables high-fidelity reconstruction of large-scale scientific data that exceeds single-GPU memory; improves training throughput [S1].
*   **Limitations:** Requires multi-GPU infrastructure; communication overhead from all-reduce synchronization [S1].
*   **When to use:** When the number of Gaussians exceeds ~11.2M (A100 limit) or when high-resolution training on large datasets is required [S1].
*   **When not to use:** For small datasets that fit within single-GPU memory, where the overhead of distribution is unnecessary [S1].

## Background
The method was presented by Mateevitsi, Papka, Petruzza, and Rizzi from the University of Illinois Chicago, Argonne National Laboratory, and Utah State University [S1]. The work builds on previous research by Sewell et al. [4] which demonstrated high-fidelity isosurface reconstruction using Gaussian primitives, and adapts the distributed training design from Grendel-GS [6] to enable scalable processing of large scientific datasets [S1]. It aims to integrate 3D-GS into HPC-based scientific workflows for real-time post hoc and in situ visualization [S1].

## Sources
[S1] Toward Distributed 3D Gaussian Splatting for High-Resolution Isosurface Visualization, https://doi.org/10.1109/escience65000.2025.00056, fetched 2026-10-29
