# Grendel

Also called: distributed 3DGS training system

## Overview
Grendel is a distributed training system for 3D Gaussian Splatting that partitions parameters and parallelizes computation across multiple GPUs to overcome single-GPU memory constraints in high-resolution and large-scale reconstruction [S1]. It distinguishes itself by exploiting mixed parallelism (Gaussian-wise and pixel-wise) and spatial locality to handle dynamic, unbalanced workloads, while supporting batched training with multiple camera views to improve GPU utilization [S1]. Unlike systems that rely on dense weight sharding or divide-and-conquer cell partitioning, Grendel uses sparse all-to-all communication to transfer only relevant Gaussians and employs dynamic load balancing to maintain efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ with parameters and optimizer states; a batch of $B$ training images with corresponding camera poses; a set of $G$ GPUs [S1].
*   **Outputs:** Optimized 3D Gaussian parameters and rendered images matching the input batch [S1].

**Data Structures:**
*   **Gaussian Partition:** The set of Gaussians is partitioned uniformly across $G$ GPUs [S1]. Each GPU stores a subset of Gaussian parameters (mean, covariance, opacity, spherical harmonics) and their corresponding optimizer states (Adam moments) [S1].
*   **Pixel Block:** Images are partitioned into $16 \times 16$-pixel blocks [S1].
*   **Runtime Estimates:** A history of rendering times for each pixel block is maintained to estimate computational load [S1].

**Numbered Steps:**
1.  **Gaussian-wise Distribution (Forward):** Partition the 3D Gaussians, including parameters and optimizer states, uniformly across all $G$ GPUs [S1]. Each GPU independently computes the Gaussian transformation (projection to screen space) for its assigned subset of Gaussians [S1].
2.  **Pixel-wise Distribution Setup:** Partition each image in the training batch into $16 \times 16$-pixel blocks [S1]. Serialize these blocks and distribute consecutive subsequences of blocks to different GPUs using an adaptive strategy based on estimated runtime [S1]. Assign contiguous image areas to GPUs to exploit spatial locality and minimize communication overhead [S1]. A single GPU may be assigned blocks from different images in the batch [S1].
3.  **Sparse All-to-All Communication (Forward):** Each GPU determines the set of Gaussians from its local partition that intersect with the pixels in its assigned pixel partition [S1]. Perform a sparse all-to-all communication where each GPU sends the relevant Gaussians to the GPUs responsible for the pixels they intersect, and receives Gaussians from other GPUs that intersect with its assigned pixels [S1]. This step leverages spatial locality, as each pixel partition only requires a small subset of all Gaussians [S1].
4.  **Rendering and Loss Computation:** Each GPU renders its assigned pixel blocks using the received Gaussians and computes the loss against the ground truth images [S1].
5.  **Sparse All-to-All Communication (Backward):** Perform a reversed all-to-all communication to aggregate gradients and update the Gaussian parameters [S1].
6.  **Optimizer Update:** Each GPU updates the parameters and optimizer states for the Gaussians in its local partition [S1].
7.  **Dynamic Load Balancing (Pixel-wise):** Record the rendering time of each pixel of each training image during every epoch after the first few [S1]. Compute the average per-pixel computation time for each GPU based on assigned blocks, measuring the running time (including image rendering, loss computation, and the corresponding backward computation) of each block [S1]. In subsequent iterations, re-split the images into $16 \times 16$ pixel blocks such that the sum of estimated computation times for pixels assigned to all GPUs is equal [S1]. This is achieved by calculating division points using cumulative runtime estimates (see Pseudocode) [S1].
8.  **Dynamic Load Balancing (Gaussian-wise):** Redistribute the 3D Gaussians uniformly across GPUs after every few densification steps (cloning and splitting) to restore uniformity, as newly added Gaussians cause imbalance due to varying densification rates [S1].

**Formulas and Parameters:**
To support batched training with batch size $B$, Grendel applies scaling rules derived from the Independent Gradients Hypothesis [S1]:
*   **Learning Rate:** $\lambda' = \lambda \times \sqrt{B}$, where $\lambda$ is the original learning rate and $\lambda'$ is the adjusted rate [S1].
*   **Momentum:** $\beta_1' = \beta_1^{\text{batch\_size}}$ and $\beta_2' = \beta_2^{\text{batch\_size}}$, where $\beta_1, \beta_2$ are the original Adam momentum parameters and $\beta_1', \beta_2'$ are the adjusted parameters [S1].
*   **Typical Values:** The maximum tested batch size is 32 [S1]. The block size for pixel-wise distribution and rebalancing is $16 \times 16$ pixels [S1].

**Pseudocode:**
The following pseudocode implements the calculation of division points for pixel-wise load balancing (Algorithm 1 from [S1]).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def calculate_division_points(estimated_runtimes: list, num_gpus: int) -> list:
    """
    Calculate division points to split pixel blocks among GPUs for load balancing.
    
    Args:
        estimated_runtimes: List of estimated runtimes for each pixel block (ET).
        num_gpus: Number of GPUs (G).
        
    Returns:
        Division points (DP) indices to split the blocks.
    """
    ET = torch.tensor(estimated_runtimes, dtype=torch.float32)
    B = len(ET)
    G = num_gpus
    
    # 1: CT <- TORCH.CUMSUM(ET)
    CT = torch.cumsum(ET, dim=0)
    
    # 2: ETgpu <- CT[B-1]/G
    ETgpu = CT[B - 1] / G
    
    # 3: TH <- TORCH.ARANGE(0, G) * ETgpu
    TH = torch.arange(0, G, dtype=torch.float32) * ETgpu
    
    # 4: DP <- TORCH.SEARCHSORTED(CT, TH)
    DP = torch.searchsorted(CT, TH)
    
    # 5: return DP
    return DP.tolist()
```

**Edge Cases and Pitfalls:**
*   **Gradient Correlation:** Increasing batch size without adjusting hyperparameters leads to unstable and inefficient training [S1]. The Independent Gradients Hypothesis assumes gradients from different views are independent, but cameras with similar poses offer similar gradients, causing correlation and sparsity changes as batch size increases [S1].
*   **Workload Imbalance:** Static workload partitioning is suboptimal due to dynamic and unbalanced workloads caused by varying Gaussian densities and scene complexity [S1].
*   **Densification Imbalance:** Newly added Gaussians from cloning and splitting cause distribution imbalance, requiring periodic redistribution [S1].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources, but the system achieves linear speedup for the Gaussian transformation step through parallelization [S1].
*   **Memory Complexity:** Memory usage per GPU is reduced by partitioning Gaussians and optimizer states, allowing for larger total scene sizes than single-GPU limits [S1].
*   **Measured Performance:** On the Rubble scene (3436x4591), Grendel achieves 21.7 images per second on 4 GPUs compared to 8.8 images per second on 1 GPU [S1]. On the Matrixcity Block-all scene (1080x1920), Grendel achieves 76.8 images per second on 4 GPUs compared to 29.2 images per second on 1 GPU [S1]. On the Bicycle scene (1275x1920), Grendel achieves 80.3 images per second on 4 GPUs compared to 42.6 images per second on 1 GPU [S1]. For the Rubble scene, Grendel training time on 4 A100s is 51 minutes, compared to CityGS Official's 2 hours 3 minutes [S1]. For the Matrixcity Block-all scene, Grendel training time on 4 A100s is 54 minutes, compared to CityGS Official's 3 hours 31 minutes [S1]. For the Bicycle scene, Grendel training time on 4 A100s is 1 hour 13 minutes, compared to CityGS Official's 1 hour 20 minutes [S1]. On the 4K 'Rubble' dataset, distributing 40.4 million Gaussians across 16 GPUs achieves a test PSNR of 27.28, compared to 26.28 using 11.2 million Gaussians on a single GPU [S1].
*   **Scaling:** The system supports batched training up to a batch size of 32 and scales across multiple GPUs (tested up to 16 GPUs in evaluations) [S1].
*   **Strengths:** Handles high-resolution and large-scale scenes; supports batched training; dynamic load balancing adapts to workload changes; sparse communication reduces overhead compared to dense sharding [S1].
*   **Limitations:** Requires careful hyperparameter scaling for large batches; communication overhead exists for sparse all-to-all operations; dynamic rebalancing adds computational overhead [S1].

## Background
Grendel was introduced in the paper "On Scaling Up 3D Gaussian Splatting Training" [S1]. It addresses the limitations of single-GPU 3DGS training, which is constrained by memory and cannot handle high-resolution, large-scale reconstruction tasks effectively [S1]. The system was developed to enable distributed training by exploiting the mixed parallelism and spatial locality inherent in 3DGS rendering [S1].

## Sources
[S1] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
