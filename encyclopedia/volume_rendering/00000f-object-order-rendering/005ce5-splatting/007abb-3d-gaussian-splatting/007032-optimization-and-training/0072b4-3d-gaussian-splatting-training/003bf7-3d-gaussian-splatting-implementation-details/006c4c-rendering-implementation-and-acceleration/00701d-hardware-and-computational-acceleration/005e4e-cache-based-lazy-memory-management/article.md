# Cache-based Lazy Memory Management

Also called: CLM (Cache-based Lazy Memory management)

## Overview
Cache-based Lazy Memory Management (CLM) is a memory offloading strategy that enables the training of large-scale 3D Gaussian Splatting (3DGS) scenes on a single consumer-grade GPU by keeping the majority of Gaussians in CPU memory and loading only the necessary subset into GPU memory per iteration [S1]. It distinguishes itself from naive offloading approaches by exploiting the inherent sparsity of 3DGS memory access patterns, caching overlapping Gaussians across views, and overlapping communication with computation to hide CPU-GPU transfer overheads [S1].

## How it works
### Inputs and Outputs
- **Input:** A set of posed training images (views) and a large scene representation consisting of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, where $N$ exceeds the GPU's memory capacity [S1].
- **Output:** Updated Gaussian parameters (position, covariance, spherical harmonics, opacity) stored in CPU memory, with a working subset loaded into GPU memory for rendering and gradient computation [S1].

### Data Structures
The scene is represented as a collection of 3D Gaussians [S1]. Each Gaussian $G_i$ contains 59 learnable parameters [S1].

**Gaussian Parameter Layout:**
Each parameter requires 16 bytes of storage during training: 4 bytes for the parameter value, 4 bytes for its gradient, and 8 bytes for the Adam optimizer state (two additional versions) [S1].

| Attribute | Parameters | Count |
| :--- | :--- | :--- |
| 3D Position | $x, y, z$ | 3 |
| Covariance | Scale ($3$) + Rotation ($4$) | 7 |
| Spherical Harmonics | Coefficients | 48 |
| Opacity | $\alpha$ | 1 |
| **Total** | | **59** |

**Memory Calculation:**
The memory required for the model state of $N$ Gaussians is calculated as:
$$ \text{Memory} = N \times 59 \times 4 \times 4 \text{ bytes} $$ [S1].

### Algorithm Steps
CLM operates by managing the lifecycle of Gaussian subsets between CPU and GPU memory based on spatial locality and access patterns [S1].

1. **Pre-compute Access Sets:** For each training view, compute the set of Gaussians that will be accessed ahead-of-time [S1].
2. **Cache Overlapping Gaussians:** Identify Gaussians accessed by multiple views and cache them in GPU memory to reduce communication volume during each training iteration [S1].
3. **Schedule Iterations for Spatial Locality:** Order training views such that consecutive views are spatially close, maximizing overlapped accesses across successive iterations and minimizing overall communication volume [S1].
4. **Overlap Communication and Computation:** Pipeline the training loop to overlap loading the required Gaussian subset from CPU to GPU, GPU computation (rasterization and forward pass), gradient computation (backward pass), and CPU computation (Adam optimizer updates) [S1]. Specifically, loading Gaussians for iteration $t+1$ overlaps with computation of iteration $t$ [S1].
5. **Update Parameters:** After the backward pass, gradients are transferred to the CPU [S1]. The Adam optimizer updates the parameters for the active subset directly in CPU memory [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state
cpu_gaussians = [None] * N  # CPU memory: list of Gaussian parameter arrays
gpu_cache = {}              # GPU memory: dict mapping index to GPU tensor
training_views = []         # List of camera pose objects
gt_images = []              # List of ground truth images
view_access_sets = []       # Pre-computed: view_access_sets[i] is a set of Gaussian indices for view i

def get_gpu_subset(view_index):
    needed = view_access_sets[view_index]
    cached = set(gpu_cache.keys())
    return needed - cached, needed

def load_gaussians(indices):
    for idx in indices:
        gpu_cache[idx] = cpu_gaussians[idx].to_gpu()

def rasterize(view, active_gaussians):
    # Projects active Gaussians to screen space, sorts by depth, alpha-blends
    return rendered_image

def compute_loss(rendered, target):
    # Computes differentiable loss (e.g., L1 + SSIM)
    return loss

def backward_pass(loss, active_gaussians):
    # Computes gradients for active Gaussians via autograd
    return gradients

def update_cpu_gaussians(indices, gradients):
    for idx in indices:
        cpu_gaussians[idx].adam_step(gradients[idx])

def schedule_for_locality(views):
    # Sorts views by camera position to maximize spatial locality
    return sorted(views, key=lambda v: v.position)

def train_loop():
    scheduled_views = schedule_for_locality(training_views)
    for i, view in enumerate(scheduled_views):
        to_load, needed = get_gpu_subset(i)
        if to_load:
            load_gaussians(to_load)
        active = {k: gpu_cache[k] for k in needed}
        gradients = backward_pass(compute_loss(rasterize(view, active), gt_images[i]), active)
        update_cpu_gaussians(needed, gradients)
```

### Edge Cases and Pitfalls
- **Naive Offloading Overhead:** Simply loading all Gaussians to the GPU or transferring data without overlapping computation incurs significant performance overhead due to CPU-GPU communication latency and the slowness of running the Adam optimizer on the CPU [S1].
- **Memory Capacity:** A consumer-grade GPU (e.g., RTX 4090 with 24GB VRAM) can only store the model state for approximately 26 million Gaussians, ignoring activation buffers [S1]. Scenes with more Gaussians (e.g., 100 million) require CLM [S1].
- **Cache Eviction:** If the spatial locality is poor or the cache size is too small, the overhead of frequent reloading may negate the benefits [S1]. CLM mitigates this by scheduling views to maximize spatial locality [S1].

## Operating characteristics
- **Time Complexity:** The per-iteration time is dominated by the maximum of communication time, GPU computation time, and CPU computation time due to pipelining [S1].
- **Memory Complexity:** GPU memory usage is proportional to the number of Gaussians accessed by a single view, not the total $N$ [S1].
- **Measured Performance:** CLM trains a scene with 100 million Gaussians on a consumer-grade GPU (RTX 4090) [S1]. It achieves output quality on par with (or better than) the state-of-the-art systems [S1].
- **Scaling:** Scales to large scenes without requiring multiple GPUs or reducing fidelity [S1].
- **Strengths:** Enables training of very large scenes on consumer hardware; maintains high rendering quality; reduces GPU memory requirements [S1].
- **Limitations:** Performance overhead exists compared to in-GPU training for small scenes; relies on effective scheduling and caching to hide communication latency [S1].

## Background
3D Gaussian Splatting (3DGS) represents scenes as a collection of anisotropic 3D Gaussians [S1]. Scaling 3DGS to large scenes is challenging due to high memory requirements (59 parameters per Gaussian, 16 bytes each) [S1]. Existing solutions use multiple GPUs or prune Gaussians, both with drawbacks [S1]. CLM removes this barrier by exploiting inherent sparsity and overlapping communication with computation [S1]. It was presented at ASPLOS ’26 [S1].

## Sources
[S1] CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting, https://doi.org/10.1145/3779212.3790140, fetched 2026-10-31
