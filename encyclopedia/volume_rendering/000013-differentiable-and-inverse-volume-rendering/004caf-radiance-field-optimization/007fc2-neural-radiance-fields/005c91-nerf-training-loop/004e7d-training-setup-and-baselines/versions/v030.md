# Training Setup and Baselines
## Overview
This family defines the training configurations and baseline methods for optimizing Neural Radiance Fields (NeRF) and related volumetric representations [G]. It establishes performance upper bounds (e.g., NeRF-GT), adapts generative protocols (StyleGAN2), and implements specific architectural optimizations (Nerfstudio, NLR) to solve the problem of differentiable volume rendering optimization [G]. It differs from sibling articles by focusing on the specific hyperparameters, data pipelines, and baseline architectures rather than the general loop structure, scheduling, or loss functions [G].

## Shared principles
All methods in this family rely on the differentiable volume rendering integral to compute predicted pixel colors $\mathbf{C}_{pred}$ from a set of sampled points along rays [G]. For a ray $\mathbf{r}$, the color is computed as:
$$ \mathbf{C}_{pred} = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i $$
where $\mathbf{c}_i$ is the color at sample point $i$, $\alpha_i$ is the opacity, and $T_i$ is the transmittance [G]. The opacity is defined as:
$$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
and the transmittance as:
$$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
where $\sigma_i$ is the volume density and $\delta_i$ is the distance between sample points $i-1$ and $i$ [G].

Numerical stability is critical for these calculations [G]. The product $\sigma_i \delta_i$ must be clamped to prevent underflow in transmittance $T_i$ or overflow in opacity $\alpha_i$ [G].

Optimization is typically performed using gradient-based methods (e.g., Adam, RMSprop) to minimize a loss function $\mathcal{L}$ between the rendered image and the ground truth image $\mathbf{I}_{gt}$ [G].

## Subtopics

### [NeRF-GT Baseline Training Setup](11349-nerf-gt-baseline-training-setup.md)
Establishes a ground-truth reference for NeRF optimization by training directly on High Dynamic Range (HDR) views. It solves the problem of establishing a performance upper bound for methods operating on Low Dynamic Range (LDR) data. It differs from standard NeRF training [13271-nerf-training-setup.md] by utilizing HDR inputs and a specific tone-mapping loss strategy, and from DBARF [11583-dbarf.md] by relying on accurate initial poses and explicit HDR supervision.

### [StyleGAN2 Training Configuration](12972-stylegan2-training-configuration.md)
Adapts the StyleGAN2 training protocol for 3D-aware radiance field synthesis. It addresses the conflict between generative noise injection and 3D geometric consistency. It differs from standard NeRF baselines by replacing MSE reconstruction with adversarial training, utilizing equalized learning rates, mixed precision, and specific regularization strategies (R1) to stabilize GAN convergence in a volumetric setting.

### [NeRF Training Setup](13271-nerf-training-setup.md)
Defines the training configuration for NeRF-based models using the Nerfstudio library, leveraging NerfAcc and Instant-NGP for fast convergence on static scenes. It is distinguished from standard NeRF implementations by replacing the positionally encoded 3D position input with a pre-sampled 64-dimensional feature vector, thereby omitting positional encoding on the feature vector itself. This setup targets static scenes with minimal dynamic elements.

### [NLR Baseline](15254-nlr-baseline.md)
Serves as a foundational method for differentiable volume rendering, establishing a performance benchmark for neural radiance field optimization. It is distinguished from its siblings by its specific implementation of the Neural Lumigraph Representation, which typically exhibits higher per-iteration computational costs compared to standard NeRF or IDR baselines due to its representation of the light field.

### NeuralVDB Hyperparameter Configuration
Configures the training of hierarchical neural networks for sparse volume representation [S1, unofficial].
- **Step:** The batch sampling strategy is either drawing $2^{16}$ random samples per epoch, or resampling a subset of input voxels at fixed intervals and drawing $2^{12}$ batches per epoch [S1, unofficial]. The resampling subset size is determined by the number of resampling intervals (100 or 500) multiplied by the batch size [S1, unofficial]. Resampling is used when fine details with thin structures are critical [S1, unofficial].
- **Parameter:** The subdomain size must be a multiple of 512. Too large wastes compute on empty subdomains; too small increases dispatch overhead and causes dominant overlapping halo regions leading to redundant computation [S1, unofficial]. The network width for level-1 networks is half that of level-0 networks [S1, unofficial]. The default starting point is level-0 width 128 and depth 3 [S1, unofficial]. Four layers are used for volumes requiring more detail capture [S1, unofficial]. The optimizer is Adam with a default learning rate of 0.001 [S1, unofficial]. The decay is 0.975 every 100 epochs (no resampling) or 0.75 every 1,000 epochs (with resampling) [S1, unofficial]. The maximum epochs are 2,500 for non-resampled cases, with more for resampled cases [S1, unofficial].
- **Comparison:** Dense grid training produces the highest noise. Block grid (dense leaf nodes without active masks) reduces noise but still shows visible fog artifacts [S1, unofficial]. Sparse VDB with active voxel masks yields the best visual quality and low noise reconstruction [S1, unofficial].

### Neural Codebook Training Configuration
Configures the training of Neural Codebooks (NCB) per scene [S2].
- **Step:** The learning rate is multiplied by 0.3 for every 5,000 iterations [S2]. The trained NCB is cast to float16 after training [S2].
- **Parameter:** The optimizer is Adam with $\beta_1 = 0.9$ and $\beta_2 = 0.999$ [S2]. The weight decay is $1e-5$ [S2]. The initial learning rate is $5e-3$ [S2]. The total training iterations are 20,000 [S2]. The batch size is 100,000 voxels [S2].

## Background
The concept of training NeRF baselines originated with the original NeRF paper, which established the standard volume rendering integral and optimization loop [G]. The NeRF-GT baseline was introduced to address the limitations of LDR training data by providing an HDR upper bound [G]. The adaptation of StyleGAN2 for 3D-aware synthesis (e.g., VoxGRAF, GSN) emerged to combine generative capabilities with volumetric consistency [G]. The Nerfstudio library and Instant-NGP optimizations were developed to accelerate NeRF training on static scenes [G]. The NeuralVDB approach was introduced to handle high-resolution sparse volumes using hierarchical neural networks [S1, unofficial]. The Neural Codebook method trains separate codebooks per scene using Adam optimization [S2].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
[S2] Compact Real-Time Radiance Fields with Neural Codebook, https://doi.org/10.1109/icme55011.2023.00374, fetched 2026-10-26
