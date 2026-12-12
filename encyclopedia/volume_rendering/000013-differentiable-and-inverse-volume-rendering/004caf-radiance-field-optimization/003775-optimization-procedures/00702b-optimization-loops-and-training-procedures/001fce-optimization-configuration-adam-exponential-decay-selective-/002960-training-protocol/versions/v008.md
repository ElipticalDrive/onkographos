# Training Protocol

Also called: DCCVT Optimization Setup, DCCVT Training Configuration

## Overview
The Training Protocol defines the standard optimization procedure for neural networks in volume rendering, encompassing optimizer settings, learning rate scheduling, and data augmentation strategies [S2]. It serves as the foundational configuration for training implicit representations, ensuring stable convergence and high-fidelity reconstruction of geometry and appearance [S2]. It sets itself apart from specialized solvers by focusing on the hyperparameter configuration and training schedule rather than the gradient computation method or loss function formulation itself [S2].

## How it works
**Inputs and Outputs**
- **Inputs**: Neural network parameters (weights and biases), training data (e.g., point clouds, images, or ray samples), and hyperparameters (learning rate, batch size, epochs/iterations) [S2, S3].
- **Outputs**: Optimized neural network parameters that minimize the reconstruction loss.

**Data Structures**
The protocol operates on standard neural network parameter tensors. Specific implementations may use additional structures for:
- **Ray Batches**: Collections of rays sampled for each optimization step [S3].
- **Point Clouds**: Input data for geometry reconstruction, potentially augmented with noise [S2].
- **Latent Codes**: Structured latent codes for appearance and geometry, which may have distinct learning rates [S5, unofficial].

**Steps**
1. **Initialization**: Initialize the neural network parameters [G]. Specific protocols may use learned initializations or standard random initialization [S1, S6]. For methods like DCCVT, both the method and its baseline (e.g., MTet) are initialized with the same initial sites to ensure fair comparison [S1].
2. **Optimizer Selection**: Select the Adam optimizer [S2, S3][S5, unofficial][S6][S7, unofficial][S8].
3. **Learning Rate Configuration**: Set the initial learning rate and beta parameters ($\beta_1, \beta_2$) [S2, S3][S5, unofficial][S6][S7, unofficial][S8].
4. **Learning Rate Scheduling**: Apply a learning rate schedule [S2, S3]. Common schedules include:
    - Linear warmup followed by cosine decay [S3].
    - Halving the learning rate every $N$ epochs/iterations [S2].
    - Multistep decay [S6].
    - Cosine annealing with plateau reduction [S7, unofficial].
5. **Training Loop**:
    - Sample training data (e.g., rays, points) [S3, S8].
    - Compute the forward pass to generate predictions (e.g., SDF or color/density) [S2, S4].
    - Compute the reconstruction loss (e.g., UNDC loss [S2] or data/Helmholtz loss [S8]).
    - Compute gradients and update parameters using the optimizer [S2, S3].
    - Apply data augmentation to input data if specified [S2].
    - Apply gradient clipping (e.g., max norm 1.0) [S7, unofficial].
    - Apply dropout if specified [S7, unofficial].
6. **Early Stopping**: Monitor validation performance (e.g., PSNR) and stop training if performance plateaus for a specified number of epochs [S7, unofficial].

**Formulas**
- **Adam Optimizer Update**:
  $$
  m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
  $$
  $$
  v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
  $$
  $$
  \hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
  $$
  $$
  \theta_t = \theta_{t-1} - \frac{\eta \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
  $$
  Where $\theta$ are parameters, $g_t$ is the gradient, $m_t$ and $v_t$ are first and second moment estimates, $\eta$ is the learning rate, and $\epsilon$ is a small constant for numerical stability [S2, S3][S5, unofficial][S6][S7, unofficial][S8].

- **Learning Rate Warmup**:
  $$
  \eta_t = \eta_{start} + (\eta_{end} - \eta_{start}) \frac{t}{T_{warmup}} \quad \text{for } t < T_{warmup}
  $$
  $$
  \eta_t = \eta_{end} \quad \text{for } t \ge T_{warmup}
  $$
  Where $T_{warmup}$ is the number of warmup iterations (e.g., 200) [S3].

- **Cosine Decay**:
  $$
  \eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min}) \left(1 + \cos\left(\frac{t - T_{warmup}}{T_{total} - T_{warmup}} \pi\right)\right)
  $$
  Where $T_{total}$ is the total number of iterations/epochs [S3][S7, unofficial].

**Parameters**
- **Optimizer**: Adam [S2, S3][S5, unofficial][S6][S7, unofficial][S8].
- **Learning Rate ($\eta$)**:
    - $1 \times 10^{-4}$ [S2].
    - $5 \times 10^{-4}$ [S1].
    - $1 \times 10^{-2}$ for point cloud attributes, $3 \times 10^{-3}$ for radiance field MLP [S3].
    - $5 \times 10^{-4}$ decaying to $5 \times 10^{-6}$ [S5, unofficial].
    - $2 \times 10^{-5}$ [S6].
    - $2 \times 10^{-4}$ [S7, unofficial].
    - $1 \times 10^{-5}$ [S8].
- **Beta Parameters ($\beta_1, \beta_2$)**:
    - $\beta_1 = 0.9, \beta_2 = 0.999$ [S2, S3, S6, S8].
    - $\beta_1 = 0.8, \beta_2 = 0.99$ [S1].
- **Batch Size**:
    - 1 (per shape) [S2].
    - 4096 rays [S3].
    - 1024 [S5, unofficial].
    - 16,000 [S6].
    - 8 [S8].
- **Iterations/Epochs**:
    - 400 epochs (SDF/voxel inputs), 250 epochs (point cloud inputs) [S2].
    - 1000, 3000, 20000 iterations [S3].
    - 300K iterations [S5, unofficial].
    - 30 pre-training epochs + 270 training epochs [S6].
    - 200 epochs [S7, unofficial].
    - 10,000 epochs [S8].
- **Data Augmentation**:
    - Random scaling and translation [S2][S5, unofficial].
    - Gaussian noise with standard deviation $\sigma = 0.5$ [S2].
- **Gradient Clipping**: Max norm 1.0 [S7, unofficial].
- **Dropout Rate**: 0.1 [S7, unofficial].
- **Loss Weighting**: Data loss and Helmholtz loss ratio 1:4 [S8].

**Edge Cases and Pitfalls**
- **Convergence Failure**: In early training stages, feature integration of all samples can cause convergence failure [S4]. A pilot network can be used to aid in finding coarse geometry [S4].
- **Overfitting**: Use early stopping based on validation PSNR to prevent overfitting [S7, unofficial].
- **Precision**: Use 32-bit floating point for training and inference, and 16-bit for model storage to balance accuracy and memory [S6]. Mixed precision training can also be used to reduce memory usage and speed up training [S7, unofficial].
- **Hardware Constraints**: Training time varies significantly with hardware [S3][S5, unofficial]. For example, 20,000 iterations take 1 hour on an NVIDIA RTX 4090 [S3], while 300,000 iterations take 10 hours on two NVIDIA Tesla V100 GPUs [S5, unofficial].

## Subtopics

### [Learned Initializations for Neural Fields](6509-learned-initializations-for-neural-fields.md)
This method addresses the inefficiency of optimizing coordinate-based neural networks from random weights for each new signal by applying meta-learning to derive optimal initial weight parameters. It sets itself apart from standard training protocols by decoupling the initialization phase from the specific instance optimization, allowing the network to start closer to the solution manifold of a target signal class (e.g., faces, 3D shapes). This results in faster convergence and improved generalization when only partial observations are available.

### [Training Protocol with Augmented Backgrounds and Density Prior](7043-training-protocol-with-augmented-backgrounds-and-density-pri.md)
This protocol defines a training schedule for neural volume rendering that combines background augmentation with density regularization to suppress floating artifacts and stabilize convergence. It addresses the instability of immediate background augmentation and the emergence of scene-matching floaters by enforcing a strict temporal sequence: constant-color initialization, followed by augmented backgrounds, and finally density priors.

### [Network Training Settings](7193-network-training-settings.md)
This article defines the standard hyperparameter configuration, activation functions, and regularization schemes for training neural volume rendering networks. It specifies the baseline architectural choices (PReLU, Sigmoid, Dropout) and optimization parameters (Adam optimizer, learning rates, step counts) that precede specialized training protocols like data augmentation or density priors.

### [X-GRM Training Configuration](13049-x-grm-training-configuration.md)
X-GRM is a large Gaussian reconstruction model designed for sparse-view X-ray to Computed Tomography (CT) reconstruction. This configuration defines the specific optimization protocol, including the AdamW optimizer settings, learning rate scheduling, and variable-view learning strategy, to train the model on synthetic radiographic projections. It distinguishes itself from other training protocols by employing a variable-number-of-views strategy during training to enhance robustness against sparse input views, combined with bFloat16 precision and gradient checkpointing for memory efficiency on large-scale GPU clusters.

### [VoxelTTO Training Configuration](17406-voxeltto-training-configuration.md)
VoxelTTO training configures the optimization of a voxel-aligned feed-forward 3D Gaussian Splatting (3DGS) module initialized from a frozen Visual Foundation Model (VFM). It solves the problem of adapting large pre-trained vision models to specific 3D reconstruction tasks via test-time optimization, keeping the VFM parameters frozen while optimizing only the lightweight 3DGS module. It differs from standard neural field training by employing a hybrid loss combining rendered depth/RGB with VFM-predicted depth alignment.

### Pilot Network for Early Training
A small neural network used during the early training stage to aid the model in finding coarse geometry, preventing convergence failure caused by feature integration of all samples [S4]. It uses a network architecture with two hidden layers, each with 64 neurons [S4]. The pilot network is only used in the first 300 training steps [S4]. After this training, the pilot network is discarded, and the proposed VFR framework is used for the remaining training steps (e.g., total 20K steps) [S4].

### UVA Training Configuration
Optimizer: Adam with learning rate decay from $5 \times 10^{-4}$ to $5 \times 10^{-6}$ [S5, unofficial]. Structured latent codes have a 10x learning rate relative to the base rate [S5, unofficial]. Motion field and canonical field are jointly trained for 300K iterations with a batch size of 1024 [S5, unofficial]. Training takes about 10 hours using two NVIDIA Tesla V100 GPUs [S5, unofficial].

### MoE-INR Training Configuration
Coordinates and target values are normalized to the range $[-1, 1]$ to match the output range of the $\sin(\cdot)$ activation function [S6]. Adam optimizer with initial learning rate $2 \times 10^{-5}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$ [S6]. Learning rate decays by half using a multistep scheduler [S6]. 32-bit floating point precision is used for both training and inference; 16-bit floating point is used for model storage [S6]. Batch size is set to 16,000 [S6]. Pre-train the model for 30 epochs, then train for 270 epochs [S6]. Parameter initialization follows the protocol established by Sitzmann et al. [S6].

### Unified Training Strategy
Optimizer: Adam, learning rate $2 \times 10^{-4}$ [S7, unofficial]. Epochs: 200 [S7, unofficial]. Early stopping: Patience 20 epochs based on validation PSNR [S7, unofficial]. Dropout rate: 0.1 [S7, unofficial]. Gradient clipping: Max norm 1.0 [S7, unofficial]. Learning rate scheduling: Cosine annealing; reduce LR by factor 0.5 when validation performance plateaus [S7, unofficial]. Training hardware: Apple M4 Pro with MPS backend [S7, unofficial]. Precision: Mixed precision training [S7, unofficial]. Ray batch resolution: Progressive schedule increasing over time (coarse to fine) [S7, unofficial]. Attention heads (for cross-attention if used): 8 [S7, unofficial].

### Physics-Informed Neural Networks (PINNs) for Volume Reconstruction
A physics-informed neural network approach for sound field reconstruction, implemented in PyTorch [S8]. Network architecture: 5 layers of a fully connected neural network with a hidden layer size of 256 [S8]. Train the model for 10,000 epochs on a single NVIDIA Tesla V100 GPU [S8]. Optimizer: Adam with a learning rate of $1.0 \times 10^{-5}$ [S8]. Batch size: 8 [S8]. Number of sampling points for calculating losses: 819 [S8]. Loss weighting coefficient: data loss and Helmholtz loss ratio 1:4 for the first epoch, maintained for subsequent epochs [S8].

## Operating characteristics
- **Time Complexity**: Training time scales with the number of iterations/epochs and the complexity of the neural network [S3][S5, unofficial]. For example, 20,000 iterations take 1 hour on an NVIDIA RTX 4090 [S3], while 300,000 iterations take 10 hours on two NVIDIA Tesla V100 GPUs [S5, unofficial].
- **Memory Complexity**: Memory usage depends on the batch size and the size of the neural network [G]. Mixed precision training can reduce memory usage [S7, unofficial].
- **Strengths**: The use of Adam optimizer and learning rate scheduling provides stable and efficient convergence for a wide range of neural volume rendering tasks [S2, S3]. Data augmentation improves robustness to noise and variations in input data [S2].
- **Limitations**: Training can be computationally expensive, especially for large networks and high-resolution data [S3][S5, unofficial]. Careful tuning of hyperparameters is required to avoid overfitting or underfitting [S7, unofficial].
- **When to Use**: Use this protocol as a baseline for training neural volume rendering models [S2]. Specialized protocols may be needed for specific tasks or hardware constraints [S2].

## Background
The Training Protocol is based on standard optimization procedures for neural networks, including the use of the Adam optimizer [S2, S3][S5, unofficial][S6][S7, unofficial][S8]. The Adam optimizer was introduced by Kingma and Ba in 2015 [S2, S3][S5, unofficial][S6][S7, unofficial][S8]. The protocol has been applied to various volume rendering tasks, including SDF reconstruction [S2], neural radiance field reconstruction [S3, S4], and physics-informed neural networks for sound field reconstruction [S8].

## Sources
[S1] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
[S2] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
[S3] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S4] Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://doi.org/10.52202/075280-2853, fetched 2026-10-26
[S5] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
[S6] PDF MoE-INR: Implicit Neural Representation with Mixture-of-Experts for ..., https://academicweb.nd.edu/~cwang11/papers/vis25-moeinr.pdf, fetched 2026-10-29
[S7] Limitations of NERF with pre-trained Vision Features for Few-Shot 3D Reconstruction, https://arxiv.org/abs/2506.18208v1, fetched 2026-10-26 (unofficial)
[S8] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
