# Network Training Settings

Also called: Activation and Dropout, General Network Configuration

## Overview
This article defines the standard hyperparameter configuration, activation functions, and regularization schemes for training neural volume rendering networks [S1, S2, unofficial][S3]. It specifies the baseline architectural choices (PReLU, Sigmoid, Dropout) and optimization parameters (Adam optimizer, learning rates, step counts) that precede specialized training protocols like data augmentation or density priors.

## How it works
**Inputs and Outputs**: Training images and camera poses are provided as inputs, and optimized network weights along with rendered images are produced as outputs [S1, S2, unofficial].

**Data Structures and Layouts**: The network architecture employs residual blocks with specific channel configurations [S2, unofficial]. A 3D residual block consists of two $3\times3\times3$ 3D convolutions, a PReLU activation, and a shortcut connection that adds the input to the output of the second convolution [S2, unofficial]. A 2D residual block replaces the 3D convolutions with 2D convolutions [S2, unofficial]. For architectures like RenderNet, the 3D input encoder uses 3D convolutions with channels $\{8, 16, 16\}$, kernel sizes $\{5, 3, 3\}$, and strides $\{2, 2, 1\}$ [S2, unofficial].

**Numbered Steps**:
1. Initialize the network with PReLU activations for all layers except the final layer, which uses Sigmoid [S2, unofficial].
2. Apply a dropout probability of $0.5$ after every convolution, excluding convolutions inside residual blocks [S2, unofficial].
3. Configure the Adam optimizer with a learning rate of $0.0005$ for virtual camera optimization [S1, unofficial].
4. Set regularization weights to $\lambda_s = 0.01$, $\lambda_n = 0.005$, $\lambda_{pc} = 0.01$, and $\gamma = 0.1$ [S1, unofficial].
5. Execute training for $60,000$ total steps, divided into a mirror plane prediction stage ($1,000$ steps for synthetic datasets, $1,500$ steps for real Mirror-NeRF datasets) and a virtual camera optimization stage ($10,000$ steps) [S1, unofficial].
6. For opacity Transfer Function (TF) latent spaces, validate dimensionalities $4, 8, 16, 32, 64$ by modifying the architecture to output $64\times64$ images, set the L1 loss weight $\lambda = 0$, and select dimension $8$ [S3].

**Formulas**: The regularization terms use weights $\lambda_s = 0.01$, $\lambda_n = 0.005$, $\lambda_{pc} = 0.01$, and $\gamma = 0.1$ [S1, unofficial]. The L1 loss weight for latent space validation is explicitly set to $\lambda = 0$ [S3].

**Parameters**: Learning rate is $0.0005$ [S1, unofficial]. Total training steps are $60,000$ [S1, unofficial]. Mirror plane prediction steps are $1,000$ (synthetic) or $1,500$ (real) [S1, unofficial]. Virtual camera optimization steps are $10,000$ [S1, unofficial]. Dropout probability is $0.5$ [S2, unofficial]. Optimal opacity TF latent dimension is $8$ [S3].

**Edge Cases and Pitfalls**: Dropout must be explicitly disabled for convolutions within residual blocks to preserve shortcut connections [S2, unofficial]. Overestimating the latent space dimensionality causes poorer generalization and makes the TF latent space significantly more difficult to sample [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class TrainingConfig:
    def __init__(self):
        self.learning_rate = 0.0005
        self.total_steps = 60000
        self.mirror_plane_steps_synthetic = 1000
        self.mirror_plane_steps_real = 1500
        self.virtual_camera_steps = 10000
        self.lambda_s = 0.01
        self.lambda_n = 0.005
        self.lambda_pc = 0.01
        self.gamma = 0.1
        self.dropout_prob = 0.5
        self.latent_dim = 8
        self.l1_loss_weight_for_latent = 0.0

    def get_activation(self, layer_index, total_layers):
        if layer_index == total_layers - 1:
            return "Sigmoid"
        return "PReLU"

    def apply_dropout(self, is_training, is_residual):
        if not is_training:
            return 0.0
        if is_residual:
            return 0.0
        return self.dropout_prob
```

## Subtopics

### Latent Space Dimensionality Validation
A validation process comparing networks with different latent space dimensionalities ($4, 8, 16, 32, 64$) to determine the optimal dimension for capturing shape variations [S3]. It involves modifying the architecture to produce $64\times64$ images to reduce computational burden and setting the L1 loss weight $\lambda=0$ to isolate shape impact [S3]. Dimension $8$ is found to be optimal for the Combustion dataset, balancing image quality and sampling difficulty [S3]. Overestimating dimensionality harms generalization and sampling [S3].

## Operating characteristics
- **Hardware**: Training is conducted on a single NVIDIA V100 GPU [S1, unofficial]. Rendering speed tests may use an RTX 4090 [S1, unofficial].
- **Complexity**: The use of 3D convolutions and residual blocks increases computational cost, necessitating reduced resolution ($64\times64$) for latent space validation experiments [S3].
- **Strengths**: The specific regularization weights stabilize mirror reflection and camera optimization [S1, unofficial].
- **Limitations**: High-dimensional latent spaces ($>8$) are difficult to sample and may generalize poorly [S3].

## Background
The activation and dropout scheme is detailed in RenderNet [S2, unofficial]. The optimization steps and regularization weights are derived from Mirror-NeRF [S1, unofficial]. The latent space dimensionality analysis comes from a generative model for volume rendering [S3].

## Sources
[S1] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S2] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S3] A Generative Model for Volume Rendering, https://doi.org/10.1109/tvcg.2018.2816059, fetched 2026-10-26
