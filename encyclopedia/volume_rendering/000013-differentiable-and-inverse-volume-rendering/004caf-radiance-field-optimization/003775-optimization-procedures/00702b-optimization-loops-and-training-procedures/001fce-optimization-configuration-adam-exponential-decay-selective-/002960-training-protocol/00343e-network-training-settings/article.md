# Network Training Settings

Also called: Activation and Dropout, General Network Configuration

## Overview
This article defines the standard hyperparameter configuration, activation functions, and regularization schemes for training neural radiance fields and volume rendering networks. It specifies the architectural choices (PReLU, Sigmoid, Dropout) and optimization parameters (Adam, learning rates, step counts) that serve as the baseline for differentiable rendering pipelines. It sets the stage for specific training protocols by establishing the core network behavior before applying data augmentation or specialized priors.

## How it works
The training configuration consists of architectural constraints, optimization settings, and regularization weights. These are applied uniformly across the network layers unless specified otherwise.

### Inputs and Outputs
- **Inputs**: Training images, camera poses, and optionally depth or normal maps.
- **Outputs**: Optimized network weights, latent codes (if applicable), and rendered images.

### Data Structures and Layouts
The network architecture typically employs residual blocks with specific channel configurations.
- **3D Residual Block**: Consists of two $3\times3\times3$ 3D convolutions, a PReLU activation, and a shortcut connection adding the input to the output of the second convolution [S2, unofficial].
- **2D Residual Block**: Similar to 3D but uses $2D$ convolutions [S2, unofficial].
- **Encoder**: For specific architectures like RenderNet, the 3D input encoder uses 3D convolutions with channels $\{8, 16, 16\}$, kernel sizes $\{5, 3, 3\}$, and strides $\{2, 2, 1\}$ [S2, unofficial].

### Activation and Dropout
- **Activation**: Parametric ReLU (PReLU) is used for all layers except the final layer, which uses a Sigmoid function [S2, unofficial].
- **Dropout**: A dropout probability of $0.5$ is applied during training after every convolution, except for convolutions within residual blocks [S2, unofficial].

### Optimization Parameters
- **Optimizer**: Adam [8] is used for virtual camera optimization [S1, unofficial].
- **Learning Rate**: Set to $0.0005$ for virtual camera optimization [S1, unofficial].
- **Total Steps**: $60,000$ training steps [S1, unofficial].
- **Stage-Specific Steps**:
    - Mirror plane prediction: $1,000$ steps for synthetic datasets, $1,500$ steps for real Mirror-NeRF datasets [S1, unofficial].
    - Virtual camera optimization: $10,000$ steps [S1, unofficial].

### Regularization Weights
The following weights are used for regularization terms in the loss function [S1, unofficial]:
- $\lambda_s = 0.01$
- $\lambda_n = 0.005$
- $\lambda_{pc} = 0.01$
- $\gamma = 0.1$

### Latent Space Dimensionality (Variant)
For opacity Transfer Function (TF) latent spaces, the dimensionality is a critical hyperparameter.
- **Validation Process**: Networks are compared with latent dimensions of $4, 8, 16, 32, 64$ [S3].
- **Configuration**: To reduce computational burden, the architecture is modified to produce $64\times64$ resolution images by removing the last few upsampling layers [S3].
- **Loss Adjustment**: The weight $\lambda$ for the L1 loss in Equation 9 is set to $0$ because the latent space primarily impacts shape, not color [S3].
- **Optimal Dimension**: Dimension $8$ performs best for color image differences on the Combustion dataset [S3].
- **Pitfall**: Overestimating dimensionality leads to poorer generalization and makes the TF latent space more difficult to sample [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Network Training Settings Configuration
# Based on [S1, S2, unofficial][S3]

class TrainingConfig:
    def __init__(self):
        # Optimization
        self.optimizer_name = "Adam"
        self.learning_rate = 0.0005
        self.total_steps = 60000
        
        # Stage Steps (Mirror-NeRF specific [S1, unofficial])
        self.mirror_plane_steps_synthetic = 1000
        self.mirror_plane_steps_real = 1500
        self.virtual_camera_steps = 10000
        
        # Regularization Weights [S1, unofficial]
        self.lambda_s = 0.01
        self.lambda_n = 0.005
        self.lambda_pc = 0.01
        self.gamma = 0.1
        
        # Architecture
        self.activation = "PReLU" # Except last layer
        self.last_layer_activation = "Sigmoid"
        self.dropout_prob = 0.5
        self.dropout_exclude_residual = True
        
        # Latent Space (Opacity TF) [S3]
        self.latent_dim = 8
        self.latent_dim_candidates = [4, 8, 16, 32, 64]
        self.l1_loss_weight_for_latent = 0.0 # Set to 0 for latent validation
        
    def get_activation(self, layer_index, total_layers, is_residual):
        """
        Returns the activation function for a given layer.
        """
        if is_residual and self.dropout_exclude_residual:
            # Dropout is skipped in residual blocks
            pass
        
        if layer_index == total_layers - 1:
            return "Sigmoid"
        else:
            return "PReLU"

    def apply_dropout(self, is_training, is_residual):
        """
        Returns dropout probability.
        """
        if not is_training:
            return 0.0
        if is_residual and self.dropout_exclude_residual:
            return 0.0
        return self.dropout_prob
```

## Subtopics

### Latent Space Dimensionality Validation
A validation process comparing networks with different latent space dimensionalities ($4, 8, 16, 32, 64$) to determine the optimal dimension for capturing shape variations [S3]. It involves modifying the architecture to produce $64\times64$ images to reduce computational burden and setting the L1 loss weight $\lambda=0$ to isolate shape impact [S3]. Dimension $8$ is found to be optimal for the Combustion dataset, balancing image quality and sampling difficulty [S3]. Overestimating dimensionality harms generalization and sampling [S3].

## Operating characteristics
- **Hardware**: Training is typically conducted on a single NVIDIA V100 GPU [S1, unofficial]. Rendering speed tests may use an RTX 4090 [S1, unofficial].
- **Complexity**: The use of 3D convolutions and residual blocks increases computational cost, necessitating reduced resolution ($64\times64$) for latent space validation experiments [S3].
- **Strengths**: PReLU and Dropout provide robust training dynamics for deep networks [S2, unofficial]. The specific regularization weights help stabilize mirror reflection and camera optimization [S1, unofficial].
- **Limitations**: High-dimensional latent spaces ($>8$) are difficult to sample and may generalize poorly [S3]. The configuration is specific to certain architectures (e.g., RenderNet, Mirror-NeRF) and may require adjustment for other datasets [S3].

## Background
The settings originate from foundational works in differentiable rendering and neural volume representation. The activation and dropout scheme is detailed in RenderNet [S2, unofficial]. The optimization steps and regularization weights are derived from Mirror-NeRF [S1, unofficial]. The latent space dimensionality analysis comes from a generative model for volume rendering [S3]. These settings collectively form the standard configuration for training neural fields in these contexts.

## Sources
[S1] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S2] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S3] A Generative Model for Volume Rendering, https://doi.org/10.1109/tvcg.2018.2816059, fetched 2026-10-26
