# Spatially Collaged Coordinate Networks

Also called: SCONE, Spatially Collaged Fourier Bases

## Overview
Spatially Collaged Coordinate Networks (SCONE) is an Implicit Neural Representation (INR) architecture that overcomes the limitation of global Fourier basis functions by using learnable spatial masks to dispatch distinct Fourier bases into respective regions [S1]. Unlike parent methods like Fourier Feature Networks which apply global bases universally, SCONE iteratively generates spatial masks from previous-stage latent features to collaging Fourier features with different frequencies, resulting in a linear combination of collaged Random Fourier Features (RFFs) [S1]. This approach decouples geometry-dependent masks from Fourier features, allowing one RFF to be used at multiple regions with irregular shapes, thereby avoiding the artifacts (e.g., ringing, noise, poor saturation) common in SIREN, MFN, and WIRE [S1].

## How it works
**Inputs and Outputs:**
- Input: A set of data points $D = \{(x_i, y_i)\}_{i=1}^n$, where $x_i \in \mathbb{R}^d$ are coordinates (normalized to $[-1, 1]^d$) and $y_i \in \mathbb{R}^c$ are target features (e.g., RGB values, signed distance functions) [S1].
- Output: A continuous function $f_\theta: \mathbb{R}^d \to \mathbb{R}^c$ parameterized by $\theta$, representing the signal [S1].

**Data Structures:**
- Latent features: $z_l \in \mathbb{R}^{D_l}$, the output of layer $l$ [S1].
- Weights: $W_l \in \mathbb{R}^{D_l \times D_{l-1}}$ for linear transformations [S1].
- Biases: $b_l \in \mathbb{R}^{D_l}$ [S1].
- Spatial Masks: $M_l \in \mathbb{R}^{D_l}$ per coordinate, computed dynamically from $z_{l-1}$ to act as a soft mask over the feature channels [S1].
- Fourier Bases: Independent random matrices $B_l$ for each layer [S1].

**Parameters:**
- $L$: Number of hidden layers. Typical value: 5 for SCONE/SIREN [S1].
- $D_l$: Hidden units. Typical value: 250 for SCONE (to align parameter count with 256-unit baselines) [S1].
- $\omega_l$: Frequency scaling parameter for the $l$-th layer's Fourier basis [S1].
- $\omega_0$: Global hyperparameter controlling the frequency of the mask-generating process in the first layer [S1].
- Activation function $\sigma$: Used for mask generation. Default is $\sin^2$ due to output range $[0, 1]$ and periodicity [S1]. Robust to sigmoid, $\exp(-x^2)$, $\sin$, $\cos$, $\tanh$ (normalized to $[0,1]$ via min-max) [S1].
- Trainable scaler: Optional postfix '-L' indicating input multiplication by a trainable scalar before activation [S1].

**Algorithm:**
The network consists of $L$ hidden layers [S1]. The process iteratively generates masks from latent features to collaging RFFs [S1].

1. **Initialization and Input Mapping:**
   Normalize input coordinates $x$ to $[-1, 1]^d$ [S1].
   Compute the initial latent feature $z_0$ using a global frequency parameter $\omega_0$:
   $$ z_0 = \omega_0 (W_0 x) $$
   where $W_0$ is the weight matrix for the first layer [S1].

2. **Iterative Mask Generation and Collaging (for $l = 1$ to $L-1$):**
   a. **Generate Spatial Mask:**
      Compute the spatial mask $M_l$ for layer $l$ using the previous layer's latent feature $z_{l-1}$:
      $$ M_l = \sigma(W_{l-1} z_{l-1} + b_{l-1}) $$
      Here, $\sigma$ is the activation function (e.g., $\sin^2$) [S1]. The weight matrix $W_{l-1}$ is initialized using SIREN's scheme [S1].
      
   b. **Generate Fourier Features:**
      Compute the Random Fourier Features $g_l(x; \omega_l)$ for layer $l$:
      $$ g_l(x; \omega_l) = \frac{\sin(\omega_l (B_l x))}{\sqrt{2}} $$
      where $B_l \sim U(-1/2, 1/2)$ is a random matrix sampled uniformly, resulting in $L$ independent Fourier bases [S1].

   c. **Spatial Collaging:**
      Apply the spatial mask $M_l$ to the Fourier features $g_l$ via element-wise multiplication [S1]. This creates "Fourier patches" where specific frequencies are active only in specific spatial regions:
      $$ z_l = M_l \odot g_l(x; \omega_l) $$
      where $\odot$ denotes element-wise multiplication [S1]. The mask $M_l$ effectively dispatches the global basis $g_l$ to its proper spatial positions [S1].

3. **Final Output:**
   The final output $y$ is a linear combination of the last collaged layer's features:
   $$ y = W_L z_{L-1} + b_L $$
   The text states "The final SCONE output is derived as a linear combination of the collaged RFFs" and gives $z_L = W_L z_{L-1} + b_L$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SCONE(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=250, num_layers=5, 
                 omega_0=1.0, activation='sin2'):
        super(SCONE, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.omega_0 = omega_0
        self.activation = activation
        
        # Layer 0: z0 = omega_0 * (W0 * x)
        self.W0 = nn.Linear(input_dim, hidden_dim)
        
        # Layers 1 to L-1: Mask generation and collaging
        # M_l = sigma(W_{l-1} * z_{l-1} + b_{l-1})
        self.W_mask = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)
        ])
        self.b_mask = nn.ParameterList([
            nn.Parameter(torch.zeros(hidden_dim)) for _ in range(num_layers - 1)
        ])
        
        # Frequency scalers omega_l for each hidden layer
        self.omega_l = nn.ParameterList([
            nn.Parameter(torch.tensor(1.0)) for _ in range(num_layers - 1)
        ])
        
        # Random Fourier bases B_l ~ U(-1/2, 1/2)
        self.B = nn.ParameterList([
            nn.Parameter(torch.rand(input_dim, hidden_dim) * 1.0 - 0.5) 
            for _ in range(num_layers - 1)
        ])
        
        # Final linear readout
        self.W_out = nn.Linear(hidden_dim, output_dim)
        
        # Initialize mask weights using SIREN's scheme
        self._init_weights()

    def _init_weights(self):
        # SIREN initialization: W ~ U(-1/d, 1/d)
        for W in self.W_mask:
            bound = 1.0 / W.in_features
            nn.init.uniform_(W.weight, -bound, bound)
        nn.init.uniform_(self.W0.weight, -1.0/self.input_dim, 1.0/self.input_dim)
        nn.init.uniform_(self.W_out.weight, -1.0/self.hidden_dim, 1.0/self.hidden_dim)

    def _apply_activation(self, x):
        if self.activation == 'sin2':
            return torch.sin(x) ** 2
        elif self.activation == 'sigmoid':
            return torch.sigmoid(x)
        elif self.activation == 'exp':
            return torch.exp(-x ** 2)
        elif self.activation == 'tanh':
            return 0.5 * torch.tanh(x) + 0.5
        elif self.activation == 'sin':
            return 0.5 * torch.sin(x) + 0.5
        elif self.activation == 'cos':
            return 0.5 * torch.cos(x) + 0.5
        else:
            return torch.sin(x) ** 2

    def forward(self, x):
        # Normalize input to [-1, 1]
        x = x * 2.0 - 1.0
        
        # Layer 0: Initial feature mapping
        z_prev = self.omega_0 * self.W0(x)
        
        for l in range(self.num_layers - 1):
            # Generate spatial mask M_l
            mask_input = self.W_mask[l](z_prev) + self.b_mask[l]
            M_l = self._apply_activation(mask_input)
            
            # Generate Fourier Features g_l(x)
            # g_l(x) = sin(omega_l * (B_l * x)) / sqrt(2)
            z_fourier = torch.matmul(x, self.B[l])
            g_l = torch.sin(self.omega_l[l] * z_fourier) / torch.sqrt(torch.tensor(2.0))
            
            # Spatial Collaging: z_l = M_l * g_l
            z_l = M_l * g_l
            z_prev = z_l
            
        # Final output
        y = self.W_out(z_prev)
        return y
```

**Edge Cases and Pitfalls:**
- **Artifact Types:** Gaussian RFF exhibits high-frequency noise on flat surfaces; MFN displays severe ringing artifacts around edges; WIRE struggles with color saturation [S1].
- **Activation Normalization:** For activations with infinite range (sin, cos, tanh), output must be normalized to $[0, 1]$ (e.g., $0.5 \tanh(\cdot) + 0.5$) to act as a valid soft mask [S1].

## Subtopics

### Random Binary Mask (RBM) Baseline
A baseline method that uses randomly generated binary masks $M_l \in \{0, 1\}^{D_l \times H \times W}$ instead of learnable soft masks to collage Fourier bases [S1]. The mask is randomly initialized for each layer and fixed during training [S1]. The formula is $z_l = M_l \odot g_l(x; \omega_l)$ [S1]. RBM has much lower PSNR scores compared to SCONE and SIREN, justifying that SCONE's performance gain comes from the learnable nature of the spatial masks [S1].

## Operating characteristics
**Time and Memory Complexity:**
- Not explicitly given in the sources. However, SCONE uses standard MLP operations with element-wise masking, suggesting complexity similar to standard MLPs but with additional mask generation steps [S1].
- Memory usage is comparable to SIREN and other baselines when aligned for parameter count (~200k params) [S1].

**Measured Performance:**
- **Image Fitting:** SCONE improves image fitting PSNR by over 3dB compared to existing baselines on standard benchmarks [S1]. On the Siemens star test image, SCONE achieves 38.47dB PSNR, compared to 34.10dB for WIRE and 28.26dB for MFN [S1].
- **3D Shape Representation:** SCONE achieves a state-of-the-art performance of 98.81% Intersection over Union (IoU) and 0.0011 Chamfer Distance on the Stanford 3D scan dataset, surpassing the second-best method by a large margin [S1].
- **Video Representation:** On 512x512 video with 300 frames, SCONE achieves the best PSNR and ties SIREN in SSIM with smaller variance [S1].

**Strengths and Limitations:**
- **Strengths:** Superior reconstruction quality, ability to represent complex local structures without artifacts, robustness to different activation functions, faster convergence compared to MFN [S1].
- **Limitations:** Requires learnable masks, which adds a small computational overhead for mask generation [S1].

**When to Use:**
- Use SCONE for image fitting, video representation, and 3D shape representation tasks where high-frequency details and local structures are important [S1].
- Avoid if computational resources are extremely limited and the signal is smooth and low-frequency, as the overhead of learnable masks may not be justified [G].

## Background
SCONE was introduced in the paper "Learning Spatially Collaged Fourier Bases for Implicit Neural Representation" published at the Thirty-Eighth AAAI Conference on Artificial Intelligence (AAAI-24) [S1]. It addresses the limitations of existing Implicit Neural Representations (INRs) like SIREN and Fourier Feature Networks, which use universal global basis functions that can lead to subpar performance and artifacts in local regions [S1]. The method builds on the concept of Fourier Feature Networks but introduces spatially aware combination of Fourier bases [S1].

## Sources
[S1] Learning Spatially Collaged Fourier Bases for Implicit Neural Representation, https://doi.org/10.1609/aaai.v38i12.29252, fetched 2026-10-26
