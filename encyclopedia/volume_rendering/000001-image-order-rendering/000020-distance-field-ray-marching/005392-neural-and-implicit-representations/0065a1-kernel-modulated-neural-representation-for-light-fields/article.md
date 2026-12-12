# Kernel-Modulated Neural Representation for Light Fields

Also called: Descriptor and Modulator Network, Implicit Convolutional Network for Light Fields

## Overview
Kernel-Modulated Neural Representation (KMNR) is a compact implicit neural representation for light fields that avoids parameter explosion at high angular resolutions by decomposing network kernels into shared descriptors and view-specific modulators [S1]. Unlike standard Implicit Neural Representations (INRs) that map spatial coordinates to color, KMNR maps uniform noise to Single Aperture Images (SAIs) conditioned on angular coordinates, enabling efficient compression and view synthesis [S1]. It distinguishes itself from sibling methods like [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md) by explicitly modeling angular dependencies through switchable convolutional kernels rather than geometric primitives or explicit coordinate encoding [S1].

## How it works

### Inputs and Outputs
*   **Input:** A uniform noise tensor $\epsilon$ (typically matching the spatial dimensions of the target SAI) and angular coordinates $(u, v)$ indexing the desired view in the light field [S1].
*   **Output:** A predicted SAI $\hat{I}_{u,v}$ with 3 channels (RGB) [S1].
*   **Training Target:** A ground truth SAI $I_{u,v}$ corresponding to angular position $(u, v)$ from the light field $L$ [S1].

### Data Structures and Layout

**Network Architecture:**
The network consists of 6 layers (L1–L5 plus a Decoder) [S1].
*   **Layers L1–L4:** Convolutional layers followed by Bicubic Upsampling (up2, scale 2), Batch Normalization (BN), and GELU activation [S1].
    *   Kernel size: $3 \times 3$.
    *   Stride: 1.
    *   Dilation: 2 (to expand the receptive field without increasing parameters) [S1].
*   **Layer L5:** Convolutional layer followed by BN and GELU activation [S1].
    *   Kernel size: $3 \times 3$.
    *   Stride: 1.
    *   Dilation: 1.
*   **Decoder:** Convolutional layer followed by Sigmoid activation [S1].
    *   Kernel size: $1 \times 1$.
    *   Stride: 1.
    *   Output channels: 3 (RGB) [S1].

**Kernel Decomposition:**
Each layer $i$ (for $i=1 \dots 5$) has weights $K_i$ and bias $b_i$ [S1]. These are composed of a Descriptor and Modulators [S1]:
*   **Descriptor ($K^d_i, b^d_i$):** Shared across all views to store common scene information [S1].
*   **Modulator ($K^{m}_{u,v}, b^{m}_{u,v}$):** Switched per view to store view-specific information [S1].

**Directional Allocation:**
To reduce parameters, modulators are not allocated per $(u,v)$ pair but split along orthogonal angular directions $u$ (horizontal) and $v$ (vertical) [S1]:
*   $K^{m}_{u,v} = K^{m}_{u} \oplus K^{m}_{v}$ (Concatenation in the last dimension) [S1].
*   $b^{m}_{u,v} = b^{m}_{u} + b^{m}_{v}$ (Element-wise addition) [S1].
*   The channel count for $K^{m}_{u}$ and $K^{m}_{v}$ is half that of a full modulator $K^{m}_{u,v}$ [S1].

**Tensor Sizes:**
*   $K^d_i, K^{m}_{u}, K^{m}_{v}$: Size $k \times k \times C_{in} \times C_{out}$ (where $k=3$ for L1-L5) [S1].
*   $K_i$: Size $k \times k \times C_{in} \times (C_{out}^{d} + C_{out}^{m})$ [S1].
*   $b_i$: Size $C_{out}^{d} + C_{out}^{m}$ [S1].
*   $C_{in}, C_{out}$: Input and output channels for the layer [S1].

### Parameters
*   **Total Parameter Count ($N$):**
    $$ N \approx l k^2 C_{in} \left[ \frac{1}{2} (U + V) C_{out} + C_{out} \right] $$
    Where:
    *   $l$: Number of layers (5 for the modulated layers) [S1].
    *   $k$: Kernel size (3) [S1].
    *   $C_{in}$: Input channels [S1].
    *   $C_{out}$: Output channels [S1].
    *   $U, V$: Angular resolutions (number of views in horizontal and vertical directions) [S1].
    *   Note: The modulator parameters scale with $\frac{1}{2}(U+V)$ instead of $UV$ [S1].

### Numbered Steps

1.  **Initialization:** Initialize descriptor weights $K^d_i, b^d_i$ and modulator weights $K^{m}_{u}, b^{m}_{u}, K^{m}_{v}, b^{m}_{v}$ for all layers $i=1 \dots 5$ and angular indices $u \in [0, U-1], v \in [0, V-1]$ [S1].
2.  **Sampling:** Randomly select an angular position $(u, v)$ and retrieve the corresponding ground truth SAI $I_{u,v}$ from the light field $L$ [S1].
3.  **Noise Generation:** Generate a uniform noise tensor $\epsilon$ with the same spatial dimensions as $I_{u,v}$ [S1].
4.  **Modulator Selection:** Retrieve the modulator weights $K^{m}_{u}, K^{m}_{v}$ and biases $b^{m}_{u}, b^{m}_{v}$ corresponding to the selected $(u, v)$ [S1].
5.  **Kernel Assembly:** For each layer $i=1 \dots 5$, assemble the effective kernel $K_i$ and bias $b_i$:
    *   $K_i = K^d_i \oplus (K^{m}_{u} \oplus K^{m}_{v})$ [S1].
    *   $b_i = b^{m}_{u} + b^{m}_{v}$ [S1].
    *   (Note: Concatenation $\oplus$ occurs in the last dimension for kernels; addition for biases) [S1].
6.  **Forward Pass:** Feed $\epsilon$ through the network using the assembled kernels and biases:
    *   Pass through L1–L4: Conv3x3 (dilation 2) $\rightarrow$ Bicubic Upsample (scale 2) $\rightarrow$ BN $\rightarrow$ GELU [S1].
    *   Pass through L5: Conv3x3 (dilation 1) $\rightarrow$ BN $\rightarrow$ GELU [S1].
    *   Pass through Decoder: Conv1x1 $\rightarrow$ Sigmoid [S1].
    *   Output is $\hat{I}_{u,v}$ [S1].
7.  **Loss Computation:** Compute the Mean Square Error (MSE) between $\hat{I}_{u,v}$ and $I_{u,v}$:
    $$ E = \frac{1}{N_p} \sum (\hat{I}_{u,v} - I_{u,v})^2 $$
    Where $N_p$ is the number of pixels [S1].
8.  **Optimization:** Update all weights (descriptors and modulators) via backpropagation to minimize $E$ [S1].
9.  **Iteration:** Repeat steps 2–8 for a new random SAI [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class KernelModulatedLightField(nn.Module):
    def __init__(self, U, V, C_in, C_out, l=5, k=3):
        super().__init__()
        self.U = U
        self.V = V
        self.l = l
        self.k = k
        self.half_c_out = C_out // 2
        
        # Descriptor parameters (shared across all views)
        self.desc_kernels = nn.ParameterList([
            nn.Parameter(torch.randn(C_in, C_out, k, k)) for _ in range(l)
        ])
        self.desc_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(C_out)) for _ in range(l)
        ])
        
        # Horizontal modulators: U instances, half output channels each
        self.mod_kernels_u = nn.ParameterList([
            nn.Parameter(torch.randn(C_in, self.half_c_out, k, k)) for _ in range(U)
        ])
        self.mod_biases_u = nn.ParameterList([
            nn.Parameter(torch.zeros(self.half_c_out)) for _ in range(U)
        ])
        
        # Vertical modulators: V instances, half output channels each
        self.mod_kernels_v = nn.ParameterList([
            nn.Parameter(torch.randn(C_in, self.half_c_out, k, k)) for _ in range(V)
        ])
        self.mod_biases_v = nn.ParameterList([
            nn.Parameter(torch.zeros(self.half_c_out)) for _ in range(V)
        ])
        
        # Decoder layers (no modulation)
        self.decoder_conv = nn.Conv2d(C_out, 3, kernel_size=1, stride=1)
        self.sigmoid = nn.Sigmoid()
        
        # Batch Normalization for L1-L5
        self.bn_list = nn.ModuleList([
            nn.BatchNorm2d(C_out) for _ in range(l)
        ])
        
        # Bicubic upsampling (scale 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, epsilon, u_idx, v_idx):
        x = epsilon
        for i in range(self.l):
            # 1. Retrieve descriptors
            k_d = self.desc_kernels[i]
            b_d = self.desc_biases[i]
            
            # 2. Retrieve modulators for current view
            k_m_u = self.mod_kernels_u[u_idx]
            b_m_u = self.mod_biases_u[u_idx]
            k_m_v = self.mod_kernels_v[v_idx]
            b_m_v = self.mod_biases_v[v_idx]
            
            # 3. Assemble modulator: K^m_u || K^m_v, b^m_u + b^m_v
            k_m = torch.cat([k_m_u, k_m_v], dim=1)
            b_m = b_m_u + b_m_v
            
            # 4. Assemble full kernel: K^d || K^m, b^d + b^m
            k_i = torch.cat([k_d, k_m], dim=1)
            b_i = b_d + b_m
            
            # 5. Convolution (dilation 2 for L1-L4, 1 for L5)
            dilation = 2 if i < self.l - 1 else 1
            x = F.conv2d(x, k_i, bias=b_i, stride=1, padding=self.k // 2, dilation=dilation)
            
            # 6. BN, GELU, and Upsample (except after L5)
            x = self.bn_list[i](x)
            x = F.gelu(x)
            if i < self.l - 1:
                x = self.upsample(x)
                
        # 7. Decoder
        x = self.decoder_conv(x)
        x = self.sigmoid(x)
        return x

def train_step(model, light_field, u, v, optimizer):
    I_gt = light_field[u, v]
    epsilon = torch.rand_like(I_gt).permute(2, 0, 1).unsqueeze(0)
    I_pred = model(epsilon, u, v)
    loss = F.mse_loss(I_pred, I_gt.permute(0, 2, 3, 1).unsqueeze(0))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

### Edge Cases and Pitfalls
*   **Parameter Explosion:** Allocating modulators to each $(u,v)$ pair results in parameters proportional to $UV$, causing failure in compression for high angular resolution light fields [S1]. Directional allocation is mandatory [S1].
*   **Training Instability:** Previous GRU-based methods suffered from unstable training, memory overflow, and degraded performance with increased baseline [S1]. KMNR avoids this by using static modulators rather than recurrent state [S1].
*   **Input Size Flexibility:** Convolutional layers are used instead of fully connected layers to allow flexibility for different input sizes [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Memory:** Memory consumption remains low because the network generates one SAI in each forward pass, switching modulators rather than storing all views explicitly [S1].
*   **Parameters:** The total number of parameters $N$ scales with $\frac{1}{2}(U+V)$ for modulators, significantly reducing storage compared to $UV$ [S1].

### Measured Performance
*   Outperforms state-of-the-art (SOTA) methods quantitatively and qualitatively for light field compression [S1].
*   Shows better generalization on different types of data and superior complexity/resource consumption compared to other INR-based methods [S1].

### Strengths and Limitations
*   **Strengths:** Compact representation, avoids parameter explosion, flexible input sizes, enables view synthesis via modulator transfer [S1].
*   **Limitations:** Requires training on the light field; performance depends on the quality of the descriptor/modulator split [S1].

### When to Use
*   Use for light field compression and view synthesis where high angular resolution is present [S1].

## Background

### Origin
The method was proposed in "Learning Kernel-Modulated Neural Representation for Efficient Light Field Compression" [S1]. It addresses limitations of previous INR-based methods like [59] and GRU-based methods [46] which suffered from instability and memory issues [S1].

### History and Development
The approach builds on the idea of implicit neural representations using uniform noise [S1]. It improves upon fully connected INRs by using convolutional layers for spatial flexibility [S1]. The key innovation is the complementary kernel design with directional modulator allocation to handle high-dimensional angular data efficiently [S1].

### Usage
Used for light field compression and view synthesis (generating dense views of new light fields via transferred modulators) [S1].

## Sources

[S1] Learning Kernel-Modulated Neural Representation for Efficient Light Field Compression, https://hal.science/hal-04627349v1, fetched 2026-10-26
