# SPW (Semantic Priors in Weights)


## Overview
SPW is a reparameterization method that encodes semantic priors into the weights of an Implicit Neural Representation (INR) model to enhance its representational capacity without increasing inference cost [S1]. It differs from standard INR training by decoupling semantic feature extraction from the implicit function learning, using a pre-trained Semantic Neural Network (SNN) to generate a semantic vector that conditions a Weight Generation Network (WGN) [S1]. Unlike [VC-INR Meta-Training](19798-vc-inr-meta-training.md) which learns task-specific meta-initializations, SPW injects specific semantic context into the weights for a given target signal [S1]. Unlike [WIRE (Wavelet Implicit Neural Representations)](20126-wire-wavelet-implicit-neural-representations.md) which modifies the activation function to improve high-frequency fitting, SPW modifies the weight initialization and structure based on semantic content [S1].

## How it works
**Inputs:**
- Target visual signal (e.g., image $I \in \mathbb{R}^{W \times H \times 3}$) [S1].
- INR architecture definition (number of layers, hidden dimensions $C_m$) [S1].
- Pre-trained SNN (e.g., EfficientNet-B7) [S1].

**Outputs:**
- Semantic weights $W^s$ for the INR layers [S1].
- The INR model parameterized by $W^s$ [S1].

**Data Structures:**
1.  **Semantic Vector ($v_s$):** A 1D vector of size $1 \times (C_1 + C_2 + \dots + C_7)$, where $C_n$ is the channel count of stage $n$ in the SNN [S1].
2.  **Weight Generation Network (WGN):** A multi-layer perceptron with an inverted residual bottleneck structure [S1]. For the $m$-th INR layer, the WGN takes $v_s$ as input and outputs a vector of size $1 \times (C_{m-1} \times C_m)$ [S1].
3.  **INR Weights ($W^s$):** A set of matrices $\{W^s_1, W^s_2, \dots, W^s_L\}$, where $W^s_m \in \mathbb{R}^{C_{m-1} \times C_m}$ [S1].

**Parameters:**
-   **Expansion factor ($E$):** Multiplier for hidden channels in the first two layers of the WGN. Default: 6 [S1].
-   **PE-MLP Fourier bases:** 10 [S1].
-   **SIREN frequency parameter ($\omega_0$):** 30 [S1].
-   **WIRE frequency parameter ($\omega$):** 20 [S1].
-   **WIRE spread parameter ($s$):** 10 [S1].
-   **Optimizer:** Adam [S1].
-   **Initial learning rate:** $2 \times 10^{-4}$ [S1].
-   **Training iterations:** 50,000 [S1].
-   **WGN Initialization:** LeCun random initialization [S1].

**Steps:**

1.  **Extract Semantic Features:**
    Pass the target visual signal through the fixed SNN (e.g., EfficientNet-B7) [S1].
    Extract feature maps from the final layer of each of the 7 stages of the SNN [S1].
    For stage $n$, let the feature maps be $F_n \in \mathbb{R}^{H_n \times W_n \times C_n}$ [S1].

2.  **Compute Semantic Vector:**
    Globally average-pool the feature maps along the channel dimension to obtain vectors of size $1 \times C_n$ [S1].
    Concatenate the pooled vectors from all 7 stages to form the Semantic Vector $v_s \in \mathbb{R}^{1 \times (C_1 + \dots + C_7)}$ [S1].
    Compute $v_s$ once at the beginning of training [S1].

3.  **Initialize WGNs:**
    For each layer $m$ of the INR (where $m=1 \dots L$), initialize a WGN $G_m$ [S1].
    The WGN $G_m$ consists of three fully connected layers [S1]:
    -   Layer 1 and Layer 2 have $E \times C_{m-1} \times C_m$ output channels.
    -   Layer 3 has $C_{m-1} \times C_m$ output channels.
    Initialize weights using LeCun random initialization [S1].

4.  **Train WGNs:**
    The SNN is frozen and $v_s$ is fixed [S1].
    The INR backbone weights are not directly optimized; only the WGN parameters are trainable and updated via back-propagation [S1].
    For each training iteration:
    a.  For each INR layer $m$, compute the generated weight vector $u_m = G_m(v_s)$ [S1].
    b.  Reshape $u_m$ into the weight matrix $W^s_m \in \mathbb{R}^{C_{m-1} \times C_m}$ [S1].
    c.  Construct the INR forward pass using $W^s_m$ for all layers [S1].
    d.  Compute the loss between the INR output and the target signal values at sampled coordinates [S1].
    e.  Back-propagate the gradient through the WGNs to update their parameters [S1].

5.  **Inference Preparation:**
    After training, the SNN and WGNs are fixed [S1].
    Compute the final semantic weights $W^s_m$ for all layers $m$ by passing $v_s$ through the trained WGNs $G_m$ [S1].
    Discard the SNN and WGNs [S1].
    Store only the matrices $W^s_m$ [S1].

6.  **Inference:**
    Use the INR model with weights $W^s$ to map coordinates to signal values [S1]. No additional computational or memory cost compared to a standard INR with the same architecture [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class WeightGenerationNetwork(nn.Module):
    """WGN with inverted residual bottleneck structure [S1]."""
    def __init__(self, semantic_dim, out_channels, expansion_factor=6):
        super().__init__()
        mid_channels = expansion_factor * out_channels
        self.fc1 = nn.Linear(semantic_dim, mid_channels)
        self.fc2 = nn.Linear(mid_channels, mid_channels)
        self.fc3 = nn.Linear(mid_channels, out_channels)
        # LeCun random initialization [S1]
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / (fan_in ** 0.5)
                    nn.init.uniform_(m.bias, -bound, bound)

    def forward(self, v_s):
        x = torch.relu(self.fc1(v_s))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class SPW_INR_Trainer:
    def __init__(self, inr_model_class, inr_config, stage_channels=None):
        self.inr_config = inr_config
        self.inr_model_class = inr_model_class
        # EfficientNet-B7 stage channels [S1]
        self.stage_channels = stage_channels or [32, 24, 64, 160, 448, 1536, 2560]
        self.semantic_dim = sum(self.stage_channels)
        
        self.wgns = nn.ModuleList([
            WeightGenerationNetwork(
                self.semantic_dim, 
                inr_config['hidden'] * (inr_config['hidden'] if m > 1 else 3), 
                expansion_factor=6
            )
            for m in range(1, inr_config['layers'] + 1)
        ])
        self.optimizer = optim.Adam(self.wgns.parameters(), lr=2e-4)

    def extract_semantic_vector(self, image):
        # Extract feature maps from 7 stages of EfficientNet-B7 [S1]
        feature_maps = self._get_efficientnet_b7_stages(image)
        # Globally average-pool along the channel dimension to obtain vectors of size 1 x Cn [S1]
        pooled = [torch.mean(fm, dim=2, keepdim=True) for fm in feature_maps]
        return torch.cat(pooled, dim=1)

    def _get_efficientnet_b7_stages(self, x):
        # Standard EfficientNet-B7 stage extraction [G]
        # Returns list of 7 tensors of shape [Hn, Wn, Cn]
        return [x] * 7 

    def train(self, target_image, num_iterations=50000):
        v_s = self.extract_semantic_vector(target_image)
        for _ in range(num_iterations):
            self.optimizer.zero_grad()
            generated_weights = []
            for m, wgn in enumerate(self.wgns):
                w_vec = wgn(v_s)
                prev_c = self.inr_config['hidden'] if m > 0 else 3
                curr_c = self.inr_config['hidden']
                generated_weights.append(w_vec.view(prev_c, curr_c))
            inr = self.inr_model_class(weights=generated_weights, config=self.inr_config)
            coords = torch.rand(1000, 2) * 2 - 1 # Standard INR coordinate sampling [G]
            target_values = torch.rand(1000, 3) # Standard INR value sampling [G]
            pred = inr(coords)
            loss = nn.MSELoss()(pred, target_values)
            loss.backward()
            self.optimizer.step()

    def get_inference_model(self):
        # Compute final weights numerically [S1]
        v_s = self.extract_semantic_vector(self.target_image)
        weights = [wgn(v_s).view(...) for wgn in self.wgns]
        return self.inr_model_class(weights=weights, config=self.inr_config)
```

**Edge Cases and Pitfalls:**
-   **SNN Compatibility:** The method relies on the SNN providing feature maps from multiple stages [S1].
-   **WGN Capacity:** The WGN must be sufficiently large to map the semantic vector to the INR weights [S1].
-   **Training Stability:** The WGNs are trained via back-propagation through the INR [S1].
-   **Inference Cost:** While SPW adds no cost at inference, the training cost is higher due to the WGNs and the need to compute $v_s$ [S1].

## Operating characteristics
-   **Time Complexity:** Training time is increased compared to standard INR due to the WGNs and the SNN feature extraction [S1]. Inference time is identical to standard INR [S1].
-   **Memory Complexity:** Training memory includes the SNN, WGNs, and INR weights [S1]. Inference memory is only the INR weights $W^s$, identical to standard INR [S1].
-   **Performance:** On the Kodak dataset (24 RGB images, 768x512 resolution), SPW improved PSNR by up to 1.4dB for image fitting tasks compared to original INR models [S1]. Specifically, for the [10x28] architecture, SPW SIREN achieved 26.61 PSNR vs 25.52 for standard SIREN [S1].
-   **Strengths:** Enhances representational capacity without inference overhead; generalizable to various INR models (SIREN, PE-MLP, MFN, WIRE) [S1].
-   **Limitations:** Requires a pre-trained SNN; training is more complex due to the two-stage process (SNN fixed, WGN trained) [S1].

## Background
SPW was proposed by Qiu Shen et al. in 2024 [S1]. It addresses the limitation that standard INR coordinates contain no semantic information, which can hinder performance in tasks where semantic context is beneficial [S1]. The method builds on the idea that semantic features extracted from pre-trained networks can guide the learning of implicit representations [S1]. It is applicable to 2D image fitting, compression, CT reconstruction, MRI reconstruction, and novel view synthesis [S1].

## Sources
[S1] Encoding Semantic Priors into the Weights of Implicit Neural Representation, https://doi.org/10.1109/icme57554.2024.10688197, fetched 2026-10-26
