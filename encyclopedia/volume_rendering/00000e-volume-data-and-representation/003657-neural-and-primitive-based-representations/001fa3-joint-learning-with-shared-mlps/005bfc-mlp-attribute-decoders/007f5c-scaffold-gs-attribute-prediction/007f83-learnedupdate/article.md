# LearnedUpdate


## Overview
LearnedUpdate is a neural module that predicts attribute offsets ($\delta r_k$) for 3D Gaussians by processing normalized gradients, previous updates, and fused features through a convolutional encoder and a Convolutional Gated Recurrent Unit (ConvGRU) [S1, unofficial]. It distinguishes itself from standard gradient descent by maintaining a learned hidden state that captures temporal dynamics of the optimization process, allowing for adaptive step sizes and momentum-like behavior specific to the geometry of the Gaussian attributes [S1, unofficial].

## How it works
**Inputs:**
- `theta_lo`: Low-frequency feature tensor [S1, unofficial].
- `grad_lo`: Raw gradient tensor [S1, unofficial].
- `prev_delta`: Previous update tensor $\delta r_{k-1}$, or `None` [S1, unofficial].
- `v_k`: Velocity or auxiliary feature tensor [S1, unofficial].
- `fused`: Fused feature tensor [S1, unofficial].
- `grad_sq`: Squared gradient tensor, or `None` [S1, unofficial].
- `state`: Hidden state tensor, or `None` [S1, unofficial].

**Outputs:**
- `delta_r_k`: Predicted update tensor [S1, unofficial].
- `new_state`: Updated hidden state tensor [S1, unofficial].

**Parameters:**
- `feats`: Input feature dimension, default 256 [S1, unofficial].
- `gauss_ch`: Gaussian channel dimension, default 23 [S1, unofficial].
- `mixer_depth`: Token mixer depth, default 4 [S1, unofficial].
- `mixer_dim`: Token mixer dimension, default 768 [S1, unofficial].
- `mixer_heads`: Token mixer heads, default 12 [S1, unofficial].
- `mixer_mid`: Token mixer intermediate dimension, default 64 [S1, unofficial].
- `mixer_patch`: Token mixer patch size, default 8 [S1, unofficial].
- `mixer_grid`: Token mixer grid size, default 14 [S1, unofficial].

**Data Structures:**
- The module uses `Conv2d` layers for spatial encoding and gating [S1, unofficial].
- A `TokenMixer` (if present) processes spatial tokens [S1, unofficial].
- The hidden state is a tensor maintained across iterations [S1, unofficial].

**Steps:**
1. **Normalize Gradient:** Compute the normalized gradient $g$ to stabilize training:
   $$ g = \frac{\text{grad\_lo}}{\max(\sqrt{\text{mean}(\text{grad\_lo}^2)}, 10^{-8})} $$
   The denominator is clamped to a minimum of $10^{-8}$ to prevent division by zero [S1, unofficial].
2. **Initialize Previous Delta:** If `prev_delta` is `None`, set $pd = \mathbf{0}$; otherwise, $pd = \text{prev\_delta}$ [S1, unofficial].
3. **Compute Squared Gradient:** If `grad_sq` is `None`, compute $gs = g^2$ (element-wise square); otherwise, $gs = \text{grad\_sq}$ [S1, unofficial].
4. **Encode Inputs:** Concatenate the inputs along the channel dimension:
   $$ \text{input\_concat} = [\theta_{lo}, g, pd, gs, \text{fused}] $$
   Pass this concatenation through two `Conv2d` layers with GELU activations to produce the encoded feature map $m$:
   $$ m = \text{GELU}(\text{Conv2d}_2(\text{GELU}(\text{Conv2d}_1(\text{input\_concat})))) $$ [S1, unofficial].
5. **Token Mixing (Optional):** If a `mixer` is provided, apply it to $m$:
   $$ m = m + \text{TokenMixer}(m) $$ [S1, unofficial].
6. **Initialize Hidden State:** If `state` is `None`, initialize $\text{state} = \mathbf{0}$ with shape $(b, \text{hidden}, h, w)$; otherwise, use the provided `state` [S1, unofficial].
7. **Context Computation:** Compute a context representation from `fused` using a function $\text{ctx}(\cdot)$ [S1, unofficial].
8. **Compute Gating Signals:**
   - **Update Gate ($z$):**
     $$ z = \sigma(\text{Conv2d}([m, \text{state}, \text{ctx}(\text{fused})])) $$
   - **Reset Gate ($r$):**
     $$ r = \sigma(\text{Conv2d}([m, \text{state}, \text{ctx}(\text{fused})])) $$
   - **Candidate State ($q$):**
     $$ q = \tanh(\text{Conv2d}([m, r \odot \text{state}, \text{ctx}(\text{fused})])) $$
   Here, $\sigma$ is the sigmoid function, $\odot$ denotes element-wise multiplication, and $[\cdot, \cdot, \cdot]$ denotes concatenation along the channel dimension [S1, unofficial].
9. **Update Hidden State:**
   $$ \text{new\_state} = (1 - z) \odot \text{state} + z \odot q $$
   This is the standard ConvGRU update rule [S1, unofficial].
10. **Compute Output:**
    $$ \delta r_k = \text{Conv2d}_{\text{out}}(\text{new\_state}) $$
    The output layer is zero-initialized to ensure that at the start of training, the update is zero, preserving the initial parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class LearnedUpdate(nn.Module):
    def __init__(self, feats=256, gauss_ch=23, mixer_depth=4, mixer_dim=768, 
                 mixer_heads=12, mixer_mid=64, mixer_patch=8, mixer_grid=14):
        super().__init__()
        self.feats = feats
        self.gauss_ch = gauss_ch
        # Encoder: 2 Conv2d layers with GELU
        # Input channels: theta_lo(feats) + g(feats) + pd(gauss_ch) + gs(feats) + fused(C_fused)
        # fused channel dimension is not specified in the source parameters [G].
        self.encoder = nn.Sequential(
            nn.Conv2d(feats * 3 + gauss_ch + 1, feats, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feats, feats, kernel_size=3, padding=1),
            nn.GELU()
        )
        # Token Mixer: standard spatial mixing block [G]. Not implemented per source constraints.
        self.mixer = None
        # Context projection: standard 1x1 convolution [G].
        self.ctx = nn.Conv2d(1, feats, kernel_size=1)
        # GRU Gates
        self.z_conv = nn.Conv2d(feats * 3, feats, kernel_size=3, padding=1)
        self.r_conv = nn.Conv2d(feats * 3, feats, kernel_size=3, padding=1)
        self.q_conv = nn.Conv2d(feats * 3, feats, kernel_size=3, padding=1)
        # Output layer: zero-initialized [S1, unofficial]
        self.out_conv = nn.Conv2d(feats, gauss_ch, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, theta_lo, grad_lo, prev_delta, v_k, fused, grad_sq=None, state=None):
        # 1. Normalize gradient
        grad_sq_computed = torch.mean(grad_lo ** 2, dim=(1, 2, 3), keepdim=True)
        rms = torch.sqrt(torch.clamp(grad_sq_computed, min=1e-8))
        g = grad_lo / rms

        # 2. Initialize previous delta
        pd = torch.zeros_like(theta_lo) if prev_delta is None else prev_delta

        # 3. Compute squared gradient
        gs = g ** 2 if grad_sq is None else grad_sq

        # 4. Encode inputs
        input_concat = torch.cat([theta_lo, g, pd, gs, fused], dim=1)
        m = self.encoder(input_concat)

        # 5. Token Mixing (Optional)
        if self.mixer is not None:
            m = m + self.mixer(m)

        # 6. Initialize hidden state
        if state is None:
            b, _, h, w = m.shape
            state = torch.zeros((b, m.shape[1], h, w), device=m.device)

        # 7. Context computation
        c = self.ctx(fused)

        # 8. Compute gating signals
        z = torch.sigmoid(self.z_conv(torch.cat([m, state, c], dim=1)))
        r = torch.sigmoid(self.r_conv(torch.cat([m, state, c], dim=1)))
        q = torch.tanh(self.q_conv(torch.cat([m, r * state, c], dim=1)))

        # 9. Update hidden state
        new_state = (1 - z) * state + z * q

        # 10. Compute output
        delta_r_k = self.out_conv(new_state)

        return delta_r_k, new_state
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** The gradient normalization clamps the denominator to $10^{-8}$ to handle zero gradients [S1, unofficial].
- **Initialization:** The output layer is zero-initialized to prevent large initial updates [S1, unofficial].
- **Shape Mismatch:** Inputs `theta_lo`, `g`, `pd`, `gs`, and `fused` must have compatible spatial dimensions $(H, W)$ and batch size $B$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the convolutional operations and the token mixer (if used) [S1, unofficial].
- **Memory Complexity:** Requires storing the hidden state tensor of size $(B, H_{hidden}, H, W)$ in addition to the input features [S1, unofficial].
- **Strengths:** Adaptive learning rates per spatial location and attribute; captures temporal dependencies in optimization [S1, unofficial].
- **Limitations:** Increased memory usage due to state storage; potential instability if not properly initialized [S1, unofficial].
- **When to Use:** When optimizing Gaussian attributes with complex, non-stationary gradients [S1, unofficial].
- **When Not to Use:** When memory is constrained or simple SGD/Adam suffices [S1, unofficial].

## Background
LearnedUpdate is part of the GradSplat framework, which integrates learned update rules into 3D Gaussian Splatting for improved optimization [S1, unofficial]. It builds upon the Scaffold-GS architecture, which uses anchor features to predict Gaussian attributes [S1, unofficial]. The method was introduced to address the limitations of fixed learning rates in standard optimizers for 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] Jingong-Chen/GradSplat, https://github.com/Jingong-Chen/GradSplat, fetched 2026-11-06 (unofficial)
