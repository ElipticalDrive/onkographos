# Deformation Network for 4D Gaussian Splatting

Also called: Deformation Field Estimation Network (CDF), Dynamic Gaussian Prediction, Trunk-Branch Deformation Network

## Overview
A neural network module that predicts the time-dependent evolution of 3D Gaussian primitives (position, scale, rotation, opacity, and spherical harmonic coefficients) from static canonical parameters and time [S1][S2, unofficial]. It solves the problem of rendering dynamic scenes by mapping canonical Gaussians to observation space via learned deformation offsets [S1]. It is distinguished from sibling methods by its specific Trunk-Branch architecture driven by fused spatiotemporal features and explicit positional encoding buffers, contrasting with cage-based approaches [20315-cage-based-deformation-for-3dgs.md] [S1][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Canonical Gaussian attributes (position $\mu$, scale $s$, rotation $r$, opacity $o$, SH coefficients $c$), time $t$, and optionally fused spatiotemporal features $f_{ST}$ [S1][S2, unofficial].
*   **Outputs:** Deformation offsets $\Delta \theta$ for each attribute $\theta \in \{\mu, s, r, o, c\}$ [S1]. The final dynamic parameters are computed as $\theta' = \theta + \Delta \theta$ [S1].

**Data Structures**
The `Deformation` class (or `deform_network`) contains:
1.  `self.timenet`: A sequential module (Linear -> ReLU -> Linear) [S2, unofficial].
2.  `self.deformation_net`: The core deformation network object [S2, unofficial].
3.  **Positional Encoding Buffers** (FloatTensors):
    *   `time_poc`: Powers of 2 from $2^0$ to $2^{n-1}$ for time, where $n = \text{timebase\_pe}$ [S2, unofficial].
    *   `pos_poc`: Powers of 2 from $2^0$ to $2^{n-1}$ for position, where $n = \text{posbase\_pe}$ [S2, unofficial].
    *   `rotation_scaling_poc`: Powers of 2 from $2^0$ to $2^{n-1}$ for scale/rotation, where $n = \text{scale\_rotation\_pe}$ [S2, unofficial].
    *   `opacity_poc`: Powers of 2 from $2^0$ to $2^{n-1}$ for opacity, where $n = \text{opacity\_pe}$ [S2, unofficial].

**Parameters**
*   `net_width`: Width of the deformation network layers [S2, unofficial].
*   `timebase_pe`: Number of frequency bands for time positional encoding [S2, unofficial].
*   `defor_depth`: Depth of the deformation network [S2, unofficial].
*   `posbase_pe`: Number of frequency bands for position positional encoding [S2, unofficial].
*   `scale_rotation_pe`: Number of frequency bands for scale/rotation positional encoding [S2, unofficial].
*   `opacity_pe`: Number of frequency bands for opacity positional encoding [S2, unofficial].
*   `timenet_width`: Width of the time network [S2, unofficial].
*   `timenet_output`: Output dimension of the time network [S2, unofficial].
*   `grid_pe`: Parameter passed to the Deformation class for grid positional encoding [S2, unofficial].

**Algorithm Steps**
1.  **Initialize Positional Encoding Buffers:** Create `time_poc`, `pos_poc`, `rotation_scaling_poc`, and `opacity_poc` as FloatTensors containing powers of 2 from $2^0$ to $2^{n-1}$ where $n$ is the respective PE argument [S2, unofficial].
2.  **Positional Encoding:** For input data (point, scales, rotations), apply `poc_fre` [S2, unofficial]. This function multiplies the input by the corresponding `poc_buf` (powers of 2), flattens the result, takes the sine and cosine, and concatenates `[input, sin, cos]` along the last dimension [S2, unofficial].
3.  **Encode Inputs:** Encode `point` using `pos_poc` [S2, unofficial]. Encode `scales` and `rotations` using `rotation_scaling_poc` [S2, unofficial]. Optionally encode `opacity` using `opacity_poc` [S2, unofficial].
4.  **Time Network Processing:** Pass time $t$ through `self.timenet` to produce `timenet_output` [S2, unofficial].
5.  **Construct Deformation Network Input:** Assemble the input tensor for `self.deformation_net` [S2, unofficial]. The base input channels are: position (3 dims) + position PE ($3 \times \text{posbase\_pe} \times 2$ dims) + time output (`timenet_output` dims) [S2, unofficial].
6.  **Forward Dynamic Pass:** Pass the encoded embeddings, along with raw `opacity`, `shs`, and `times_sel` to `self.deformation_net` [S2, unofficial].
7.  **Trunk-Branch Prediction:** In the Trunk-Branch design, a shared trunk of four linear layers extracts global deformation context from the fused feature $f_{ST}$ [S1]. This context is distributed to task-specific branches (prediction heads), each consisting of two linear layers, to independently regress offsets for specific attributes ($\Delta \mu, \Delta s, \Delta r, \Delta o, \Delta c$) [S1]. All intermediate layers use ReLU [S1].
8.  **Apply Offsets:** Add the predicted offsets $\Delta \theta$ to the canonical attributes $\theta$ to obtain the dynamic parameters [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def poc_fre(x, poc_buf):
    """Positional encoding: multiply by powers of 2, flatten, sin/cos, concat."""
    # x: (..., D), poc_buf: (F,)
    x_mul = x.unsqueeze(-1) * poc_buf          # (..., D, F)
    x_flat = x_mul.flatten(-2)                 # (..., D*F)
    return torch.cat([x, torch.sin(x_flat), torch.cos(x_flat)], dim=-1)

class TimeNet(nn.Module):
    def __init__(self, width, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.ReLU(),
            nn.Linear(width, output_dim)
        )
    def forward(self, t):
        return self.net(t)

class DeformationNetwork(nn.Module):
    def __init__(self, posbase_pe, scale_rotation_pe, timenet_width, timenet_output, net_width, defor_depth):
        super().__init__()
        self.register_buffer('pos_poc', torch.pow(2.0, torch.arange(posbase_pe).float()))
        self.register_buffer('scale_rot_poc', torch.pow(2.0, torch.arange(scale_rotation_pe).float()))
        
        self.timenet = TimeNet(timenet_width, timenet_output)
        
        # Input channels: 3 (pos) + 3*posbase_pe*2 (pos PE) + timenet_output
        input_ch = 3 + (3 * posbase_pe * 2) + timenet_output
        layers = []
        for i in range(defor_depth):
            in_ch = input_ch if i == 0 else net_width
            out_ch = net_width
            layers.append(nn.Linear(in_ch, out_ch))
            if i < defor_depth - 1:
                layers.append(nn.ReLU())
        self.deformation_net = nn.Sequential(*layers)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1)
                nn.init.constant_(m.bias, 0)  # Fixed bug from [S2, unofficial]

    def forward(self, points, scales, rotations, opacities, times):
        # 1. Positional Encoding
        pos_pe = poc_fre(points, self.pos_poc)
        scale_rot_pe = poc_fre(torch.cat([scales, rotations], dim=-1), self.scale_rot_poc)
        
        # 2. Time Network
        time_out = self.timenet(times)
        
        # 3. Construct Input
        input_tensor = torch.cat([points, pos_pe, scale_rot_pe, time_out], dim=-1)
        
        # 4. Forward Deformation Net
        offsets = self.deformation_net(input_tensor)
        return offsets
```

**Edge Cases and Pitfalls**
*   **Bias Initialization Bug:** In the unofficial implementation [S2, unofficial], the `initialize_weights` function incorrectly applies `init.xavier_uniform_(m.weight, gain=1)` to the bias tensor `m.bias` instead of initializing it to zero or using `init.xavier_uniform_` on the bias. This can lead to poor convergence [S2, unofficial].
*   **Underfitting in Dynamic Scenes:** Without modeling 3D Gaussian motion (stretching/twisting), 4D Gaussians cannot fit dynamic scenes well, leading to underfitting during excessive stretching or failure to simulate microscopic movement [S3].
*   **Warm-up Stage:** Training without a warm-up coarse stage (optimizing 3D Gaussians first) can lead to numeric errors in optimizing the Gaussian deformation network and unstable training [S3].

## Subtopics

### Gaussian Deformation Decoder
A variant where the Gaussian deformation decoder $\mathcal{D}$ decodes features from a spatial-temporal structure encoder $\mathcal{H}$ using separate MLPs $\{\phi_x, \phi_r, \phi_s\}$ for position, rotation, and scale [S3]. It emphasizes that adjusting Gaussian size and shape is required to accurately model stretching and twisting of surface details [S3]. Ablation studies show that removing $\phi_x$ drops PSNR to 26.67 dB, removing $\phi_r$ drops PSNR to 33.08 dB, and removing $\phi_s$ drops PSNR to 33.02 dB, while keeping storage at 17 MB and training time at 8 mins [S3]. Storage for the Gaussian deformation field network $\Delta$ is 8 MB in monocular tracking settings [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S2, unofficial][S3].
*   **Memory Complexity:** Storage for the Gaussian deformation field network is 8 MB in monocular tracking settings [S3]. Total storage for the model (including Gaussians) is 17 MB in some ablation studies [S3].
*   **Measured Performance:** In ablation studies on synthetic datasets, the full model achieves higher PSNR/SSIM compared to variants without HexPlane or warm-up [S3]. Removing specific deformation MLPs significantly degrades PSNR [S3].
*   **Strengths:** Explicit representation allows for 4D Gaussian editing and tracking in monocular settings with low storage [S3]. Trunk-Branch design facilitates continuous dynamic mapping [S1].
*   **Limitations:** Shallow MLPs fall short in modeling complex deformations [S3]. Requires warm-up stage for stability [S3].
*   **When to Use:** For dynamic scene rendering where explicit Gaussian deformation is needed, especially in monocular settings with storage constraints [S3].
*   **When Not to Use:** For static scenes (use standard 3DGS) [G] or when computational resources for MLP inference are limited and high-frequency deformation is not critical [S3].

## Background
The method originates from the need to render dynamic scenes using 3D Gaussian Splatting [S1, S3]. The Trunk-Branch design was introduced in CC-4DGS [S1]. The specific implementation with positional encoding buffers and time networks is documented in unofficial repositories like ElenaViewSynthesis/4dgs [S2, unofficial]. The Gaussian Deformation Decoder variant is part of the 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering paper [S3].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
[S2] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S3] 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, https://doi.org/10.1109/cvpr52733.2024.01920, fetched 2026-10-26
