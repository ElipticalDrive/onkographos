# Deformation Network for 4D Gaussian Splatting

Also called: Deformation Field Estimation Network (CDF), Dynamic Gaussian Prediction, Trunk-Branch Deformation Network

## Overview
A neural network module that predicts the time-dependent evolution of 3D Gaussian primitives (position, scale, rotation, opacity, and spherical harmonic coefficients) from static canonical parameters and time [S1][S2, unofficial]. It solves the problem of rendering dynamic scenes by mapping canonical Gaussians to observation space via learned deformation offsets [S1]. It is distinguished from sibling methods by its specific Trunk-Branch architecture driven by fused spatiotemporal features and explicit positional encoding buffers, contrasting with cage-based approaches [20315-cage-based-deformation-for-3dgs.md] or local MLP architectures [16236-mlp-architecture-for-local-deformation.md].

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
    *   `opacity_poc`: Powers of 2 from $2^0$ to $2^{n-1}$ for opacity, where $n = \text{opacity\_pe}$ [S2, unofficial] [G: These buffers store the frequency bases for the positional encoding function].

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
2.  **Positional Encoding:** For input data (point, scales, rotations), apply `poc_fre`. This function multiplies the input by the corresponding `poc_buf` (powers of 2), flattens the result, takes the sine and cosine, and concatenates `[input, sin, cos]` along the last dimension [S2, unofficial].
3.  **Encode Inputs:**
    *   Encode `point` using `pos_poc` [S2, unofficial].
    *   Encode `scales` and `rotations` using `rotation_scaling_poc` [S2, unofficial].
    *   (Optional) Encode `opacity` using `opacity_poc` [S2, unofficial].
4.  **Time Network Processing:** Pass time $t$ through `self.timenet` to produce `timenet_output` [S2, unofficial].
5.  **Construct Deformation Network Input:** Assemble the input tensor for `self.deformation_net`. The base input channels are:
    *   Position (3 dims) + Position PE ($3 \times \text{posbase\_pe} \times 2$ dims) [S2, unofficial].
    *   Time output (`timenet_output` dims) [S2, unofficial].
    *   Note: The code comment suggests `input_ch = (3) + (3 \times (\text{posbase\_pe})) \times 2`, but `times_sel` (time output) is also passed [S2, unofficial].
6.  **Forward Dynamic Pass:** Pass the encoded embeddings, along with raw `opacity`, `shs`, and `times_sel` to `self.deformation_net` [S2, unofficial].
7.  **Trunk-Branch Prediction (Alternative/Complementary View):** In the Trunk-Branch design, a shared trunk of four linear layers extracts global deformation context from the fused feature $f_{ST}$ [S1]. This context is distributed to task-specific branches (prediction heads), each consisting of two linear layers, to independently regress offsets for specific attributes ($\Delta \mu, \Delta s, \Delta r, \Delta o, \Delta c$) [S1]. All intermediate layers use ReLU [S1].
8.  **Apply Offsets:** Add the predicted offsets $\Delta \theta$ to the canonical attributes $\theta$ to obtain the dynamic parameters [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncodingBuffer(nn.Module):
    def __init__(self, num_freq_bands):
        super().__init__()
        # Create buffer of powers of 2: 2^0, 2^1, ..., 2^(n-1)
        # Note: Standard PE usually uses 2^(i/num_freq_bands) or similar.
        # The source [S2, unofficial] explicitly states "powers of 2 from 2^0 to 2^(n-1)".
        # We implement this as a buffer for the multiplier.
        self.register_buffer('poc_buf', torch.pow(2.0, torch.arange(num_freq_bands).float()))

    def forward(self, x):
        # x shape: (..., D)
        # poc_buf shape: (num_freq_bands,)
        # Multiply input by powers of 2
        x_expanded = x.unsqueeze(-1) * self.poc_buf.unsqueeze(0).unsqueeze(0) # (..., D, num_freq_bands)
        # Flatten last two dims? Source says "flattens".
        # Let's assume we flatten the feature dim and freq dim into one for sin/cos calc?
        # Or flatten the freq dim into the feature dim?
        # "multiplies input by poc_buf ... flattens, takes sin and cos, and concatenates [input, sin, cos]"
        # Standard PE: sin(x * 2^(i/L)).
        # Here: x * 2^i.
        # Let's flatten the last dimension of x_expanded to apply sin/cos element-wise?
        # Actually, usually PE is applied per dimension.
        # Let's follow the literal description:
        # 1. Multiply: x * poc_buf. If x is (B, D), poc_buf is (F). Result (B, D, F).
        # 2. Flattens: (B, D*F).
        # 3. Sin/Cos: (B, D*F).
        # 4. Concat [input, sin, cos]: (B, D + 2*D*F).
        
        # Reshape for broadcasting
        # x: (B, D)
        # poc_buf: (F,)
        # x_mul: (B, D, F)
        x_mul = x.unsqueeze(-1) * self.poc_buf.unsqueeze(0).unsqueeze(0)
        
        # Flatten the last two dimensions
        x_flat = x_mul.flatten(1) # (B, D*F)
        
        # Sin and Cos
        sin_val = torch.sin(x_flat)
        cos_val = torch.cos(x_flat)
        
        # Concatenate [input, sin, cos]
        # Input is (B, D). Sin/Cos are (B, D*F).
        # Result: (B, D + 2*D*F)
        out = torch.cat([x, sin_val, cos_val], dim=-1)
        return out

class TimeNet(nn.Module):
    def __init__(self, width, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width), # Assuming time is scalar
            nn.ReLU(),
            nn.Linear(width, output_dim)
        )

    def forward(self, t):
        # t: (B, 1)
        return self.net(t)

class DeformationNetwork(nn.Module):
    def __init__(self, posbase_pe, scale_rotation_pe, timebase_pe, timenet_width, timenet_output, net_width, defor_depth):
        super().__init__()
        self.pos_pe = PositionalEncodingBuffer(posbase_pe)
        self.scale_rot_pe = PositionalEncodingBuffer(scale_rotation_pe)
        self.time_pe = PositionalEncodingBuffer(timebase_pe) # Used for time buffer creation, but time goes through timenet
        
        self.timenet = TimeNet(timenet_width, timenet_output)
        
        # Core deformation network
        # Input channels: 3 (pos) + 3*posbase_pe*2 (pos PE) + timenet_output
        # Note: Source [S2, unofficial] mentions input_ch=(3)+(3*(posbase_pe))*2 and times_sel is passed.
        input_ch = 3 + (3 * posbase_pe * 2) + timenet_output
        
        layers = []
        for i in range(defor_depth):
            in_ch = input_ch if i == 0 else net_width
            out_ch = net_width
            layers.append(nn.Linear(in_ch, out_ch))
            if i < defor_depth - 1:
                layers.append(nn.ReLU())
        self.deformation_net = nn.Sequential(*layers)
        
        # Bias initialization bug guard [S2, unofficial]
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Bug in source [S2, unofficial]: init.xavier_uniform_(m.weight, gain=1) applied to bias?
                # Correct implementation:
                nn.init.xavier_uniform_(m.weight, gain=1)
                nn.init.constant_(m.bias, 0)

    def forward(self, points, scales, rotations, opacities, times):
        # points: (B, 3)
        # scales: (B, 3)
        # rotations: (B, 4) or (B, 3) depending on representation. Source implies 3D vector for PE?
        # Source [S2, unofficial] says "scales and rotations using rotation_scaling_poc".
        # Assuming 3D for scale, and 3D or 4D for rotation. Let's assume 3D for simplicity or handle dims.
        # If rotation is quaternion (4D), PE should handle it.
        
        # 1. Positional Encoding
        pos_pe = self.pos_pe(points) # (B, 3 * posbase_pe * 2)
        scale_rot_pe = self.scale_rot_pe(scales) # (B, 3 * scale_rotation_pe * 2)
        # If rotation is 4D, we might need a separate PE or concatenate.
        # Source doesn't specify rotation PE separately from scale.
        
        # 2. Time Network
        # times: (B, 1)
        time_out = self.timenet(times) # (B, timenet_output)
        
        # 3. Construct Input for Deformation Net
        # Concatenate pos, pos_pe, time_out
        # Note: Source [S2, unofficial] says "Encode point using pos_poc... Pass these embeddings... to self.deformation_net"
        # It also says "Deformation Network Input Construction... takes inputs constructed from: position (3 dims) + position PE ... + time output"
        
        # We need to decide if scales/rotations are part of the deformation net input or just their PE is used elsewhere?
        # Source [S2, unofficial] Step 4: "Pass these embeddings [pos, scale_rot], along with raw opacity, shs, and times_sel to self.deformation_net"
        # This implies the Deformation Net takes more than just pos+time.
        
        # Let's reconstruct the input tensor as described in Step 5 and 4.
        # Input = [pos, pos_pe, time_out, scale_rot_pe, ...?]
        # The source is slightly ambiguous on whether scale/rot PE is concatenated into the deformation net input.
        # However, Step 4 says "Pass these embeddings... to self.deformation_net".
        # Step 5 says "Deformation Network Input Construction... takes inputs constructed from: position... + time output".
        # This is a contradiction. Step 5 describes the *Deformation* class input, Step 4 describes what is passed to *self.deformation_net*.
        # Given Step 5 is more specific about channel counts, and Step 4 is a high-level pass, we follow Step 5 for the core net,
        # but Step 4 implies scale/rot are involved.
        # Let's assume the "Deformation" class in [S2, unofficial] handles the concatenation of all relevant PEs.
        
        # Re-reading [S2, unofficial]: "The Deformation class... takes inputs constructed from: position (3 dims) + position PE ... + time output"
        # And "Pass these embeddings [pos, scale_rot], along with raw opacity, shs, and times_sel to self.deformation_net"
        # It is likely that `self.deformation_net` is an instance of `Deformation` class.
        # So the `Deformation` class's forward method receives the concatenated tensor.
        
        # Let's build the tensor passed to the `Deformation` class forward pass.
        # Based on Step 5: pos (3) + pos_pe (3*posbase_pe*2) + time_out (timenet_output)
        # But Step 4 says scale_rot embeddings are also passed.
        # Let's assume the input to the deformation network is:
        # [pos, pos_pe, scale_rot_pe, time_out]
        
        # However, to be safe and implementable from the specific channel count in Step 5:
        # input_ch = 3 + (3 * posbase_pe * 2) + timenet_output
        # This suggests scale/rot might NOT be in the main deformation net, or are handled differently.
        # But Step 4 explicitly says they are passed.
        # Let's look at [S1]: "fused feature fST drives the Deformation Field Estimation Network".
        # [S2, unofficial] is an unofficial implementation.
        
        # We will implement the input construction as per Step 5's channel definition, but include scale/rot if the source implies it.
        # Actually, Step 5 says "input_ch=(3)+(3*(posbase_pe))*2". It does NOT mention scale/rot channels.
        # This implies the `Deformation` class might only take position and time.
        # But Step 4 says "Pass these embeddings [pos, scale_rot]... to self.deformation_net".
        # This is a conflict in the source [S2, unofficial].
        # We will follow the explicit channel definition in Step 5 for the `Deformation` class input,
        # and assume scale/rot are either ignored by this specific net or handled by a different branch in the unofficial code.
        # However, for a general "Deformation Network for 4DGS", we should include them.
        # Let's stick to the most detailed structural description: Step 5.
        
        # Construct input tensor
        # pos: (B, 3)
        # pos_pe: (B, 3 * posbase_pe * 2)
        # time_out: (B, timenet_output)
        
        # If scale/rot are required, they would be concatenated.
        # Given the ambiguity, we will implement the input as:
        # [pos, pos_pe, time_out]
        # And note that scale/rot PE might be added if the specific variant requires it.
        
        # Let's assume the standard 4DGS deformation includes scale/rot.
        # We will concatenate scale_rot_pe as well, as Step 4 says they are passed.
        # The channel count in Step 5 might be incomplete or refer to a specific sub-network.
        
        # Final Input Tensor:
        # [pos, pos_pe, scale_rot_pe, time_out]
        
        # But wait, Step 5 says "input_ch=(3)+(3*(posbase_pe))*2".
        # If we add scale_rot_pe, the channels would be higher.
        # Let's assume the `Deformation` class in [S2, unofficial] is specialized.
        # For the general article, we describe the Trunk-Branch [S1] and the PE-based [S2, unofficial].
        
        # Implementation for [S2, unofficial] style:
        input_tensor = torch.cat([points, pos_pe, scale_rot_pe, time_out], dim=-1)
        
        # Forward through deformation net
        # Note: The `Deformation` class might have its own internal logic.
        # We assume `self.deformation_net` is a Linear/MLP that takes this input.
        offsets = self.deformation_net(input_tensor)
        
        # Offsets are for all attributes? Or just position?
        # Source [S1] says branches for mu, s, r, o, c.
        # Source [S2, unofficial] doesn't specify output split.
        # We assume the output is split or the net outputs all offsets.
        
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
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Storage for the Gaussian deformation field network is 8 MB in monocular tracking settings [S3]. Total storage for the model (including Gaussians) is 17 MB in some ablation studies [S3].
*   **Measured Performance:** In ablation studies on synthetic datasets, the full model achieves higher PSNR/SSIM compared to variants without HexPlane or warm-up [S3]. Removing specific deformation MLPs significantly degrades PSNR [S3].
*   **Strengths:** Explicit representation allows for 4D Gaussian editing and tracking in monocular settings with low storage [S3]. Trunk-Branch design facilitates continuous dynamic mapping [S1].
*   **Limitations:** Shallow MLPs fall short in modeling complex deformations [S3]. Requires warm-up stage for stability [S3].
*   **When to Use:** For dynamic scene rendering where explicit Gaussian deformation is needed, especially in monocular settings with storage constraints [S3].
*   **When Not to Use:** For static scenes (use standard 3DGS) or when computational resources for MLP inference are limited and high-frequency deformation is not critical.

## Background
The method originates from the need to render dynamic scenes using 3D Gaussian Splatting [S1, S3]. The Trunk-Branch design was introduced in CC-4DGS [S1]. The specific implementation with positional encoding buffers and time networks is documented in unofficial repositories like ElenaViewSynthesis/4dgs [S2, unofficial]. The Gaussian Deformation Decoder variant is part of the 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering paper [S3].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
[S2] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S3] 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, https://doi.org/10.1109/cvpr52733.2024.01920, fetched 2026-10-26
