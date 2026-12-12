# DuDoTrans

Also called: DuDoTransModel

## Overview
DuDoTrans is a dual-domain transformer architecture for sparse-view CT reconstruction [S1, unofficial]. It addresses severe artifacts and resolution loss from limited angular sampling by leveraging self-attention to model long-range dependencies in projection and volume data [S1, unofficial]. Unlike standard Multi-Head Self-Attention which computes attention over the entire image with $O(N^2)$ complexity, DuDoTrans uses Window-based Multi-Head Self-Attention (W-MSA) to restrict attention to local windows, reducing complexity to $O(N \cdot W_s^2)$ while maintaining global context through shifted windows [S1, unofficial]. It builds on [Sparse-view Tomographic Reconstruction](24333-sparse-view-tomographic-reconstruction.md) and differs from [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md) and [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md) by explicitly partitioning features into fixed windows and applying cyclic shifts to bridge window boundaries [S1, unofficial].

## How it works
DuDoTrans adapts the Swin Transformer block structure to handle 2D image data typical in slice-wise CT reconstruction [S1, unofficial]. The core mechanism involves partitioning the input feature map into non-overlapping windows, computing self-attention within each window, and applying a relative position bias to maintain spatial awareness [S1, unofficial]. The architecture alternates between non-shifted and shifted window partitions to ensure information flow across window boundaries [S1, unofficial].

### Inputs and Outputs
- **Input**: A 4D tensor $x$ of shape $(B, H, W, C)$, where $B$ is batch size, $H$ and $W$ are height and width of the feature map, and $C$ is the number of channels (embedding dimension) [S1, unofficial].
- **Output**: A 4D tensor of the same shape $(B, H, W, C)$ [S1, unofficial].

### Data Structures and Layouts
- **`relative_position_bias_table`**: Parameter tensor of shape $((2W_h - 1)(2W_w - 1), \text{num\_heads})$. Initialized with zeros and truncated normal distribution (std=0.02) [S1, unofficial].
- **`relative_position_index`**: Buffer tensor of shape $(W_h W_w, W_h W_w)$, containing integer indices into `relative_position_bias_table` [S1, unofficial].

### Parameters
- **`window_size`**: Tuple $(W_h, W_w)$ defining the height and width of the attention windows. Default: $(7, 7)$ [S1, unofficial].
- **`shift_size`**: Integer defining the shift amount for the shifted window partition. If 0, non-shifted windows are used. Default: 0 [S1, unofficial].
- **`mlp_ratio`**: Float ratio of the MLP hidden dimension to the embedding dimension. Default: 4.0 [S1, unofficial].
- **`qk_scale`**: Float overriding the default scaling factor for Query and Key vectors. If `None`, defaults to $head\_dim^{-0.5}$ [S1, unofficial].
- **`num_heads`**: Integer number of attention heads. Derived from embedding dimension $C$ as $C / head\_dim$ [S1, unofficial].

### Algorithm Steps
1. **Window Partitioning**: Reshape input tensor $x$ of shape $(B, H, W, C)$ into windows. Reshape to $(B, H/W_s, W_s, W/W_s, W_s, C)$, permute to $(B, H/W_s, W/W_s, W_s, W_s, C)$, and flatten to $(num\_windows \cdot B, W_s, W_s, C)$, where $W_s$ is window_size [S1, unofficial].
2. **Relative Position Bias Calculation**:
   1. Generate coordinates for the window: $coords_h = \text{arange}(W_h)$, $coords_w = \text{arange}(W_w)$ [S1, unofficial].
   2. Create meshgrid and flatten to $(2, W_h W_w)$ [S1, unofficial].
   3. Compute relative coordinates: $relative\_coords = coords\_flatten[:, :, None] - coords\_flatten[:, None, :]$ [S1, unofficial].
   4. Permute to $(W_h W_w, W_h W_w, 2)$ [S1, unofficial].
   5. Shift indices: $relative\_coords[:, :, 0] += W_h - 1$, $relative\_coords[:, :, 1] += W_w - 1$ [S1, unofficial].
   6. Map to 1D index: $relative\_coords[:, :, 0] *= 2 W_w - 1$ [S1, unofficial].
   7. Sum to get final index: $relative\_position\_index = relative\_coords.sum(-1)$. The result is shape $(W_h W_w, W_h W_w)$ [S1, unofficial].
3. **Window Attention Forward Pass**:
   1. Compute Q, K, V via linear projection and reshape: $qkv = \text{Linear}(x)$, reshape to $(B_, N, 3, \text{num\_heads}, C/\text{num\_heads})$, permute to $(3, B_, \text{num\_heads}, N, C/\text{num\_heads})$ [S1, unofficial].
   2. Scale Q: $q = q \cdot scale$ [S1, unofficial].
   3. Compute attention scores: $attn = q @ k^T$ [S1, unofficial].
   4. Add relative position bias: $bias = \text{table}[index]$, reshape to $(W_h W_w, W_h W_w, \text{num\_heads})$, permute to $(\text{num\_heads}, W_h W_w, W_h W_w)$, add to attn [S1, unofficial].
   5. Apply softmax [S1, unofficial].
   6. Apply attention dropout [S1, unofficial].
   7. Compute output: $x = (attn @ v)^T$, reshape, project, and apply projection dropout [S1, unofficial].
4. **Window Reverse**: Reconstruct the image from windows. Reshape windows $(num\_windows \cdot B, W_s, W_s, C)$ to $(B, H/W_s, W/W_s, W_s, W_s, C)$, permute to $(B, H/W_s, W_s, W/W_s, W_s, C)$, and flatten to $(B, H, W, C)$ [S1, unofficial].

### Edge Cases and Pitfalls
- If the input resolution is smaller than or equal to the window size, the shift size is forced to 0 and the window size is reduced to the minimum input dimension to avoid invalid partitioning [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def window_partition(x, window_size):
    B, H, W, C = x.shape
    Wh, Ww = window_size
    # Reshape to (B, H/Wh, Wh, W/Ww, Ww, C)
    x = x.view(B, H // Wh, Wh, W // Ww, Ww, C)
    # Permute to (B, H/Wh, W/Ww, Wh, Ww, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # Flatten to (num_windows * B, Wh, Ww, C)
    windows = x.view(-1, Wh, Ww, C)
    return windows

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / (window_size[0] * window_size[1])))
    Wh, Ww = window_size
    # Reshape to (B, H/Wh, W/Ww, Wh, Ww, C)
    x = windows.view(B, H // Wh, W // Ww, Wh, Ww, -1)
    # Permute to (B, H/Wh, Wh, W/Ww, Ww, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # Flatten to (B, H, W, C)
    x = x.view(B, H, W, -1)
    return x

def compute_relative_position_index(Wh, Ww):
    coords_h = torch.arange(Wh)
    coords_w = torch.arange(Ww)
    coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
    coords_flatten = torch.flatten(coords, 1)
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
    relative_coords = relative_coords.permute(1, 2, 0).contiguous()
    relative_coords[:, :, 0] += Wh - 1
    relative_coords[:, :, 1] += Ww - 1
    relative_coords[:, :, 0] *= 2 * Ww - 1
    relative_position_index = relative_coords.sum(-1)
    return relative_position_index

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qk_scale=None):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale if qk_scale is not None else head_dim ** -0.5
        
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        
        self.register_buffer("relative_position_index", 
                             compute_relative_position_index(window_size[0], window_size[1]))
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        B_, N, C = x.shape
        # 1. Linear projection and reshape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 2. Scale Q
        q = q * self.scale
        # 3. Attention scores
        attn = (q @ k.transpose(-2, -1))
        
        # 4. Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn += relative_position_bias
        
        # 5. Softmax
        attn = attn.softmax(dim=-1)
        # 6. Attention dropout
        attn = F.dropout(attn, p=0.0, training=self.training)
        # 7. Output computation
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = F.dropout(x, p=0.0, training=self.training)
        return x
```

## Operating characteristics
- **Time Complexity**: Window attention reduces complexity from $O(N^2)$ to $O(N \cdot W_s^2)$, where $N$ is the number of tokens and $W_s$ is the window size [S1, unofficial].
- **Memory Complexity**: Not given in the sources.
- **Performance**: Effective in mitigating artifacts in sparse-view CT reconstruction by capturing long-range dependencies through the dual-domain approach and shifted windows [S1, unofficial].
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
DuDoTrans was introduced by Ce Wang, Kun Shang, Haimiao Zhang, Qian Li, and S. Kevin Zhou in the paper "DuDoTrans: Dual-Domain Transformer for Sparse-View CT Reconstruction," published in the International Workshop on Machine Learning for Medical Image Reconstruction in 2022 [S1, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
