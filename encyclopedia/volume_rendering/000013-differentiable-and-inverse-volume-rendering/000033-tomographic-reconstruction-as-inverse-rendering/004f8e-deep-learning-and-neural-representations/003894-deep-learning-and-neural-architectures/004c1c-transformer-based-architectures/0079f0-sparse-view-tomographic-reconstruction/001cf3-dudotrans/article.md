# DuDoTrans

Also called: DuDoTransModel

## Overview
DuDoTrans is a dual-domain transformer architecture for sparse-view computed tomography (CT) reconstruction [S1, unofficial]. It addresses the ill-posed nature of reconstructing 3D volumes from limited projection angles by leveraging Swin Transformer blocks with window-based multi-head self-attention (W-MSA) and shifted windows [S1, unofficial]. Unlike standard multi-head self-attention which computes attention over the entire image, this method restricts attention to local windows, reducing computational complexity [S1, unofficial].

## How it works
DuDoTrans processes input sinograms to output reconstructed volume slices or 3D volumes [S1, unofficial]. The core mechanism relies on Swin Transformer blocks adapted for 2D image processing, which are applied to features extracted from the sinogram [S1, unofficial].

### Data Structures
The implementation utilizes specific tensor layouts for attention mechanisms:
*   **Input Tensor**: Shape $(B, H, W, C)$, where $B$ is batch size, $H, W$ are height and width, and $C$ is the embedding dimension [S1, unofficial].
*   **Window Partitioned Tensor**: Shape $(num\_windows \cdot B, W_s, W_s, C)$, where $W_s$ is the window size [S1, unofficial].
*   **Relative Position Bias Table**: Parameter tensor of shape $((2 W_h - 1)(2 W_w - 1), num\_heads)$, initialized with zeros and truncated normal distribution (std=0.02) [S1, unofficial].
*   **Relative Position Index**: Buffer tensor of shape $(W_h W_w, W_h W_w)$, containing integer indices into the bias table [S1, unofficial].

### Steps
The forward pass of a Swin Transformer block within DuDoTrans involves the following steps:

1.  **Window Partitioning**:
    Reshape the input tensor $x$ of shape $(B, H, W, C)$ into non-overlapping windows [S1, unofficial].
    1.  Reshape to $(B, H/W_s, W_s, W/W_s, W_s, C)$ [S1, unofficial].
    2.  Permute to $(B, H/W_s, W/W_s, W_s, W_s, C)$ [S1, unofficial].
    3.  Flatten to $(num\_windows \cdot B, W_s, W_s, C)$, where $num\_windows = (H/W_s) \cdot (W/W_s)$ [S1, unofficial].

2.  **Window Attention (W-MSA)**:
    Compute attention within each window.
    1.  Compute Query, Key, and Value projections: $qkv = \text{Linear}(x)$ [S1, unofficial].
    2.  Reshape $qkv$ to $(B_, N, 3, num\_heads, C/num\_heads)$, where $B_ = num\_windows \cdot B$ and $N = W_s^2$ [S1, unofficial].
    3.  Permute to $(3, B_, num\_heads, N, C/num\_heads)$ [S1, unofficial].
    4.  Extract $Q, K, V$ from the first dimension [S1, unofficial].
    5.  Scale $Q$: $Q = Q \cdot scale$, where $scale = head\_dim^{-0.5}$ unless overridden by `qk_scale` [S1, unofficial].
    6.  Compute attention scores: $attn = Q @ K^T$ [S1, unofficial].
    7.  **Relative Position Bias**:
        *   Generate coordinates: $coords_h = \text{arange}(W_h)$, $coords_w = \text{arange}(W_w)$ [S1, unofficial].
        *   Create meshgrid and flatten to $(2, W_h W_w)$ [S1, unofficial].
        *   Compute relative coordinates: $relative\_coords = coords\_flatten[:, :, None] - coords\_flatten[:, None, :]$ [S1, unofficial].
        *   Permute to $(W_h W_w, W_h W_w, 2)$ [S1, unofficial].
        *   Shift indices: $relative\_coords[:, :, 0] += W_h - 1$, $relative\_coords[:, :, 1] += W_w - 1$ [S1, unofficial].
        *   Map to 1D index: $relative\_coords[:, :, 0] *= 2 W_w - 1$ [S1, unofficial].
        *   Sum to get final index: $relative\_position\_index = relative\_coords.sum(-1)$ [S1, unofficial].
        *   Lookup bias: $bias = \text{table}[relative\_position\_index]$ [S1, unofficial].
        *   Reshape bias to $(W_h W_w, W_h W_w, num\_heads)$ and permute to $(num\_heads, W_h W_w, W_h W_w)$ [S1, unofficial].
        *   Add bias to $attn$ [S1, unofficial].
    8.  Apply softmax to $attn$ [S1, unofficial].
    9.  Apply attention dropout [S1, unofficial].
    10. Compute output: $out = (attn @ V)^T$ [S1, unofficial].
    11. Reshape, project via linear layer, and apply projection dropout [S1, unofficial].

3.  **Window Reverse**:
    Reconstruct the image from the windowed features [S1, unofficial].
    1.  Reshape windows $(num\_windows \cdot B, W_s, W_s, C)$ to $(B, H/W_s, W/W_s, W_s, W_s, C)$ [S1, unofficial].
    2.  Permute to $(B, H/W_s, W_s, W/W_s, W_s, C)$ [S1, unofficial].
    3.  Flatten to $(B, H, W, C)$ [S1, unofficial].

4.  **Shifted Window Processing**:
    If `shift_size` > 0, apply cyclic shifts to the input tensor before window partitioning to enable cross-window connections [S1, unofficial].

5.  **Feed-Forward Network (MLP)**:
    Apply a point-wise MLP to the output of the attention block [S1, unofficial]. The hidden dimension is $C \cdot mlp\_ratio$ [S1, unofficial].

### Parameters
*   **window_size**: Height and width of the attention window. Default: $(7, 7)$ [S1, unofficial].
*   **shift_size**: Shift size for Swin-MSA. If 0, non-shifted windows are used. Default: 0 [S1, unofficial].
*   **mlp_ratio**: Ratio of MLP hidden dimension to embedding dimension. Default: 4.0 [S1, unofficial].
*   **qk_scale**: Override default QK scale. If None, defaults to $head\_dim^{-0.5}$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Input Resolution < Window Size**: If the input resolution is smaller than or equal to the window size, the shift size is forced to 0 and the window size is reduced to the minimum input dimension to avoid invalid partitioning [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        Wh, Ww = self.window_size
        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * Wh - 1) * (2 * Ww - 1), num_heads)
        )
        
        # Relative position index calculation
        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += Wh - 1  # shift to start from 0
        relative_coords[:, :, 1] += Ww - 1
        relative_coords[:, :, 0] *= 2 * Ww - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        # Compute Q, K, V via linear projection and reshape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, num_heads, N, head_dim
        
        # Scale Q
        q = q * self.scale
        # Compute attention scores
        attn = q @ k.transpose(-2, -1)
        
        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            
        # Apply softmax
        attn = self.softmax(attn)
        # Apply attention dropout
        attn = self.attn_drop(attn)
        
        # Compute output
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        # Project and apply projection dropout
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

def window_partition(x, window_size):
    B, H, W, C = x.shape
    # Reshape to (B, H/Ws, Ws, W/Ws, Ws, C)
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # Permute to (B, H/Ws, W/Ws, Ws, Ws, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # Flatten to (num_windows*B, Ws, Ws, C)
    windows = windows.view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # Reshape to (B, H/Ws, W/Ws, Ws, Ws, C)
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    # Permute to (B, H/Ws, Ws, W/Ws, Ws, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # Flatten to (B, H, W, C)
    x = x.view(B, H, W, -1)
    return x

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        # Edge case: input resolution <= window size
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
            
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift if shift_size > 0
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Window partitioning
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # Window attention
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # Window reverse
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN (MLP)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output
```

## Operating characteristics
*   **Complexity**: The window-based attention reduces computational complexity from $O(N^2)$ to $O(N \cdot W_s^2)$, where $N$ is the number of tokens and $W_s$ is the window size [S1, unofficial].
*   **Performance**: DuDoTrans demonstrates superior performance in sparse-view scenarios compared to standard CNNs and non-dual-domain transformers, effectively recovering high-frequency details that are often lost in undersampled data [S1, unofficial].
*   **Strengths**: Ability to capture long-range dependencies in both spatial and frequency domains; robustness to sparse view artifacts [S1, unofficial].
*   **When to use**: Sparse-view CT reconstruction where high fidelity is required and computational resources allow for transformer-based inference [S1, unofficial].
*   **When not to use**: Real-time applications with strict latency constraints or extremely limited memory budgets [S1, unofficial].

## Background
DuDoTrans was introduced by Ce Wang, Kun Shang, Haimiao Zhang, Qian Li, and S. Kevin Zhou in the paper "DuDoTrans: Dual-Domain Transformer for Sparse-View CT Reconstruction," published in the International Workshop on Machine Learning for Medical Image Reconstruction in 2022 [S1, unofficial]. It builds upon the Transformer-based Architectures family, specifically adapting Swin Transformer blocks for tomographic reconstruction tasks [S1, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
