# DuDoTrans

Also called: Dual-Domain Transformer, DuDoTransModel

## Overview
DuDoTrans is a dual-domain transformer architecture for sparse-view CT reconstruction that adapts Swin Transformer blocks with window-based multi-head self-attention (W-MSA) and shifted windows to model local structures efficiently [S1, unofficial]. It distinguishes itself from global attention methods by restricting attention to local windows, lowering computational complexity from $O(N^2)$ to $O(N \cdot W_s^2)$ where $N$ is the number of tokens and $W_s$ is the window size [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input:** A batch of 2D images (sinograms or volume slices) with shape $(B, H, W, C)$, where $B$ is batch size, $H, W$ are spatial dimensions, and $C$ is the number of channels [S1, unofficial].
- **Output:** A refined 2D image tensor of shape $(B, H, W, C)$ [S1, unofficial].

### Data Structures
The core data structure relies on specific tensor layouts for relative position bias [S1, unofficial].
1.  **Relative Position Bias Table (`relative_position_bias_table`)**
    -   **Type:** Parameter tensor (learnable weights) [S1, unofficial].
    -   **Shape:** $((2W_h - 1)(2W_w - 1), \text{num\_heads})$ [S1, unofficial].
    -   **Initialization:** Zeros, followed by truncated normal distribution with standard deviation $0.02$ [S1, unofficial].
    -   **Purpose:** Stores learnable biases for relative spatial positions within an attention window [S1, unofficial].
2.  **Relative Position Index (`relative_position_index`)**
    -   **Type:** Buffer tensor (constant, not updated during training) [S1, unofficial].
    -   **Shape:** $(W_h W_w, W_h W_w)$ [S1, unofficial].
    -   **Content:** Integer indices mapping each pair of positions in the window to an entry in `relative_position_bias_table` [S1, unofficial].

### Parameters
-   **`window_size`**: Height and width of the attention window. Default: $(7, 7)$ [S1, unofficial].
-   **`shift_size`**: Shift size for Swin-MSA. If $0$, non-shifted windows are used. Default: $0$ [S1, unofficial].
-   **`mlp_ratio`**: Ratio of MLP hidden dimension to embedding dimension. Default: $4.0$ [S1, unofficial].
-   **`qk_scale`**: Override default QK scale. If `None`, defaults to $d_k^{-0.5}$ [S1, unofficial].

### Numbered Steps
1.  **Window Partitioning**: Reshape input tensor $x$ of shape $(B, H, W, C)$ into windows. Reshape to $(B, H/W_s, W_s, W/W_s, W_s, C)$, permute to $(B, H/W_s, W/W_s, W_s, W_s, C)$, and flatten to $(num\_windows \cdot B, W_s, W_s, C)$, where $W_s$ is window_size [S1, unofficial].
2.  **Relative Position Bias Calculation**: 
    1. Generate coordinates for the window: $coords_h = \text{arange}(W_h)$, $coords_w = \text{arange}(W_w)$ [S1, unofficial]. 
    2. Create meshgrid and flatten to $(2, W_h W_w)$ [S1, unofficial]. 
    3. Compute relative coordinates: $relative\_coords = coords\_flatten[:, :, \text{None}] - coords\_flatten[:, \text{None}, :]$ [S1, unofficial]. 
    4. Permute to $(W_h W_w, W_h W_w, 2)$ [S1, unofficial]. 
    5. Shift indices: $relative\_coords[:, :, 0] += W_h - 1$, $relative\_coords[:, :, 1] += W_w - 1$ [S1, unofficial]. 
    6. Map to 1D index: $relative\_coords[:, :, 0] *= 2 W_w - 1$ [S1, unofficial]. 
    7. Sum to get final index: $relative\_position\_index = relative\_coords.sum(-1)$ [S1, unofficial].
3.  **Window Attention Forward**: 
    1. Compute Q, K, V via linear projection and reshape: $qkv = \text{Linear}(x)$, reshape to $(B_, N, 3, \text{num\_heads}, C/\text{num\_heads})$, permute to $(3, B_, \text{num\_heads}, N, C/\text{num\_heads})$ [S1, unofficial]. 
    2. Scale Q: $q = q \cdot \text{scale}$ [S1, unofficial]. 
    3. Compute attention scores: $attn = q @ k^T$ [S1, unofficial]. 
    4. Add relative position bias: $bias = \text{table}[index]$, reshape to $(W_h W_w, W_h W_w, \text{num\_heads})$, permute to $(\text{num\_heads}, W_h W_w, W_h W_w)$, add to attn [S1, unofficial]. 
    5. Apply softmax [S1, unofficial]. 
    6. Apply attention dropout [S1, unofficial]. 
    7. Compute output: $x = (attn @ v)^T$, reshape, project, and apply projection dropout [S1, unofficial].
4.  **Window Reverse**: Reconstruct the image from windows. Reshape windows $(num\_windows \cdot B, W_s, W_s, C)$ to $(B, H/W_s, W/W_s, W_s, W_s, C)$, permute to $(B, H/W_s, W_s, W/W_s, W_s, C)$, and flatten to $(B, H, W, C)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        
        # Get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        x: shape (B_, N, C) where N = Wh * Ww
        mask: shape (B_, N, N) or None
        """
        B_, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, num_heads, N, head_dim
        
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        
        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww, Wh*Ww, nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0, mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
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

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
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
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output
```

### Edge Cases and Pitfalls
-   **Input Resolution vs Window Size:** If the input spatial resolution ($H$ or $W$) is smaller than or equal to the `window_size`, the `shift_size` is forced to $0$ and the `window_size` is reduced to the minimum input dimension to avoid invalid partitioning [S1, unofficial].
-   **Boundary Conditions:** The ray marching implementation (used in the parent differentiable tomography context) must handle cases where $dx$ or $dy$ is zero to avoid division by zero in $d\_ax$ and $d\_ay$ calculations [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** The window-based attention reduces complexity from $O(N^2)$ to $O(N \cdot W_s^2)$, where $N$ is the number of tokens (pixels) and $W_s$ is the window size [S1, unofficial].
-   **Strengths:** Efficient local modeling and ability to capture long-range dependencies via shifted windows [S1, unofficial].
-   **Limitations:** Not given in the sources.

## Background
DuDoTrans was introduced by Ce Wang, Kun Shang, Haimiao Zhang, Qian Li, and S. Kevin Zhou in the paper "DuDoTrans: Dual-Domain Transformer for Sparse-View CT Reconstruction," published in the International Workshop on Machine Learning for Medical Image Reconstruction in 2022 [S1, unofficial]. It builds upon the Swin Transformer architecture [S1, unofficial] and adapts it for the specific challenges of sparse-view computed tomography, where traditional reconstruction methods suffer from severe artifacts due to insufficient data [S1, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
