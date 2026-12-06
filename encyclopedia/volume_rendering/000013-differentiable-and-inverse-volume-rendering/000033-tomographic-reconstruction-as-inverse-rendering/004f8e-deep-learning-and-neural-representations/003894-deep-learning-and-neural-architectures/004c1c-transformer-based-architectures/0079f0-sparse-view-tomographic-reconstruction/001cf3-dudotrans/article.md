# DuDoTrans

Also called: DuDoTransModel

## Overview
DuDoTrans is a dual-domain transformer architecture for sparse-view CT reconstruction [S1, unofficial]. It utilizes Swin Transformer blocks with window-based multi-head self-attention (W-MSA) and shifted windows [S1, unofficial]. Unlike standard multi-head self-attention which computes attention over the entire image, W-MSA restricts attention to local windows, reducing computational complexity from $O(N^2)$ to $O(N \cdot W_s^2)$ where $N$ is the number of tokens and $W_s$ is the window size [S1, unofficial].

## How it works
DuDoTrans processes 2D slices or sinograms using Swin Transformer blocks [S1, unofficial]. The core operations involve window partitioning, relative position bias calculation, window attention, and window reverse [S1, unofficial].

### Inputs and Outputs
*   **Input:** A tensor $x$ of shape $(B, H, W, C)$, where $B$ is batch size, $H$ and $W$ are height and width, and $C$ is the embedding dimension [S1, unofficial].
*   **Output:** A tensor of the same shape $(B, H, W, C)$ [S1, unofficial].

### Data Structures
1.  **Window Partitioned Tensor:** Layout $(num\_windows \cdot B, W_s, W_s, C)$ [S1, unofficial]. Derived from input $(B, H, W, C)$ by reshaping to $(B, H/W_s, W_s, W/W_s, W_s, C)$, permuting to $(B, H/W_s, W/W_s, W_s, W_s, C)$, and flattening to $(num\_windows \cdot B, W_s, W_s, C)$, where $W_s$ is window_size [S1, unofficial]. $num\_windows = (H/W_s) \times (W/W_s)$ [S1, unofficial].
2.  **Relative Position Bias Table:** Parameter tensor of shape $((2 W_h - 1)(2 W_w - 1), num\_heads)$ [S1, unofficial]. Initialized with zeros and truncated normal distribution (std=0.02) [S1, unofficial].
3.  **Relative Position Index:** Buffer tensor of shape $(W_h W_w, W_h W_w)$, containing integer indices into `relative_position_bias_table` [S1, unofficial].

### Numbered Steps
1.  **Window Partitioning:** Reshape input tensor $x$ of shape $(B, H, W, C)$ into windows. Reshape to $(B, H/W_s, W_s, W/W_s, W_s, C)$, permute to $(B, H/W_s, W/W_s, W_s, W_s, C)$, and flatten to $(num\_windows \cdot B, W_s, W_s, C)$, where $W_s$ is window_size [S1, unofficial].
2.  **Relative Position Bias Calculation:** 1. Generate coordinates for the window: $coords_h = \text{arange}(W_h)$, $coords_w = \text{arange}(W_w)$ [S1, unofficial]. 2. Create meshgrid and flatten to $(2, W_h W_w)$ [S1, unofficial]. 3. Compute relative coordinates: $relative\_coords = coords\_flatten[:, :, None] - coords\_flatten[:, None, :]$ [S1, unofficial]. 4. Permute to $(W_h W_w, W_h W_w, 2)$ [S1, unofficial]. 5. Shift indices: $relative\_coords[:, :, 0] += W_h - 1$, $relative\_coords[:, :, 1] += W_w - 1$ [S1, unofficial]. 6. Map to 1D index: $relative\_coords[:, :, 0] *= 2 W_w - 1$ [S1, unofficial]. 7. Sum to get final index: $relative\_position\_index = relative\_coords.sum(-1)$ [S1, unofficial].
3.  **Window Attention Forward:** 1. Compute Q, K, V via linear projection and reshape: $qkv = \text{Linear}(x)$, reshape to $(B_, N, 3, num\_heads, C/num\_heads)$, permute to $(3, B_, num\_heads, N, C/num\_heads)$ [S1, unofficial]. 2. Scale Q: $q = q \cdot scale$ [S1, unofficial]. 3. Compute attention scores: $attn = q @ k^T$ [S1, unofficial]. 4. Add relative position bias: $bias = \text{table}[index]$, reshape to $(W_h W_w, W_h W_w, num\_heads)$, permute to $(num\_heads, W_h W_w, W_h W_w)$, add to attn [S1, unofficial]. 5. Apply softmax [S1, unofficial]. 6. Apply attention dropout [S1, unofficial]. 7. Compute output: $x = (attn @ v)^T$, reshape, project, and apply projection dropout [S1, unofficial].
4.  **Window Reverse:** Reconstruct the image from windows. Reshape windows $(num\_windows \cdot B, W_s, W_s, C)$ to $(B, H/W_s, W/W_s, W_s, W_s, C)$, permute to $(B, H/W_s, W_s, W/W_s, W_s, C)$, and flatten to $(B, H, W, C)$ [S1, unofficial].

### Formulas
*   **Attention Score:** $attn = \text{softmax}(q \cdot k^T + bias)$ [S1, unofficial].
*   **Complexity Reduction:** Standard MHA complexity is $O(N^2)$. W-MSA complexity is $O(N \cdot W_s^2)$, where $N$ is the total number of tokens and $W_s$ is the window size [S1, unofficial].

### Parameters
*   **window_size:** The height and width of the attention window. Default tuple: $(7, 7)$ [S1, unofficial].
*   **shift_size:** The shift size for Swin-MSA. If 0, non-shifted windows are used. Default value: 0 [S1, unofficial].
*   **mlp_ratio:** Ratio of MLP hidden dimension to embedding dimension. Default value: 4.0 [S1, unofficial].
*   **qk_scale:** Override default QK scale. If None, defaults to $head\_dim^{-0.5}$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Input Resolution < Window Size:** If the input resolution is smaller than or equal to the window size, the shift size is forced to 0 and the window size is reduced to the minimum input dimension to avoid invalid partitioning [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        x: shape (B_, N, C) where N = window_size[0] * window_size[1]
        mask: shape (B_, num_windows, N, N) or None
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
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask_matrix):
        H, W = self.H, self.W
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, Wh, Ww, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, Wh*Ww, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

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
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output
```

## Operating characteristics
*   **Time Complexity:** The use of Window Attention reduces the complexity of self-attention from $O(N^2)$ to $O(N \cdot W_s^2)$, where $N$ is the number of tokens and $W_s$ is the window size [S1, unofficial].
*   **Memory Complexity:** Memory usage is dominated by the storage of the attention maps within windows and the relative position bias table [S1, unofficial].
*   **Strengths:** Efficient local attention modeling and ability to capture long-range dependencies via shifted windows [S1, unofficial].
*   **Limitations:** Performance may degrade if the window size is not appropriate for the scale of features in the data [S1, unofficial].

## Background
DuDoTrans was introduced by Ce Wang, Kun Shang, Haimiao Zhang, Qian Li, and S. Kevin Zhou in the paper "DuDoTrans: Dual-Domain Transformer for Sparse-View CT Reconstruction," published in the International Workshop on Machine Learning for Medical Image Reconstruction in 2022 [S1, unofficial]. It builds upon the Swin Transformer architecture, adapting its window-based attention mechanism for tomographic reconstruction [S1, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
