# 1D Convolutional MLP
Also called: Point-wise prediction network

## Overview
The 1D Convolutional MLP is a neural network module that stacks 1D convolutional layers with kernel size 1 to process feature vectors, optionally employing residual connections and batch normalization [S1, unofficial]. It transforms an input tensor of shape $(N, C_{in}, L)$ into an output tensor of shape $(N, C_{out}, L)$ [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A tensor $x$ of shape $(N, C_{in}, L)$, where $N$ is the batch size, $C_{in}$ is the number of input channels (typically $C_0$ from the channel list), and $L$ is the sequence length [S1, unofficial].
*   **Output**: A tensor of shape $(N, C_{out}, L)$, where $C_{out}$ is the final channel dimension specified in the configuration [S1, unofficial].

**Data Structures**
The module is defined by a configuration containing:
*   `channels`: A list of integers $[C_0, C_1, \dots, C_K]$ specifying the channel dimensions for each layer [S1, unofficial].
*   `residual`: A boolean flag enabling residual connections for layers $i > 0$ [S1, unofficial].
*   `use_bn`: A boolean flag enabling `BatchNorm1d` on intermediate layers [S1, unofficial].
*   `last_bn`: A boolean flag enabling `BatchNorm1d` on the final layer [S1, unofficial].
*   `last_act`: A boolean flag enabling `LeakyReLU` on the final layer [S1, unofficial].

**Numbered Steps**
1.  Initialize an empty module list `mlps`. Iterate through layer indices $i$ from $0$ to $K-1$ [S1, unofficial].
2.  For each layer $i$, determine input channels as $C_i$ if $i=0$ or `residual` is `False`, otherwise $C_i + C_0$ [S1, unofficial]. Determine output channels as $C_{i+1}$ [S1, unofficial]. Create a `Conv1d` layer with kernel size 1, input channels, and output channels [S1, unofficial]. If $i < K-1$, conditionally append `BatchNorm1d(C_{i+1})` if `use_bn` is `True`, and always append `LeakyReLU(inplace=True)` [S1, unofficial]. If $i = K-1$, conditionally append `BatchNorm1d(C_{i+1})` if `last_bn` is `True`, and conditionally append `LeakyReLU(inplace=True)` if `last_act` is `True` [S1, unofficial]. Wrap the sequence in an `nn.Sequential` container and append to `mlps` [S1, unofficial].
3.  Forward pass: Initialize $x_{curr} = x$ [S1, unofficial]. For each layer module $m$ at index $i$, if $i > 0$ and `residual` is `True`, concatenate $x_{curr}$ and the original input $x$ along the channel dimension [S1, unofficial]. Pass the concatenated tensor through $m$ to update $x_{curr}$ [S1, unofficial]. Return $x_{curr}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class Conv1dMLP(nn.Module):
    def __init__(self, channels, residual=True, use_bn=True, last_bn=False, last_act=False):
        super().__init__()
        self.residual = residual
        self.mlps = nn.ModuleList()
        K = len(channels) - 1
        for i in range(K):
            modules = []
            in_ch = channels[i] + channels[0] if (i > 0 and self.residual) else channels[i]
            out_ch = channels[i + 1]
            modules.append(nn.Conv1d(in_ch, out_ch, kernel_size=1))
            is_last = (i == K - 1)
            if not is_last:
                if use_bn:
                    modules.append(nn.BatchNorm1d(out_ch))
                modules.append(nn.LeakyReLU(inplace=True))
            else:
                if last_bn:
                    modules.append(nn.BatchNorm1d(out_ch))
                if last_act:
                    modules.append(nn.LeakyReLU(inplace=True))
            self.mlps.append(nn.Sequential(*modules))

    def forward(self, x):
        x_curr = x
        for i, m in enumerate(self.mlps):
            if i > 0 and self.residual:
                x_curr = torch.cat([x_curr, x], dim=1)
            x_curr = m(x_curr)
        return x_curr
```

**Parameters with Typical Values**
*   `channels`: Varies by model depth [S1, unofficial].
*   `residual`: Typically `True` to facilitate gradient flow in deeper networks [G].
*   `use_bn`: Typically `True` to stabilize training [G].
*   `last_bn`, `last_act`: Configurable flags for the final layer [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Channel Mismatch**: If `residual` is `True`, the input tensor $x$ must have exactly $C_0$ channels to match the concatenation dimension [G].
*   **Sequence Length**: The kernel size 1 operates independently along the sequence dimension $L$, so no spatial mixing occurs across positions [G].
*   **Precision**: Standard float32 precision is sufficient [G].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot L \cdot \sum_{i=0}^{K-1} C_i \cdot C_{i+1})$ due to point-wise linear transformations per position [G].
*   **Memory Complexity**: $O(\sum_{i=0}^{K-1} C_i \cdot C_{i+1})$ for weights, with activation memory scaling linearly with $N$ and $L$ [G].
*   **Strengths**: Efficient per-point feature transformation and stable training via residual connections [G].
*   **Limitations**: Cannot capture local correlations across the sequence dimension $L$ due to kernel size 1 [G].
*   **When to use**: Predicting per-point volume attributes from pre-computed features [G].
*   **When not to use**: Tasks requiring spatial smoothing or cross-position feature mixing [G].

## Background
The architecture originates from the DIF-Gaussian codebase [S1, unofficial].

## Sources
[S1] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
