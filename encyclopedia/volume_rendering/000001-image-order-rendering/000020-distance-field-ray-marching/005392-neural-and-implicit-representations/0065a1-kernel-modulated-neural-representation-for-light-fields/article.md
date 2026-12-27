# Kernel-Modulated Neural Representation for Light Fields

Also called: Descriptor and Modulator Network, Implicit Convolutional Network for Light Fields

## Overview
Kernel-Modulated Neural Representation (KMNR) is a compact implicit neural representation for light fields that avoids parameter explosion at high angular resolutions by decomposing network kernels into shared descriptors and view-specific modulators [S1]. Unlike standard Implicit Neural Representations (INRs) that map spatial coordinates to color, KMNR maps uniform noise to Single Aperture Images (SAIs) conditioned on angular coordinates, enabling efficient compression and view synthesis [S1]. It distinguishes itself from sibling methods like [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md) by explicitly modeling angular dependencies through switchable convolutional kernels rather than geometric primitives or explicit coordinate encoding [S1].

## How it works

### Inputs and Outputs
*   **Input:** A uniform noise tensor $\epsilon$ (matching the spatial dimensions of the target SAI) and angular coordinates $(u, v)$ indexing the desired view in the light field [S1].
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
*   $K^d_i$ and $K^{m}_{u,v}$: Size $k \times k \times C_{in} \times C_{out}$ (where $k=3$ for L1-L5) [S1].
*   $K^{m}_{u}$ and $K^{m}_{v}$: Size $k \times k \times C_{in} \times (C_{out}/2)$ [S1].
*   $K_i$: Size $k \times k \times C_{in} \times (2C_{out})$ after concatenating descriptor and modulator kernels in the last dimension [S1].
*   $b_i$: Size $2C_{out}$ after adding descriptor and modulator biases [S1].
*   $C_{in}, C_{out}$: Input and output channels for the layer [S1].

### Formulas
*   **Reconstruction Objective:** $\Theta^* = \arg \min_\Theta E(H_\Theta(\epsilon), I_{u,v}), \forall I_{u,v} \in L$, where $H_\Theta(\cdot)$ is the rendering function, $\Theta = \{K_i, b_i\}$ are kernel weights and biases, $\epsilon$ is uniform noise input, $I_{u,v}$ is the target SAI, and $E(\cdot)$ is the Mean Square Error (MSE) loss [S1].
*   **Kernel Assembly:** $K_i = K^d_i \oplus K^{m}_{u,v}$ and $b_i = b^{m}_{u,v}$, where $\oplus$ is concatenation in the last dimension [S1].
*   **Directional Split:** $K^{m}_{u,v} = K^{m}_{u} \oplus K^{m}_{v}$ and $b^{m}_{u,v} = b^{m}_{u} + b^{m}_{v}$ [S1].

### Parameters
*   **Total Parameter Count ($N$):**
    $$ N \approx l k^2 C_{in} \left[ \frac{1}{2} (U + V) C_{out} + C_{out} \right] $$
    Where:
    *   $l$: Number of modulated layers (5 out of 6 total layers) [S1].
    *   $k$: Kernel size (3) [S1].
    *   $C_{in}$: Input channels [S1].
    *   $C_{out}$: Output channels per modulator subset [S1].
    *   $U, V$: Angular resolutions (number of views in horizontal and vertical directions) [S1].
    *   Note: The modulator parameters scale with $\frac{1}{2}(U+V)$ instead of $UV$ [S1].

### Numbered Steps
1.  Randomly select an SAI $I_{u,v}$ from the light field along with its angular coordinates $(u, v)$ to form a triplet $(u, v, I_{u,v})$ [S1].
2.  Integrate modulators $(K^{m}_{u}, K^{m}_{v}, b^{m}_{u}, b^{m}_{v})$ indexed by $(u, v)$ into the network [S1].
3.  Feed uniform noise $\epsilon$ into the network [S1].
4.  Render predicted SAI $\hat{I}_{u,v}$ [S1].
5.  Compute MSE loss between $\hat{I}_{u,v}$ and ground truth $I_{u,v}$ [S1].
6.  Update weights via backpropagation [S1].
7.  Repeat with a new random SAI [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def concat_last_dim(a, b):
    return [[[a[i][j][k] for k in range(len(a[0][0]))] + [b[i][j][k] for k in range(len(b[0][0]))] for j in range(len(a[0]))] for i in range(len(a))]

def add_vectors(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def conv2d(x, weight, bias, stride, padding, dilation):
    out_h = len(x) + 2 * padding - (len(weight) - 1) * dilation - 1
    out_w = len(x[0]) + 2 * padding - (len(weight[0]) - 1) * dilation - 1
    out = [[[0.0 for _ in range(len(x[0]))] for _ in range(len(x))] for _ in range(len(weight[2]))]
    for c_out in range(len(weight[2])):
        for i in range(out_h):
            for j in range(out_w):
                val = bias[c_out]
                for c_in in range(len(weight[0])):
                    for ki in range(len(weight)):
                        for kj in range(len(weight[0])):
                            xi = i + ki * dilation - padding
                            xj = j + kj * dilation - padding
                            if 0 <= xi < len(x) and 0 <= xj < len(x[0]):
                                val += weight[ki][kj][c_in][c_out] * x[xi][xj][c_in]
                out[i][j][c_out] = val
    return out

def batch_norm(x):
    mean = sum(sum(sum(x[i][j][c] for j in range(len(x[0]))) for i in range(len(x))) for c in range(len(x[0][0]))) / (len(x) * len(x[0]) * len(x[0][0]))
    var = sum(sum(sum((x[i][j][c] - mean)**2 for j in range(len(x[0]))) for i in range(len(x))) for c in range(len(x[0][0]))) / (len(x) * len(x[0]) * len(x[0][0]))
    std = math.sqrt(var) + 1e-5
    return [[[(x[i][j][c] - mean) / std for c in range(len(x[0][0]))] for j in range(len(x[0]))] for i in range(len(x))]

def gelu(x):
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def bicubic_upsample(x, scale):
    out_h, out_w = len(x) * scale, len(x[0]) * scale
    out = [[[0.0 for _ in range(len(x[0][0]))] for _ in range(out_w)] for _ in range(out_h)]
    for i in range(out_h):
        for j in range(out_w):
            src_i, src_j = i / scale, j / scale
            for c in range(len(x[0][0])):
                out[i][j][c] = x[int(src_i)][int(src_j)][c]
    return out

def mean_squared_error(pred, target):
    return sum(sum(sum((pred[i][j][c] - target[i][j][c])**2 for c in range(len(pred[0][0]))) for j in range(len(pred[0]))) for i in range(len(pred))) / (len(pred) * len(pred[0]) * len(pred[0][0]))

def update_weights(loss):
    pass  # Standard gradient descent step; implementation depends on optimizer [G]

def train_step(epsilon, u_idx, v_idx, desc_kernels, desc_biases, mod_kernels_u, mod_biases_u, mod_kernels_v, mod_biases_v, decoder_weight, decoder_bias, ground_truth):
    mod_k_u = mod_kernels_u[u_idx]
    mod_b_u = mod_biases_u[u_idx]
    mod_k_v = mod_kernels_v[v_idx]
    mod_b_v = mod_biases_v[v_idx]
    
    mod_k = concat_last_dim(mod_k_u, mod_k_v)
    mod_b = add_vectors(mod_b_u, mod_b_v)
    
    x = epsilon
    for i in range(5):
        k_d = desc_kernels[i]
        b_d = desc_biases[i]
        
        k_i = concat_last_dim(k_d, mod_k)
        b_i = mod_b  # Per source: b_i = b^{m}_{u,v}
        
        dilation = 2 if i < 4 else 1
        x = conv2d(x, k_i, b_i, stride=1, padding=1, dilation=dilation)
        x = batch_norm(x)
        x = gelu(x)
        if i < 4:
            x = bicubic_upsample(x, scale=2)
            
    x = conv2d(x, decoder_weight, decoder_bias, stride=1, padding=0)
    x = sigmoid(x)
    
    loss = mean_squared_error(x, ground_truth)
    update_weights(loss)
    
    return x, loss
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
