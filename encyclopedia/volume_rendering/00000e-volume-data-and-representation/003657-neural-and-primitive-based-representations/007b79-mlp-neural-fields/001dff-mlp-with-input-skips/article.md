# MLP with Input Skips

Also called: Skip Connection MLP

## Overview
An MLP architecture that concatenates the original input $z$ to intermediate layers specified in `input_skips`, allowing the network to access low-level features at deeper layers [S1, unofficial][S2, unofficial]. It uses skip connections similar to those in the original NeRF implementation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor $x$ of shape `[batch, num_samples, in_dim]` [S3, unofficial].
- Output: Raw density and RGB values. In the standard configuration [S3, unofficial], this is `raw_density` of shape `[batch, num_samples, 1]` and `raw_rgb` of shape `[batch, num_samples, 3]`.

**Data Structures:**
The network consists of a sequence of linear layers with ReLU activations [S1, unofficial]. The key structural element is the `input_skips` list, which contains the indices of layers that receive the concatenated input [S2, unofficial].

**Parameters:**
- `in_dim`: Dimension of the input vector [S2, unofficial].
- `hidden_dim`: Dimensionality of the hidden layers [S1, unofficial][S2, unofficial].
- `n_layers`: Total number of linear layers in the MLP [S1, unofficial][S2, unofficial].
- `input_skips`: List of integers indicating which layer indices receive the skip connection [S1, unofficial].
- `output_dim`: Dimension of the output vector [S1, unofficial].
- `skip_layer`: Interval for skip connections (e.g., 4), used in some implementations instead of an explicit list [S3, unofficial].

**Initialization:**
1. Layer 0 takes input dimension `in_dim` and outputs `hidden_dim` [S2, unofficial].
2. Layers at indices present in `input_skips` take input dimension `hidden_dim + in_dim` and output `hidden_dim` [S2, unofficial].
3. All other layers take input dimension `hidden_dim` and output `hidden_dim` [S2, unofficial].
4. Weights are typically initialized using Glorot uniform initialization [S3, unofficial].

**Algorithm:**
1. Reshape input $x$ from `[batch, num_samples, in_dim]` to `[-1, in_dim]` to process all samples as a flat batch [S3, unofficial]. Store the reshaped tensor as $z$.
2. Initialize the hidden feature map $y$ to the input $x$ [S2, unofficial].
3. Iterate through each layer $i$ from $0$ to `n_layers - 1`:
    a. If $i$ is in `input_skips` and $i > 0$: Concatenate the original input $z$ to the current feature map $y$ along the feature dimension: $y = \text{concat}(y, z)$ [S1, unofficial][S2, unofficial].
    b. Apply linear transformation and ReLU activation: $y = \text{ReLU}(W_i y + b_i)$ [S2, unofficial].
4. After the final layer, apply a final linear projection to map `hidden_dim` to the desired output dimension (e.g., 1 for density, 3 for RGB) [S3, unofficial].
5. Reshape the output back to `[batch, num_samples, output_dim]` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mlp_with_input_skips(x, layers, input_skips, output_layer, activation_fn):
    """
    x: numpy array of shape [batch, num_samples, in_dim]
    layers: list of (weight, bias) tuples for hidden layers
    input_skips: list of layer indices that receive the skip connection
    output_layer: (weight, bias) tuple for the final projection
    activation_fn: callable for activation (e.g., np.maximum(0, x) for ReLU)
    """
    batch_size, num_samples, in_dim = x.shape
    z = x.reshape(-1, in_dim)  # Step 1: Flatten to [batch*num_samples, in_dim]
    
    y = z  # Step 2: Initialize hidden state to input [S2, unofficial]
    n_layers = len(layers)
    
    for i in range(n_layers):  # Step 3: Iterate through layers
        if i in input_skips and i > 0:  # Step 3a
            y = np.concatenate([y, z], axis=-1)  # Concatenate skip input
            
        W, b = layers[i]
        # Step 3b: Linear transformation + Activation [S2, unofficial]
        # Note: W must have shape [hidden_dim, current_dim] to match concatenated y
        y = activation_fn(y @ W.T + b)
        
    W_out, b_out = output_layer
    out = y @ W_out.T + b_out  # Step 4: Final projection [S3, unofficial]
    out = out.reshape(batch_size, num_samples, -1)  # Step 5: Reshape output [S3, unofficial]
    return out
```

**Edge Cases and Pitfalls:**
- The `input_skips` list must contain valid layer indices within `[1, n_layers - 1]` to avoid shape mismatches during concatenation [G].
- Precision issues may arise if the input dimension is large relative to the hidden dimension, causing the concatenated vector to dominate the linear transformation without proper weight initialization [G].
- When using an interval-based skip (e.g., `skip_layer`), the condition typically requires `i > 0` to prevent skipping at the first layer [S3, unofficial].
- Some implementations apply the skip connection after the activation instead of before [S3, unofficial]; the pseudocode follows the definition order [S2, unofficial].

## Subtopics

### [ODENetwork (Conditioned Neural ODE)](5241-odenetwork-conditioned-neural-ode.md)
ODENetwork is a multi-layer perceptron that computes the time derivative of a latent state vector, conditioned on spatial voxel embeddings and a scalar time parameter. It builds on [MLP with Input Skips](1643-mlp-with-input-skips.md) by integrating conditional inputs directly into the network's forward pass, serving as the core integrator in continuous flow-based generative models.

### Neural Codebook Architecture
The Neural Codebook Architecture shares lower-level layers adjacent to the input for color features ($V_c$) and volume density ($V_\sigma$), learning modality-specific features through separate branches at higher levels [S4]. It uses skip connections to allow basic information from the compressed model to pass through, encouraging parameters to capture high-frequency details supplementing the compressed model [S4]. The color branch is slightly deeper (two additional layers) and wider than the density branch [S4]. The activation function used is LeakyReLU [S4].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S2] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S3] https://github.com/CPREgroup/CaSE-NeRF, fetched 2026-10-30 (unofficial)
[S4] Compact Real-Time Radiance Fields with Neural Codebook, https://doi.org/10.1109/icme55011.2023.00374, fetched 2026-10-26
