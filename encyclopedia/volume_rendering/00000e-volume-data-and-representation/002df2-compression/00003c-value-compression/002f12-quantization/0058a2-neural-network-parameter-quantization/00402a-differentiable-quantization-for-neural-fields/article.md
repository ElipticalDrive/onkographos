# Differentiable Quantization for Neural Fields

Also called: MERF Quantization, Quantization for Memory Reduction

## Overview
Differentiable quantization reduces the memory footprint of neural radiance fields by compressing grid values to single bytes during the optimization process, ensuring consistency between the trained model and the final renderer [S1]. Unlike post-training quantization, which applies fixed rounding after convergence and causes significant quality degradation, this method integrates quantization noise into the training loop using a straight-through estimator [S1]. It sets itself apart from sibling methods like [Global Quantization](15134-global-quantization.md) by operating directly on the spatial grid values rather than network weights, and from [Learned Bitwidth Quantization (LBQ)](16775-learned-bitwidth-quantization-lbq.md) by using fixed 8-bit precision rather than learnable bitwidths [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Continuous grid values $\tilde{\mathbf{t}}$ (densities, colors, features) from the neural field representation [S1].
*   **Output:** Quantized grid values $\tilde{\mathbf{t}}'$ stored as single bytes (uint8) but treated as continuous floats for gradient computation [S1].

**Data Structures:**
*   Grid values are stored as 8-bit unsigned integers (uint8) in memory [S1].
*   During computation, these are cast back to floating-point precision [S1].

**Parameters:**
*   $m$: Scaling factor for affine mapping.
    *   $m = 14$ for densities (computed using exponential nonlinearity) [S1].
    *   $m = 7$ for diffuse colors and features [S1].
*   $B = 2^8 - 1 = 255$: Number of quantization levels [S1].

**Steps:**
1.  **Sigmoid Mapping:** Map the raw grid value $\tilde{\mathbf{t}}$ to the range $[0, 1]$ using a sigmoid function $\sigma(\cdot)$ [S1].
2.  **Quantization:** Apply the quantization function $q(x)$ to map the value to one of 256 discrete levels [S1].
3.  **Affine Mapping:** Scale the quantized value to the range $[-m, m]$ [S1].
4.  **Gradient Flow:** Use the straight-through estimator (STE) to allow gradients to pass through the non-differentiable quantization step [S1].

**Formula:**
The quantized value $\tilde{\mathbf{t}}'$ is computed as:
$$ \tilde{\mathbf{t}}' = 2m \cdot q(\sigma(\tilde{\mathbf{t}})) - m $$

The quantization function $q(x)$ is defined as:
$$ q(x) = x + \mathcal{V}\left(\frac{\lfloor (2^8 - 1)x + 1/2 \rfloor}{2^8 - 1} - x\right) $$
where $\mathcal{V}(\cdot)$ is the straight-through estimator operator, which returns the input value during the backward pass but returns the quantized value during the forward pass [S1]. Specifically, the term inside $\mathcal{V}$ represents the difference between the quantized value and the original value; $\mathcal{V}$ effectively stops the gradient for this difference, allowing the gradient to flow directly from $x$ to the output [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def differentiable_quantize(t, m):
    """
    Quantizes grid values to single bytes during optimization.
    
    Args:
        t: Tensor of raw grid values (float).
        m: Scaling factor (14 for density, 7 for color/features).
        
    Returns:
        Quantized tensor values (float) for gradient computation.
    """
    # Step 1: Sigmoid mapping to [0, 1]
    x = torch.sigmoid(t)
    
    # Step 2: Quantization to 256 levels
    # floor((255 * x) + 0.5) gives the integer index 0..255
    # Divide by 255 to get the quantized float value in [0, 1]
    quantized_x = torch.floor((255 * x) + 0.5) / 255.0
    
    # Step 3: Straight-Through Estimator
    # Forward pass: use quantized_x
    # Backward pass: use x (stop gradient on the difference)
    # q(x) = x + STE(quantized_x - x)
    # STE(quantized_x - x) returns 0 for gradients, so gradient flows through x
    q_x = x + (quantized_x - x).detach()
    
    # Step 4: Affine mapping to [-m, m]
    # t' = 2 * m * q(x) - m
    t_prime = 2 * m * q_x - m
    
    return t_prime
```

**Edge Cases and Pitfalls:**
*   **Post-Training Quantization:** Simply quantizing grid values after training creates a mismatch between the optimized model and the rendering model, leading to a drop in rendering quality [S1].
*   **Nonlinearity Application:** The non-linearities (e.g., exponential for density) are applied *after* linear interpolation and summation of the quantized values, not before [S1].
*   **Occupied Regions:** Content is only baked in regions considered occupied by the proposal MLP during training to avoid introducing mismatches in empty space [S1].

## Subtopics

### [Quantization-Aware Fine-Tuning](11387-quantization-aware-fine-tuning.md)
Quantization-Aware Fine-Tuning (QAT) is a post-clustering optimization step designed to recover visual quality lost during the initial compression of neural scene representations. It addresses the information loss inherent in vector quantization or clustering by re-optimizing scene parameters under the constraint of reduced bit-rates. It sets itself apart from its sibling [Learned Bitwidth Quantization (LBQ)](16775-learned-bitwidth-quantization-lbq.md) by using fixed precision schemes (e.g., 8-bit or 16-bit) with learned centroids or min-max ranges, rather than learning the bitwidth itself. Choose it when fixed precision is preferred over adaptive bitwidths and reconstruction error must be minimized under strict bit-rate constraints.

### [Learned Bitwidth Quantization (LBQ)](16775-learned-bitwidth-quantization-lbq.md)
Learned Bitwidth Quantization (LBQ) is a differentiable quantization framework for neural radiance fields that treats integer bitwidth as a continuous, learnable variable ("soft bitwidth") rather than a fixed hyperparameter. It solves the accuracy-efficiency trade-off by automatically aligning model complexity with scene intricacy, eliminating the need for trial-and-error bitwidth selection required by traditional Quantization-Aware Training (QAT). It sets itself apart from fixed-bitwidth QAT methods by allowing bitwidth to adapt per-component during training via gradient descent. Choose it when scene complexity varies significantly and automatic precision allocation is desired.

## Operating characteristics
*   **Memory Reduction:** Reduces grid memory consumption by storing each dimension at every location as a single byte [S1].
*   **Performance:** Enables real-time view synthesis in unbounded scenes by reducing memory bandwidth requirements [S1].
*   **Quality:** Maintains high rendering quality when integrated during optimization, avoiding the quality drops associated with post-training quantization [S1].
*   **Limitations:** Requires careful tuning of the scaling factor $m$ for different attribute types (density vs. color) [S1].

## Background
This method was introduced in the MERF (Memory-Efficient Radiance Fields) paper, which focuses on real-time view synthesis in unbounded scenes [S1]. The approach addresses the high memory consumption of neural radiance fields by quantizing grid values to single bytes during the optimization process, ensuring consistency between training and rendering [S1].

## Sources
[S1] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
