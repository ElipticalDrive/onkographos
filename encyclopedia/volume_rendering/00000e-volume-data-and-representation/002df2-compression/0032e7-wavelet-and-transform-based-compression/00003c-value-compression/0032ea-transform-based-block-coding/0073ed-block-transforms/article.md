# Block Transforms

## Overview
Block Transforms decompose a signal or volume into fixed-size, non-overlapping blocks and apply a linear transform matrix to each block independently to produce a vector of coefficients for compression [S1, unofficial]. The transform is separable, meaning it is applied as a 1-D operation sequentially along each axis [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A signal or volume $S$ of discrete samples [S1, unofficial].
*   **Output:** A vector of transform coefficients $\bar{S}$ of the same size as $S$ [S1, unofficial].

**Data Structures:**
*   **Block ($B_i$):** A 1-D vector of $M$ samples [S1, unofficial].
*   **Transform Matrix ($T_f$):** A real-valued $M \times M$ matrix [S1, unofficial].
*   **Global Transform Matrix ($H$):** A block-diagonal matrix composed of $T_f$ matrices on its diagonal [S1, unofficial].

**Steps:**
1.  **Block Partitioning:** Divide the input signal $S$ into fixed-size, non-overlapping blocks $B_i$ of $M$ samples [S1, unofficial].
    $$ B_i = [S_{M \times i}, S_{M \times i+1}, \dots, S_{M \times i+M-1}] $$
    The total signal is represented as the concatenation of these blocks:
    $$ S = [B_0, B_1, \dots, B_n] $$
2.  **Local Transform:** Apply the transform matrix $T_f$ to each block $B_i$ to obtain the transformed block $\bar{B}_i$ [S1, unofficial].
    $$ \bar{B}_i = T_f B_i $$
3.  **Coefficient Assembly:** Concatenate all transformed blocks to form the global coefficient vector $\bar{S}$ [S1, unofficial].
    $$ \bar{S} = [\bar{B}_0, \bar{B}_1, \dots, \bar{B}_n] $$
    Mathematically, this is equivalent to $\bar{S} = H S$, where $H$ is the block-diagonal matrix:
    $$ H = \begin{bmatrix} T_f & 0 & \dots \\ 0 & T_f & \dots \\ \vdots & \vdots & \ddots \end{bmatrix} $$
4.  **Quantization and Encoding:** Quantize $\bar{S}$ (if lossy) and apply entropy coding (e.g., Huffman, Arithmetic) to produce the bitstream [G].
5.  **Decoding and Reconstruction:** Decode the bitstream to recover coefficients $\hat{\bar{S}}$. Apply the inverse transform $\bar{S} = H^{-1} \hat{\bar{S}}$ (where $H^{-1}$ is block-diagonal with $T_f^{-1}$) to reconstruct the signal [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def block_transform_forward(signal, block_size, transform_matrix):
    """
    Applies a 1-D block transform. For 3D volumes, apply this function 
    sequentially along each axis as per the separable transform definition [S1, unofficial].
    """
    n_samples = len(signal)
    n_blocks = n_samples // block_size
    transformed_signal = [0] * n_samples
    
    for i in range(n_blocks):
        start_idx = i * block_size
        end_idx = start_idx + block_size
        block = signal[start_idx:end_idx]
        
        # Apply transform: B_bar = T_f * B
        transformed_block = [0] * block_size
        for r in range(block_size):
            s = 0.0
            for c in range(block_size):
                s += transform_matrix[r][c] * block[c]
            transformed_block[r] = s
            
        transformed_signal[start_idx:end_idx] = transformed_block
        
    return transformed_signal

def block_transform_inverse(transformed_signal, block_size, inverse_transform_matrix):
    """
    Applies the inverse block transform.
    """
    n_samples = len(transformed_signal)
    n_blocks = n_samples // block_size
    reconstructed_signal = [0] * n_samples
    
    for i in range(n_blocks):
        start_idx = i * block_size
        end_idx = start_idx + block_size
        transformed_block = transformed_signal[start_idx:end_idx]
        
        # Apply inverse transform: B = T_f_inv * B_bar
        block = [0] * block_size
        for r in range(block_size):
            s = 0.0
            for c in range(block_size):
                s += inverse_transform_matrix[r][c] * transformed_block[c]
            block[r] = s
            
        reconstructed_signal[start_idx:end_idx] = block
        
    return reconstructed_signal
```

**Parameters:**
*   $M$ (Block Size): Number of samples per block [S1, unofficial].
*   $T_f$: The $M \times M$ transform matrix [S1, unofficial].

**Edge Cases:**
*   Handling of signals whose length is not divisible by $M$ is not given in the sources.

## Subtopics

### Generalized Lapped Orthogonal Transform (GenLOT)
GenLOT is defined by analysis and synthesis filters $g_i(n)$ and $f_i(n)$ of size $L = M \times N$ (where $M$ is an even integer and $N$ is an integer) satisfying $g_i(n) = f_i(L - (n + 1)) \pm f_i(n)$ [S1, unofficial]. The transform is characterized by a poly-phase transfer matrix $E(z)$ factorized as $E(z) = S Q^T N^{-1} \Lambda(z) T_{N-2} \Lambda(z) \dots T_0 \Lambda(z) Q$ [S1, unofficial]. This matrix can be further factorized into $E(z) = K_{N-1}(z) K_{N-2}(z) \dots K_1(z) E_0(z)$, where $K_i(z) = \Phi_i W \Lambda(z) W$ and $E_0(z) = \begin{bmatrix} DCT_{even} \\ DCT_{odd} \end{bmatrix}$ [S1, unofficial]. The time-domain transform matrix $P_i$ is defined recursively as $P_i = \Phi_i \begin{bmatrix} 0 & 0 \\ I & 0 \\ 0 & I \end{bmatrix} \begin{bmatrix} 0 & W P_{i-1} \\ 0 & 0 \end{bmatrix}$, starting from $P_0$ as the Type 2 DCT, with $W = \frac{1}{\sqrt{2}} \begin{bmatrix} I & I \\ I & -I \end{bmatrix}$ [S1, unofficial]. GenLOT1 and GenLOT2 are special cases representing 1 and 2 overlapping blocks, effectively rendering the DCT and LOT as specific instances of GenLOT [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Data compression and redndering applied to the oil and gas industry, https://doi.org/10.70675/90ad1f5ez7aaaz4cf2zb392zb5e4634a3b8f, fetched 2026-10-26 (unofficial)
