# Tucker Thresholding

Also called: Core Tensor Thresholding, tthresh

## Overview
Tucker Thresholding is a post-processing compression technique for Tucker-decomposed data that achieves compression by zeroing out small-magnitude core tensor elements, followed by run-length and entropy encoding [S2, unofficial]. It is distinguished from its sibling [Truncated Tensor Decomposition](7540-truncated-tensor-decomposition.md) by operating on the values within the core rather than reducing the core's dimensions, and from [Adaptive Rank Selection via Binary Search](9822-adaptive-rank-selection-via-binary-search.md) by requiring explicit decompression for access or rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A Tucker-decomposed volume represented by a core tensor $\mathcal{G} \in \mathbb{R}^{R_1 \times R_2 \times \dots \times R_N}$ and factor matrices $U^{(n)} \in \mathbb{R}^{I_n \times R_n}$ for $n=1 \dots N$ [S2, unofficial][G].
*   **Output:** A compressed bitstream containing the thresholded core tensor (encoded via run-length and entropy coding) and the factor matrices [S2, unofficial].

**Data Structures:**
The core tensor $\mathcal{G}$ is stored as a dense array of size $R_1 \times R_2 \times \dots \times R_N$ before thresholding [S2, unofficial]. After thresholding, it becomes sparse. The factor matrices $U^{(n)}$ are stored in standard dense format [G].

**Parameters:**
*   **Threshold ($\tau$):** A scalar value determining which elements are considered negligible. The sources do not specify the exact selection criterion for $\tau$ (e.g., fixed value, percentile, or error-bound optimization) [S2, unofficial].

**Steps:**
1.  **Quantization:** The core tensor elements are quantized. Coefficients are roughly logarithmic, and logarithmic quantization works best, typically using 8 bits plus 1 sign bit [S2, unofficial].
2.  **Thresholding:** Iterate through all elements $g_{i_1, i_2, \dots, i_N}$ of the core tensor $\mathcal{G}$. If $|g_{i_1, i_2, \dots, i_N}| < \tau$, set the element to zero [S2, unofficial].
3.  **Encoding:** Apply run-length encoding to the sequence of zeroed and non-zero elements, followed by entropy encoding to compress the run-length codes and quantized values [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import itertools
from collections import Counter

def tucker_thresholding(core_tensor, factor_matrices, threshold):
    """
    Compresses a Tucker-decomposed volume by thresholding the core tensor.
    
    Args:
        core_tensor: N-D array of shape (R1, R2, ..., RN).
        factor_matrices: List of N arrays U^(n) of shape (In, Rn).
        threshold: Float scalar. Elements with absolute value below this are zeroed.
        
    Returns:
        encoded_stream: List of integer codes representing the compressed core.
        factor_matrices: The original factor matrices (unchanged).
    """
    # Step 1: Quantization (logarithmic quantization recommended) [G]
    # Step 2: Thresholding
    mask = abs(core_tensor) < threshold
    core_tensor[mask] = 0.0
    
    # Step 3: Encoding
    flat_core = core_tensor.flatten()
    
    # Run-length encoding [G]
    rle_pairs = []
    for value, group in itertools.groupby(flat_core):
        rle_pairs.append((value, len(list(group))))
        
    # Entropy encoding (frequency-based code assignment) [G]
    freq = Counter(rle_pairs)
    codebook = {sym: i for i, sym in enumerate(freq)}
    encoded_stream = [codebook[sym] for sym in rle_pairs]
    
    return encoded_stream, factor_matrices
```

**Edge Cases and Pitfalls:**
*   **Explicit Decompression:** Accessing or rendering the data requires explicit decompression, which impacts interactive performance [S1].
*   **Precision:** Logarithmic quantization is recommended to handle the wide dynamic range of coefficients, which are roughly logarithmic in distribution [S2, unofficial].

## Subtopics

### Tucker Truncation
Reduces the ranks of the core tensor and factor matrices during visualization to achieve interactive level-of-detail [S2, unofficial]. It is distinguished by operating on tensor dimensions rather than values, making it very fast to apply compared to value-based thresholding [S2, unofficial]. Choose it when interactive rendering speed is prioritized over maximum compression ratio. See [Truncated Tensor Decomposition](7540-truncated-tensor-decomposition.md) [G].

### Adaptive Rank Selection via Binary Search
Uses binary search to find optimal ranks for interactive rendering [G]. It is distinguished by its automated rank-finding mechanism rather than manual or threshold-based selection [G]. Choose it when interactive frame rates require dynamic rank adjustment without manual tuning. See [Adaptive Rank Selection via Binary Search](9822-adaptive-rank-selection-via-binary-search.md) [G].

### Rank-Residual Learning
A method involving learning residuals for rank reduction [G]. It is distinguished by using neural networks to model compression residuals rather than direct thresholding or truncation [G]. Choose it when data has complex, non-linear structures that benefit from learned representations. See [Rank-Residual Learning](13305-rank-residual-learning.md) [G].

### Tensor Rank Reduction
General techniques for reducing tensor ranks [G]. It is distinguished by encompassing a broad category of dimensionality reduction methods rather than a specific algorithm [G]. Choose it as a foundational step before applying specific compression techniques like thresholding or truncation. See [Tensor Rank Reduction](15445-tensor-rank-reduction.md) [G].

## Operating characteristics
*   **Compression Ratio:** Performs much better in terms of compression ratio compared to neural network-based methods like neurcomp [S1].
*   **Relative Error:** Generally achieves lower relative error compared to wavelet transforms (DCT, Haar, Daubechies, Coiflets, Biorthogonal) at equivalent compression factors on datasets like Bonsai, Foot, Skull, and Wood [S2, unofficial].
*   **Performance:** Takes significantly longer to compress datasets compared to other methods [S1].
*   **Hardware:** Benchmarks were performed on a dual Intel Xeon E5-2699 (88-core) server with 256GB main memory [S1].
*   **Strengths:** High compression ratio and low relative error for suitable data distributions.
*   **Limitations:** Slow compression time and the need for explicit decompression for access/rendering [S1].

## Background
Tucker Thresholding is part of the broader field of tensor approximation for volume data compression [S2, unofficial]. It was compared against neural network-based compression methods (like neurcomp) and wavelet transforms in studies involving datasets such as PigHeart, 10atmHR, Bonsai, Foot, and Skull [S1][S2, unofficial]. The technique leverages the sparsity induced in the core tensor of a Tucker decomposition to enable efficient entropy coding [S2, unofficial].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S2] PDF Analysis of Tensor Approximation for Compression-Domain Volume ..., https://www.ifi.uzh.ch/vmml/publications/analysistensorapproximationtalk/tensorapproximation.pdf, fetched 2026-10-29 (unofficial)
