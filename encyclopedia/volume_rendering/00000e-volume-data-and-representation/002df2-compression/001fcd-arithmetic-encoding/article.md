# Arithmetic Encoding
Also called: Arithmetic Coding

## Overview
Arithmetic Encoding is a lossless entropy coding method used to compress sequences of symbols into a binary bitstream by narrowing a probability interval based on context-adaptive models [S1, unofficial][S2, unofficial]. In volume rendering and 3D Gaussian Splatting pipelines, it encodes transformed or quantized attributes (such as Gaussian colors, geometric features, and masks) into a compact representation [S2, unofficial]. It operates as a core entropy coding stage within hybrid compression pipelines that combine transforms, quantization, and context modeling [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of quantized or transformed symbols (e.g., latent attributes $\hat{y}, \hat{z}$ or binary masks $m$) and a context model that estimates the probability $P(s_i)$ for each symbol [S2, unofficial].
*   **Output:** A binary bitstream representing the encoded interval [S1, unofficial][S2, unofficial].

**Data Structures:**
The encoder maintains a current probability interval $[L, H)$, initially $[0, 1)$, and a pending bit buffer to handle underflow conditions [G].

**Steps:**
1.  **Initialization:** Set $L = 0.0$, $H = 1.0$ [G]. Initialize an empty output bitstream and set `pending_bit` to `None` [G].
2.  **Symbol Processing:** For each symbol $s_i$ in the input sequence:
    a. Query the context model to obtain the cumulative probability $P_{cum}(s_i)$ and the symbol probability $P(s_i)$ [G].
    b. Calculate the interval width: $W = H - L$ [G].
    c. Update the interval boundaries:
       $$L_{new} = L + W \times P_{cum}(s_i)$$
       $$H_{new} = L + W \times (P_{cum}(s_i) + P(s_i))$$
    d. Set $L = L_{new}$, $H = H_{new}$.
    e. **Renormalization:** While the interval $[L, H)$ is entirely within $[0, 0.5)$ or $[0.5, 1)$, or within $[0.25, 0.75)$:
       i. If $H \le 0.5$: Output bit `0`. If `pending_bit` is not `None`, output `1 - pending_bit` and reset `pending_bit` to `None` [G]. Update $L = 2L$, $H = 2H$ [G].
       ii. If $L \ge 0.5$: Output bit `1`. If `pending_bit` is not `None`, output `pending_bit` and reset `pending_bit` to `None` [G]. Update $L = 2(L - 0.5)$, $H = 2(H - 0.5)$ [G].
       iii. If $L \ge 0.25$ and $H \le 0.75$: Output `1 - pending_bit` (if `pending_bit` is `None`, output `0`) [G]. Set `pending_bit` to `1 - pending_bit` (or `1` if `None`) [G]. Update $L = 2(L - 0.25)$, $H = 2(H - 0.25)$ [G].
3.  **Finalization:** Output the minimum number of bits required to distinguish the final interval $[L, H)$ from its neighbors, typically by outputting the binary representation of $L$ truncated to the precision where $L$ and $H$ differ [G].

**Parameters:**
*   **Context Model:** Determines $P(s_i)$ using spatial, inter-band, or hyperprior dependencies [S1, unofficial][S2, unofficial].
*   **Precision:** Fixed-point arithmetic is used in practice to avoid floating-point precision loss [G].

**Edge Cases and Pitfalls:**
*   **Underflow:** The case where $L \ge 0.25$ and $H \le 0.75$ requires buffering a bit and waiting for the interval to expand before outputting [G].
*   **Probability Zero:** Symbols with zero probability must be handled to avoid interval collapse [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def arithmetic_encode(symbols, context_model):
    """
    Encodes a sequence of symbols using arithmetic coding.
    
    Args:
        symbols: List of symbols to encode.
        context_model: Function that takes a symbol and context, returns (cumulative_prob, prob).
        
    Returns:
        List of bits (0 or 1) representing the encoded stream.
    """
    low = 0.0
    high = 1.0
    output_bits = []
    pending_bit = None
    
    for symbol in symbols:
        # Get probability range for the current symbol [G]
        cum_prob, prob = context_model(symbol)
        
        # Calculate interval width [G]
        range_val = high - low
        
        # Update interval
        new_low = low + range_val * cum_prob
        new_high = low + range_val * (cum_prob + prob)
        
        low = new_low
        high = new_high
        
        # Renormalization [G]
        while True:
            if high <= 0.5:
                output_bits.append(0)
                if pending_bit is not None:
                    output_bits.append(1 - pending_bit)
                    pending_bit = None
                low *= 2
                high *= 2
            elif low >= 0.5:
                output_bits.append(1)
                if pending_bit is not None:
                    output_bits.append(pending_bit)
                    pending_bit = None
                low = (low - 0.5) * 2
                high = (high - 0.5) * 2
            elif low >= 0.25 and high <= 0.75:
                # Underflow handling [G]
                out_bit = 1 - pending_bit if pending_bit is not None else 0
                output_bits.append(out_bit)
                pending_bit = 1 - out_bit
                low = (low - 0.25) * 2
                high = (high - 0.25) * 2
            else:
                break
                
    # Finalization [G]
    while True:
        if high <= 0.5:
            output_bits.append(0)
            if pending_bit is not None:
                output_bits.append(1 - pending_bit)
                pending_bit = None
            low *= 2
            high *= 2
        elif low >= 0.5:
            output_bits.append(1)
            if pending_bit is not None:
                output_bits.append(pending_bit)
                pending_bit = None
            low = (low - 0.5) * 2
            high = (high - 0.5) * 2
        elif low >= 0.25 and high <= 0.75:
            out_bit = 1 - pending_bit if pending_bit is not None else 0
            output_bits.append(out_bit)
            pending_bit = 1 - out_bit
            low = (low - 0.25) * 2
            high = (high - 0.25) * 2
        else:
            break
            
    return output_bits
```

## Subtopics

### GPCC and Arithmetic Compression Pipeline
GPCC handles lossless compression of Gaussian coordinates $\mu_g$, while Arithmetic Encoding compresses other attributes ($f_{col}, f_{geo}$, mask) [S2, unofficial]. GPCC dominates encoding time (~46-60% of total), while Arithmetic Coding remains efficient [S2, unofficial]. During decoding, the arithmetic decoder's index search raises complexity over encoding, but GPCC decoding is faster than encoding because it skips rate-distortion search, resulting in overall decoding being faster than encoding [S2, unofficial]. Original parameters are 32 bits per parameter (float32) [S2, unofficial].

### Encoding Process
In neural compression pipelines for 3D Gaussian Splatting, attributes $f_{geo}$ and $f_{col}$ are encoded using Arithmetic Encoding in the latent space ($\hat{y}, \hat{z}$) given probabilities estimated by context models [S2, unofficial]. Masks $m$ are encoded using Arithmetic Encoding based on the occurrence frequency of 1 [S2, unofficial]. Coordinates $\mu_g$ are 16-bit quantized and encoded losslessly via GPCC [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Encoding is generally linear in the number of symbols, but context model updates and probability estimation add overhead [G]. On the DL3DV-GS dataset, total encoding time ranges from 15.86s to 20.47s depending on the regularization parameter $\lambda$, with GPCC consuming 46-60% of encoding time and arithmetic coding components consuming the remainder [S2, unofficial].
*   **Memory Complexity:** Low, as it processes symbols sequentially, though context models may require storing historical data [G].
*   **Performance:** Compression ratio is calculated as 32 divided by the bits per parameter after encoding, reflecting the original float32 storage size [S2, unofficial].
*   **Strengths:** Efficiently encodes attributes in latent spaces given accurate probability estimates; handles arbitrary probability distributions [S2, unofficial].
*   **Limitations:** Arithmetic decoding index search raises complexity over encoding for the arithmetic-coded components [S2, unofficial].
*   **When to Use:** When accurate context models are available for latent attributes or masks in neural compression pipelines [S2, unofficial].
*   **When Not to Use:** When GPCC is more suitable for lossless coordinate compression, or when rate-distortion search overhead is prohibitive [S2, unofficial].

## Background
Arithmetic Coding was introduced by Witten, Neal, and Cleary in 1987 [S2, unofficial]. It has been widely adopted in various compression standards due to its efficiency [S2, unofficial]. In volume rendering and 3D Gaussian Splatting, it is used in conjunction with transforms, quantization, and context models to compress volumetric data and Gaussian attributes [S1, unofficial][S2, unofficial].

## Sources
[S1] ECoNGS: Efficient Compressive Neural Gaussian Splats for Volume Visualization, https://doi.org/10.48550/arxiv.2607.18466, fetched 2026-10-26 (unofficial)
[S2] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
