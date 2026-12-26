# Entropy Coding from Learned Distribution

Also called: Distribution-based Entropy Coding, Learned Entropy Coding

## Overview
Entropy Coding from Learned Distribution is a post-training compression technique that applies entropy coding to attributes constrained by an entropy penalty during the training phase of a learned representation [S1]. It solves the problem of efficiently encoding quantized symbols by using a probability distribution learned during training, rather than estimating frequencies from the raw data or using static models [S1]. It differs from [Table-Lookup Encoding/Decoding](17548-table-lookup-encoding-decoding.md) by deriving probabilities from a neural model's output rather than a precomputed histogram, and from [Entropy-Based Compression Estimation](15737-entropy-based-compression-estimation.md) by performing actual bitstream generation rather than just rate estimation [S1].

## How it works
**Inputs:**
1. A trained model with an entropy constraint module active during simulation [S1].
2. Quantized attribute values (symbols) to be encoded [S1].
3. The learned probability distribution for each constrained attribute [S1].
4. Quantization steps (scale factors) used during quantization [S1].

**Outputs:**
1. A compressed bitstream representing the quantized attributes [S1].

**Data Structures:**
*   **Learned Probability Distribution:** A mapping from each possible quantized symbol value $s$ to its probability $P(s)$ [S1].
*   **Quantized Values:** A sequence of integers representing the discretized attribute values [S1].

**Steps:**
1.  **Training with Entropy Constraint:** During the training phase, enable an entropy constraint module in the compression simulation [S1]. This module penalizes the rate, forcing the network to learn a probability distribution for each constrained attribute [S1]. The distribution is learned regardless of the specific entropy model architecture used [S1].
2.  **Quantization:** Quantize the attribute values using the learned quantization steps [S1]. Let $x$ be the continuous value and $q$ be the quantized symbol:
    $$ q = \text{round}\left(\frac{x}{\text{step}}\right) $$
    [S1]
3.  **Probability Determination:** For each quantized symbol $q$, determine its probability $P(q)$ using the learned distribution obtained in Step 1 [S1].
4.  **Entropy Coding:** Perform entropy coding using the determined probabilities $P(q)$ for each symbol $q$ [S1]. This maps the symbols to a bitstream with length proportional to $-\log_2 P(q)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def entropy_coding_from_learned_distribution(quantized_symbols, learned_probs):
    """
    Compress quantized symbols using a learned probability distribution.
    Uses a standard arithmetic coding implementation for self-containment.
    The sources specify ANS via the Constriction library [S1].
    """
    # Arithmetic coding state
    low = 0
    high = (1 << 32) - 1
    output_bits = []
    
    for symbol in quantized_symbols:
        prob = learned_probs[symbol]
        # Map probability to integer range [0, 2^32)
        range_size = high - low + 1
        count = int(prob * range_size)
        high = low + count - 1
        
        # Renormalization loop
        while True:
            if high < (1 << 31):
                output_bits.append(0)
                output_bits.append(1)
                low = (low << 1) | 1
                high = (high << 1) | 1
            elif low >= (1 << 31):
                output_bits.append(1)
                output_bits.append(0)
                low = ((low - (1 << 31)) << 1)
                high = ((high - (1 << 31)) << 1) | 1
            else:
                break
            high += 1
            
    # Flush remaining bits
    output_bits.append(1)
    output_bits.append(0)
    output_bits.append(1)
    
    return output_bits
```

**Parameters:**
*   **Entropy Constraint:** A training-time module that constrains the rate [S1]. It enables the learning of the probability distribution [S1].
*   **Quantization Steps:** The scale factors used to discretize the attributes [S1].

**Edge Cases and Pitfalls:**
*   **Attributes without Entropy Constraint:** If an attribute did not have an entropy constraint applied during training, this method is not used [S1]. Instead, image coding is used for such attributes [S1].
*   **Probability Zero:** Not given in the sources. [G] Implementations typically clamp probabilities to a minimum value (e.g., $2^{-32}$) to prevent coding failure.

## Subtopics

### ANS Entropy Coding
ANS (Asymmetric Numeral Systems) is an entropy coding method used to compress quantized values based on learned probability distributions [S1]. It is integrated via the Constriction library [S1]. Given the learned probability distribution for each constrained attribute, quantized values, and steps, ANS determines the probability of each quantized value (symbol) and performs entropy coding [S1]. ANS is widely used in learning-based image compression for its computational efficiency and ease of use [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the entropy coder implementation [G]. ANS is generally $O(1)$ per symbol with low constant factors [G].
*   **Memory Complexity:** Requires storing the learned probability distribution [G]. Not given in the sources regarding model size variations.
*   **Performance:** Provides high compression efficiency when the learned distribution accurately matches the true distribution of the quantized symbols [S1].
*   **Strengths:** Adapts to the data distribution learned during training, leading to better compression than static models [S1].
*   **Limitations:** Requires training with an entropy constraint; not applicable to attributes without such constraints [S1].
*   **When to Use:** When compressing attributes of learned representations (e.g., Gaussian Splatting) where the distribution is non-uniform and can be modeled by a neural network [S1].
*   **When Not to Use:** For attributes without an entropy constraint during training; use image coding instead [S1].

## Background
This method is part of the post-training compression pipeline for learned volumetric representations, specifically Gaussian Splatting [S1]. It was introduced in the context of GSCodec Studio, a modular framework for Gaussian Splat compression [S1]. The approach builds on the idea of using neural networks to model the entropy of data, a technique common in learned image compression [S1]. The integration of ANS via the Constriction library provides a practical implementation for this theoretical framework [S1].

## Sources
[S1] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
