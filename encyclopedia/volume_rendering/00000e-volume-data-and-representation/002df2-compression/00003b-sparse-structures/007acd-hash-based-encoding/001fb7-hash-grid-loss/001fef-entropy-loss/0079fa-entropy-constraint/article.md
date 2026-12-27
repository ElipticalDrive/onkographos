# Entropy Constraint

Also called: Training-time entropy constraint

## Overview
The entropy constraint is a training-time regularization technique that constrains the parameter distributions of Gaussian Splat attributes to lower entropy, thereby improving post-training compression performance [S1]. It differs from sibling methods like [Gaussian Probability Modeling](2122-gaussian-probability-modeling.md) by actively shaping the statistical properties of the learned parameters during optimization, rather than merely estimating probabilities for an existing distribution [S1]. Unlike the [Entropy Model for Rate Estimation](11663-entropy-model-for-rate-estimation.md), which focuses on the computational estimation of bit costs, the entropy constraint modifies the underlying data representation to be inherently more compressible [S1].

## How it works
The method integrates a probability estimator into the training objective to jointly optimize rate and distortion [S1]. It operates by smoothing attribute maps (e.g., quaternions) to reduce high-frequency components, making them easier for 2D image codecs to compress [S1].

**Inputs and Outputs:**
*   **Input:** Gaussian Splat parameters (mean, scale, quaternion, opacity, spherical harmonics coefficients).
*   **Output:** Compressed bitstream (via post-training compression) and optimized parameters with lower entropy.

**Data Structures:**
The method relies on a probability estimator $F$ that takes attribute values as input and outputs the cumulative probability density (CDF) [S1]. Two primary estimator architectures are used:
1.  **Factorized Density Model:** A shallow Multi-Layer Perceptron (MLP) that learns a non-parametric distribution shared across all points for a specific channel [S1].
2.  **Per-point Gaussian Model:** A hash grid context combined with a shallow MLP that predicts per-point mean and standard deviation [S1].

**Steps:**
1.  **Attribute Selection:** Identify attributes subject to entropy constraints, typically scale, quaternion, and 0-order SH coefficients [S1].
2.  **Probability Estimation:** For a quantized attribute value $\tilde{v}_i$, calculate the probability $P(\tilde{v}_i)$ using the CDF $F$ of the chosen estimator:
    $$ P(\tilde{v}_i) = F(\tilde{v}_i + Q_s/2) - F(\tilde{v}_i - Q_s/2) $$
    where $Q_s$ is the quantization step size [S1].
3.  **Loss Calculation:** Compute the entropy loss $\mathcal{L}_{\text{entropy}}$ over $n$ samples:
    $$ \mathcal{L}_{\text{entropy}} = -\frac{1}{n} \sum_{i=1}^n \log[P(\tilde{v}_i)] $$
    [S1]
4.  **Optimization:** Minimize the combined rate-distortion loss during training. This drives the parameters to converge to a compact distribution [S1].
5.  **Post-Training Compression:** Apply standard compression codecs (e.g., image codecs for 2D maps) to the trained parameters [S1].

**Parameters:**
*   **Quantization Step ($Q_s$):** Not given in the sources.
*   **Model Type:** Factorized density model is preferred for storage savings [S1].

**Edge Cases and Pitfalls:**
*   **Distribution Compactness:** Without the entropy constraint, parameter distributions are less compact, leading to higher entropy and worse compression [S1].
*   **Bidirectional Influence:** In per-point models, the rate loss pushes predicted means/variances closer to parameters, but also pushes parameters toward values that simplify estimation, which may lead to suboptimal local minima if not balanced [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_entropy_loss(attributes, quantization_step, probability_estimator):
    """
    Computes the entropy loss for a batch of attributes.
    
    Args:
        attributes: Tensor of shape (N, C) containing quantized attribute values.
        quantization_step: Float, the step size Q_s for quantization.
        probability_estimator: Function or object implementing the CDF F.
                               Must support channel-wise or per-point estimation.
    
    Returns:
        Float, the mean entropy loss.
    """
    n = attributes.shape[0]
    total_loss = 0.0
    
    # Iterate over each attribute element
    for i in range(n):
        v_i = attributes[i]
        
        # Calculate probability using the CDF
        # P(v_i) = F(v_i + Q_s/2) - F(v_i - Q_s/2)
        prob_upper = probability_estimator.cdf(v_i + quantization_step / 2.0)
        prob_lower = probability_estimator.cdf(v_i - quantization_step / 2.0)
        probability = prob_upper - prob_lower
        
        # Avoid log(0) by clamping probability
        probability = max(probability, 1e-10)
        
        # Add to total loss: -log(P(v_i))
        total_loss += -math.log(probability)
        
    # Average over the batch
    return total_loss / n
```

## Subtopics

### Factorized Density Model
A probability estimator that learns a non-parametric distribution independently for each channel, assuming elements within a channel follow the same distribution [S1]. It uses a shared learnable distribution (parameterized by a shallow MLP) within each channel to estimate probabilities [S1]. Unlike the Per-point Gaussian distribution model, which learns a per-point distribution, this model shares the distribution across all points within a channel [S1]. It achieves better rate-distortion performance and saves nearly 1 MB of storage compared to the per-point model [S1].

### Post-Training Pruning
A compression step enabled by the effectiveness of the training-time entropy constraint on opacity [S1]. The entropy constraint drives the rate-distortion loss to push non-contributing splats toward very low opacity values [S1]. After training, splats with extremely low opacity are removed, significantly reducing file size without quality drop [S1]. Disabling post-training compression increases memory to 236 MB, while enabling it reduces memory to 7.10 MB with only a 0.21 dB PSNR drop (23.95 to 23.74) [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The factorized density model saves nearly 1 MB of storage for entropy-constrained attributes compared to the per-point Gaussian model [S1].
*   **Measured Performance:** On the "Truck" scene, the method achieves 25.64 PSNR, 0.882 SSIM, and 0.135 LPIPS with 17M parameters [S1]. Post-training compression reduces memory from 236 MB to 7.10 MB [S1].
*   **Strengths:** Produces compact parameter distributions; smooths attribute maps for better codec performance; significant storage savings [S1].
*   **Limitations:** Requires careful balancing of rate-distortion loss; per-point models may suffer from bidirectional influence issues [S1].
*   **When to use:** When post-training compression is planned and storage efficiency is critical [S1].
*   **When not to use:** When real-time training speed is prioritized over final compression ratio, or when attributes do not benefit from smoothing (e.g., high-frequency details that should be preserved) [S1].

## Background
The entropy constraint was introduced in the context of Gaussian Splat compression frameworks, specifically in GSCodec Studio [S1]. It builds on the idea of incorporating a probability estimator into the training objective to achieve joint optimization of rate and distortion [S1]. The factorized density model was proposed in [64] for learning-based image compression [S1]. The per-point Gaussian model was proposed in HAC [44] [S1].

## Sources
[S1] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
