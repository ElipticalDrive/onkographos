# Gaussian Probability Modeling

Also called: Context model Gaussian modeling, HAC for Gaussian Distribution Modeling

## Overview
Gaussian Probability Modeling estimates the bit consumption of quantized anchor attributes in 3D Gaussian Splatting compression by modeling their values as Gaussian distributions [S2]. It enables differentiable entropy estimation during training, allowing the network to optimize rate-distortion trade-offs [S1, unofficial][S4]. It sets itself apart from sibling methods like [Entropy Model for Rate Estimation](11663-entropy-model-for-rate-estimation.md) by explicitly using a context model to predict per-attribute mean and variance parameters, rather than relying on a single static distribution or a factorized model that ignores inter-anchor dependencies [S2, S4].

## How it works
**Inputs and Outputs:**
- **Input:** Quantized anchor attribute vector $\hat{\mathbf{f}}_i$ for the $i$-th anchor, and context features $\mathbf{f}_i^h$ (e.g., from a Hash Grid Context model) [S2].
- **Output:** Probability $p(\hat{\mathbf{f}}_i)$ of the quantized attribute, derived from a Gaussian distribution parameterized by mean $\boldsymbol{\mu}_i^s$ and standard deviation $\boldsymbol{\sigma}_i^s$ [S2].

**Data Structures:**
- **Quantized Attribute $\hat{\mathbf{f}}_i$:** The attribute value after quantization [S2].
- **Quantization Step $\mathbf{q}_i$:** A vector defining the bin width for each component of $\hat{\mathbf{f}}_i$ [S2].
- **Context Model Parameters:** $\boldsymbol{\mu}_i^s, \boldsymbol{\sigma}_i^s, \boldsymbol{\pi}_i^s$ output by the context model (e.g., $MLP_c$) [S2].

**Numbered Steps:**
1. **Context Inference:** Pass the context features $\mathbf{f}_i^h$ through a context model (e.g., $MLP_c$) to estimate the mean $\boldsymbol{\mu}_i^s$ and standard deviation $\boldsymbol{\sigma}_i^s$ for the Gaussian distribution of the $i$-th anchor's attributes [S2].
   $$ \boldsymbol{\mu}_i^s, \boldsymbol{\sigma}_i^s, \boldsymbol{\pi}_i^s = \text{MLP}_c(\mathbf{f}_i^h) $$
   where $\boldsymbol{\pi}_i^s$ is a weight parameter used for combining with other context models (e.g., intra-anchor) [S2].
2. **Probability Estimation:** Compute the probability of the quantized attribute $\hat{\mathbf{f}}_i$ by integrating the Gaussian Probability Density Function (PDF) over the quantization bin defined by $\mathbf{q}_i$ [S2]. This is calculated using the Cumulative Distribution Function (CDF) $\Phi$ [S2]:
   $$ p(\hat{\mathbf{f}}_i) = \Phi\left(\hat{\mathbf{f}}_i + \frac{\mathbf{q}_i}{2} \mid \boldsymbol{\mu}_i^s, \boldsymbol{\sigma}_i^s\right) - \Phi\left(\hat{\mathbf{f}}_i - \frac{\mathbf{q}_i}{2} \mid \boldsymbol{\mu}_i^s, \boldsymbol{\sigma}_i^s\right) $$
3. **Entropy Loss Calculation:** Compute the entropy loss for the anchor attributes $\mathbf{A}$ by summing the negative log-probabilities of all quantized attributes across all anchors $N^{\text{at}}$ [S1, unofficial]:
   $$ L_{\text{entropy}} = \sum_{\mathbf{f} \in \{\mathbf{A}\}} \sum_{i=1}^{N^{\text{at}}} \left( -\log_2 p(\hat{\mathbf{f}}_i) \right) $$

**Parameters:**
- **Quantization Step $\mathbf{q}_i$:** Varies across components due to different numerical scales [S1, unofficial]. Typical values are $Q=1$ for anchor features $f^a$, $Q=0.001$ for scaling components $l_s, l_r$, and $Q=0.2$ for offset $\Delta x_g$ [S1, unofficial]. The quantization step size $q_i$ is restricted to $(0, 2Q_0)$ to maintain fidelity [S2].
- **Context Model:** A simple MLP ($MLP_c$) or a hash-grid-based shallow MLP [S2, S4].

**Edge Cases and Pitfalls:**
- **Independence Assumption:** The basic model assumes anchor attributes' values are independent when constructing respective Gaussian distributions [S2].
- **Distribution Mismatch:** While attributes generally exhibit Gaussian-like distributions, scaling $l$ may show a single-sided pattern due to Sigmoid activation, and offset $o$ may exhibit an impulse at zero [S2]. The model handles this by estimating per-anchor parameters rather than a global distribution [S2].
- **Precision:** The integration over the quantization bin ensures the probability estimation is differentiable and accurate for discrete quantized values [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from torch.distributions import Normal

def gaussian_probability_modeling(quantized_attr, quantization_step, context_model, context_features):
    """
    Estimates the probability of quantized anchor attributes using Gaussian modeling.
    
    Args:
        quantized_attr (Tensor): Quantized attribute vector f_hat_i. Shape: (D,)
        quantization_step (Tensor): Quantization step q_i. Shape: (D,)
        context_model (Module): MLP or network taking context features, outputting mu, sigma, pi.
        context_features (Tensor): Context features f_h. Shape: (C,)
        
    Returns:
        Tensor: Probability p(f_hat_i). Scalar.
    """
    # Step 1: Context Inference
    mu_s, sigma_s, pi_s = context_model(context_features)
    
    # Ensure sigma is positive for numerical stability [G]
    sigma_s = F.softplus(sigma_s)
    
    # Step 2: Probability Estimation
    # Define the Gaussian distribution with estimated parameters
    dist = Normal(loc=mu_s, scale=sigma_s)
    
    # Calculate CDF at the upper and lower bounds of the quantization bin
    lower_bound = quantized_attr - quantization_step / 2.0
    upper_bound = quantized_attr + quantization_step / 2.0
    
    cdf_upper = dist.cdf(upper_bound)
    cdf_lower = dist.cdf(lower_bound)
    
    # Probability is the integral of PDF over the bin, approximated by CDF difference [S2]
    prob = cdf_upper - cdf_lower
    
    # Clamp probability to avoid log(0) [G]
    prob = torch.clamp(prob, min=1e-10)
    
    return prob

def compute_entropy_loss(quantized_attrs, quantization_steps, context_model, context_features):
    """
    Computes the total entropy loss for all anchor attributes [S1, unofficial].
    
    Args:
        quantized_attrs (Tensor): Quantized attributes for all anchors. Shape: (N, D)
        quantization_steps (Tensor): Quantization steps. Shape: (D,) or (N, D)
        context_model (Module): Context model.
        context_features (Tensor): Context features for all anchors. Shape: (N, C)
        
    Returns:
        Tensor: Scalar entropy loss.
    """
    probs = []
    for i in range(quantized_attrs.shape[0]):
        q_attr = quantized_attrs[i]
        q_step = quantization_steps[i] if quantization_steps.dim() > 1 else quantization_steps
        ctx_feat = context_features[i]
        
        prob = gaussian_probability_modeling(q_attr, q_step, context_model, ctx_feat)
        probs.append(prob)
        
    probs = torch.stack(probs)
    
    # Entropy Loss: -log2(p) summed over all anchors and attributes [S1, unofficial]
    entropy_loss = -torch.sum(torch.log2(probs))
    
    return entropy_loss
```

## Subtopics

### [Inter-Gaussian Context Model](19108-inter-gaussian-context-model.md)
The Inter-Gaussian Context Model predicts the attributes of a current Gaussian by leveraging context from previously processed Gaussians, thereby reducing the entropy of the quantized anchor attributes. It sets itself apart from the parent [Gaussian Probability Modeling](2122-gaussian-probability-modeling.md) by explicitly structuring the Gaussian set into sequential batches to progressively enrich the available context, distinguishing it from methods that treat Gaussians as independent or use only local spatial neighbors.

### [Hyperprior for Entropy Estimation](19128-hyperprior-for-entropy-estimation.md)
The Hyperprior for Entropy Estimation is a technique used in the entropy coding branch of 3D Gaussian Splatting compression to model dependencies for Gaussian probability estimation. It builds on [Gaussian Probability Modeling](2122-gaussian-probability-modeling.md) by providing a hyperprior variable $\hat{z}$ that informs the context for predicting the mean and variance of the quantized anchor attributes. It differs from sibling methods like [Inter-Gaussian Context Model](19108-inter-gaussian-context-model.md) by relying on a factorized module originally designed for image compression. While effective in image domains, its contribution to 3DGS compression is limited due to lower intra-Gaussian redundancy compared to image pixels.

### Quantized Gaussian Sampling
A 3D normal distribution quantized to integer coordinates to provide a prior about where the output is expected and where the loss is defined, centered at the middle of the voxel grid [S3].

### Intra-Anchor Context Model
A context model that leverages auxiliary information within individual anchors to reduce parameter redundancies, specifically applied to anchor features $f^a$ [S2]. It divides each $f^a$ into $N^c$ chunks and uses an MLP $MLP_a$ to infer distribution parameters ($\mu^c, \sigma^c, \pi^c$) for each chunk based on previously decoded chunks and the HAC context parameters [S2]. The parameters are combined via channel-wise concatenation: $\mu_i^c, \sigma_i^c, \pi_i^c = \bigoplus_{n=1}^{N^c} \{\mu_{i,n^c}^c, \sigma_{i,n^c}^c, \pi_{i,n^c}^c\}$ [S2]. This approach is applied only to $f^a$ because scaling $l$ has minimal internal redundancy (dimension 6) and offset $o$ redundancies are handled by adaptive offset masking [S2].

### Gaussian Mixture Model (GMM) for Probability Estimation
A method to achieve joint probability estimation for anchor feature $f^a$ by combining outputs from the HAC context model and the intra-anchor context model [S2]. It uses a weighted sum of the probabilities from both models, where weights $\theta_i^l$ are computed via a softmax over the weight parameters $\boldsymbol{\pi}_i^l$ from each model: $\theta_i^l = \frac{\exp(\boldsymbol{\pi}_i^l)}{\sum_{v \in \{s,c\}} \exp(\boldsymbol{\pi}_i^v)}$ [S2].

### Per-point Gaussian Distribution Model
A probability estimator where each attribute element follows its own Gaussian distribution, with mean and standard deviation predicted by a hash grid and shallow MLP, jointly optimized with the scene representation [S4]. Unlike the Factorized density model which shares a distribution per channel, this model learns a per-point Gaussian distribution for each Gaussian Splat [S4].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S2].
- **Memory Complexity:** Not given in the sources [S2].
- **Strengths:** Captures inter-anchor dependencies and eliminates spatial redundancies without compromising the fidelity upper bound of the reconstruction branch [S2]. Enables differentiable entropy estimation for rate-distortion optimization [S1, unofficial][S4].
- **Limitations:** Assumes independence between attributes within an anchor in the basic model, though intra-anchor models address this [S2]. Scaling $l$ shows a single-sided pattern due to Sigmoid activation, and offset $o$ exhibits an impulse at zero, requiring per-anchor parameter estimation rather than a global distribution [S2].
- **When to use:** When training a compression model for 3D Gaussian Splatting that requires rate-distortion optimization [S1, unofficial][S4].
- **When not to use:** Not given in the sources [S2].

## Background
Gaussian Probability Modeling in the context of 3D Gaussian Splatting compression was introduced in the HAC (Hash-grid based Anchor Compression) framework [S2, S4]. It builds on the observation that quantized anchor attributes exhibit Gaussian-like distributions [S2]. The method has been further developed in subsequent works like HAC++ [S2] and ECoNGS [S1, unofficial], and is implemented in frameworks like GSCodec Studio [S4].

## Sources
[S1] ECoNGS: Efficient Compressive Neural Gaussian Splats for Volume Visualization, https://doi.org/10.48550/arxiv.2607.18466, fetched 2026-10-26 (unofficial)
[S2] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
[S3] SPARF: Large-Scale Learning of 3D Sparse Radiance Fields from Few Input Images, https://doi.org/10.1109/iccvw60793.2023.00315, fetched 2026-10-26
[S4] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
