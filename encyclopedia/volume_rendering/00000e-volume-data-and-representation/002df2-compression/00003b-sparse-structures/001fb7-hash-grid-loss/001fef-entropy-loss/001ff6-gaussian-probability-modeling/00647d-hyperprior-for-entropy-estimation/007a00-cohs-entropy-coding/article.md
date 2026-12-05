# COHS Entropy Coding
Also called: ContextGS Entropy Coding

## Overview
COHS Entropy Coding uses a Gaussian distribution to model the probability of each entropy-coded anchor attribute, leveraging root-leaf dependencies for conditional probability estimation [S1]. It differs from HAC, which predicts Gaussian parameters independently for each anchor and fails to exploit inter-representation redundancy, and from ContextGS, which uses spatial proximity for context dependencies, whereas COHS uses feature correspondence [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Active-anchor mask $\mathbf{m}$, link vector $\mathbf{L}$, spatial contextual features $f^h$ queried from a hash grid, and the bitstream containing encoded attributes [S1].
*   **Output:** Reconstructed quantized anchor features $\hat{f}$, scales, and offsets [S1].

**Data Structures:**
*   $\mathbf{m} \in \{0,1\}^N$: Bitmask indicating active anchors [S1].
*   $\mathbf{L} \in \mathbb{Z}^N$: Link vector where $\mathbf{L}[i]$ is the index of the root anchor for leaf $i$, or $-1$ if $i$ is a root or free anchor [S1].
*   $f^h$: Spatial contextual feature queried from the hash grid for each anchor position [S1].

**Numbered Steps:**
1.  **Reconstruct Partition:** Determine the set of root anchors, leaf anchors, and free anchors using $\mathbf{m}$ and $\mathbf{L}$ [S1].
2.  **Ordering:** Within each group, process anchors in their stored anchor-index order [S1].
3.  **Decode Roots:** For each root anchor, decode its attributes using the base entropy model and cache their quantized decoded features [S1].
4.  **Decode Free:** For each free anchor, decode its attributes using the base entropy model [S1].
5.  **Decode Leaves:** For each leaf anchor, decode its feature using the conditional leaf entropy model, conditioning on the cached quantized root feature $\hat{f}_i^{(r)}$ [S1].

**Formulas:**
The probability of a quantized attribute $\hat{z}_i$ is modeled by a Gaussian distribution:
$$p(\hat{z}_i) = \Phi_{\mu_i, \sigma_i} \left( \hat{z}_i + \frac{1}{2}q_i \right) - \Phi_{\mu_i, \sigma_i} \left( \hat{z}_i - \frac{1}{2}q_i \right)$$
where $\Phi$ is the cumulative distribution function, $\mu_i$ and $\sigma_i$ are the predicted Gaussian parameters, and $q_i$ is the quantization step size [S1].

**Base Entropy Model:**
Used for root anchors, free anchors, and non-feature attributes (scales and offsets):
$$\mu_k^{(b)}, \sigma_k^{(b)} = \text{MLP}(f^h)$$
where $f^h$ is the spatial contextual feature queried from the hash grid, providing the fundamental scene-level prior for probability estimation [S1].

**Conditional Leaf Entropy Model:**
Used for leaf anchor features $f_j^{(l)}$:
$$\mu_j^{(l)} = \text{MLP}([\hat{f}_i^{(r)}; x_i; x_j]), \quad \sigma_j^{(l)} = \text{MLP}(f^h)$$
where $\hat{f}_i^{(r)}$ is the quantized feature of the root anchor $i$, and $x_i, x_j$ are the positions of the root and leaf anchors, respectively [S1]. The decoded root feature serves as a learned correspondence prior that introduces semantic guidance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def norm_cdf(x, mu, sigma):
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))

def decode_cohs(m, L, bitstream, positions, hash_grid, quantization_steps):
    # 1. Reconstruct COHS partition from mask m and link vector L
    non_leaves = [i for i in range(len(m)) if m[i] and L[i] == -1]
    leaves = [i for i in range(len(m)) if m[i] and L[i] != -1]
    
    cached_features = {}
    decoded = {}
    
    # 2. Process anchors in stored anchor-index order within each group
    # 3 & 4. Decode root and free anchors using the base entropy model
    for i in non_leaves:
        f_h = hash_grid.query(positions[i])
        mu_b, sigma_b = mlp_base(f_h)
        for attr in ['feature', 'scale', 'offset']:
            mu = mu_b[attr]
            sigma = sigma_b[attr]
            q = quantization_steps[attr]
            z_hat = arithmetic_decode_symbol(bitstream, mu, sigma, q)
            decoded[i] = decoded.get(i, {})
            decoded[i][attr] = z_hat
            if attr == 'feature':
                cached_features[i] = z_hat
                decoded[i]['feature'] = z_hat
                
    # 5. Decode leaf anchors using the conditional leaf entropy model
    for j in leaves:
        i = L[j]
        f_h = hash_grid.query(positions[j])
        f_root_hat = cached_features[i]
        x_i = positions[i]
        x_j = positions[j]
        
        mu_l = mlp_conditional(concat([f_root_hat, x_i, x_j]))
        sigma_l = mlp_base(f_h)
        
        q = quantization_steps['feature']
        z_hat = arithmetic_decode_symbol(bitstream, mu_l, sigma_l, q)
        decoded[j] = decoded.get(j, {})
        decoded[j]['feature'] = z_hat
        
    return decoded

def mlp_base(f_h):
    # Returns mean and standard deviation predicted by MLP(f^h)
    pass

def mlp_conditional(context):
    # Returns mean predicted by MLP([f_root_hat; x_i; x_j])
    pass

def concat(arrays):
    return sum(arrays, [])

def arithmetic_decode_symbol(bitstream, mu, sigma, q):
    # Performs arithmetic decoding using the Gaussian probability interval
    pass
```

**Edge Cases and Pitfalls:**
*   **Quantization Consistency:** The root feature $\hat{f}_i^{(r)}$ must be exactly identical on encoder and decoder sides to ensure the conditioning information is strictly identical [S1].
*   **Decoding Order:** Leaves must be decoded after their roots, following the fixed order of roots/free then leaves, to ensure dependencies are resolved [S1].
*   **Context Availability:** The spatial feature $f^h$ must be available for all anchors to query the hash grid for probability estimation [S1].

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the MLP evaluations for each anchor [S1]. The conditional model adds a small overhead for leaf anchors due to the concatenation with root features [S1].
*   **Performance:** COHS improves entropy coding efficiency by exploiting inter-representation redundancy, outperforming HAC (independent modeling) and ContextGS (spatial-only context) [S1].
*   **Strengths:** Semantic guidance from feature correspondence improves prediction accuracy and stability for leaf anchors [S1].
*   **Limitations:** Requires storing the link vector $\mathbf{L}$ and mask $\mathbf{m}$ [S1]. The candidate set $C$ and intermediate dependency assignments generated during renewal are used only for training-time structure construction and are not stored in the final bitstream [S1].

## Background
COHS Entropy Coding was introduced in "Compressing 3D Gaussian Splatting via Cross-Representation Priors" (2026) [S1]. It addresses the limitations of HAC, which fails to exploit redundancy, and ContextGS, which relies solely on spatial proximity [S1]. By using feature correspondence, COHS provides a more robust context for entropy coding [S1].

## Sources
[S1] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26
