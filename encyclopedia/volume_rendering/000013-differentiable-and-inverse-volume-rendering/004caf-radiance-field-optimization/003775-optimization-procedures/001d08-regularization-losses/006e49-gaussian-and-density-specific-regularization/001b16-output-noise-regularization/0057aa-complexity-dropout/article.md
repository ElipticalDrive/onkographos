# Complexity Dropout


## Overview
Complexity Dropout is a training regularization technique that probabilistically excludes the complexity term from the importance score calculation during densification [S1, unofficial]. It solves the problem of densification repeatedly targeting the same high-complexity regions, which prevents opacity sampling from covering remaining areas and leads to suboptimal reconstruction [S1, unofficial]. It interpolates between always-applying the complexity term ($\delta=0$) and pure opacity sampling ($\delta=1$) via a single dropout rate parameter [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The current set of Gaussian primitives, their attributes (position, covariance, opacity, color), the training loss gradients, and the dropout rate parameter $\delta$ [S1, unofficial].
- Output: Modified importance scores used to select primitives for densification (splitting or cloning) and pruning [S1, unofficial].

**Data Structures:**
- Primitive List: A list of $N$ Gaussian primitives [G].
- Each primitive $i$ stores a base importance score $I_i$ (derived from loss gradients) and a complexity score $C_i$ (derived from spatial extent or anisotropy) [S1, unofficial].
- Dropout Mask: A binary vector $M \in \{0, 1\}^N$ where $m_i=1$ indicates the complexity term is kept, and $m_i=0$ indicates it is dropped [G].

**Parameters:**
- $\delta$: The dropout rate, $\delta \in [0, 1]$ [S1, unofficial].
  - $\delta = 0$: Always applies the complexity term [S1, unofficial].
  - $\delta = 1$: Reduces to pure opacity sampling (complexity term always dropped) [S1, unofficial].
  - Default: $\delta = 0.2$ [S1, unofficial].

**Steps:**
1. **Calculate Base Importance:** For each primitive $i$, compute the base importance score $I_i$ from the training loss gradients [S1, unofficial].
2. **Calculate Complexity:** Compute the complexity score $C_i$ for each primitive [S1, unofficial].
3. **Generate Dropout Mask:** For each primitive $i$, sample $m_i \sim \text{Bernoulli}(1 - \delta)$ [G]. The mask is $M = [m_1, \dots, m_N]$.
4. **Modify Importance Score:** Compute the modified score $I'_i$ by excluding the complexity term when the mask is active [S1, unofficial]. The exact combination is implementation-dependent [G].
5. **Select Primitives:** Rank primitives by $I'_i$ and select the highest values for densification [S1, unofficial].

**Edge Cases and Pitfalls:**
- $\delta = 0$ is not beneficial and falls below opacity sampling on Deep Blending (29.00 vs 29.28 AUC PSNR) [S1, unofficial].
- Large intermediate rates ($\delta \in \{0.6, 0.8\}$) perform worst on both evaluated datasets [S1, unofficial].
- Precision: Ensure $C_i$ is normalized relative to $I_i$ to prevent one term from dominating the selection signal [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def complexity_dropout(primitives, gradients, dropout_rate):
    """
    Applies complexity dropout to primitive importance scores.
    
    Args:
        primitives: List of primitive objects with attributes 'complexity' (C) and 'opacity' (O).
        gradients: List of gradient magnitudes (G) for each primitive.
        dropout_rate: Float, delta (0 to 1).
        
    Returns:
        Modified importance scores.
    """
    n = len(primitives)
    if n == 0:
        return []
    
    complexities = np.array([p.complexity for p in primitives])
    gradients = np.array(gradients)
    
    # Generate dropout mask: m_i = 1 with probability (1 - delta), 0 with probability delta
    mask = np.random.binomial(1, 1 - dropout_rate, n)
    
    # Base importance score from gradients
    base_scores = gradients
    
    # Modify score by excluding complexity term when mask is 0
    # Note: The exact weighting of gradients vs complexity is not specified in the sources [G]
    # Assuming additive combination for implementation:
    modified_scores = base_scores + mask * complexities
    
    return modified_scores
```

## Subtopics

### [Linearly Annealed Dropout](17550-linearly-annealed-dropout.md)
Linearly Annealed Dropout (LAD) is a training regularization technique that applies a time-decaying Bernoulli mask to Gaussian primitives to suppress fragile co-adaptation and needle-like anisotropic structures in sparse-view tomography.

## Operating characteristics
- **Time Complexity:** $O(N)$ per iteration for mask generation and score modification, where $N$ is the number of primitives [G]. This overhead is negligible compared to densification and rendering steps [G].
- **Memory Complexity:** $O(N)$ for storing the dropout mask [G].
- **Measured Performance:** On the TandT dataset with $\delta=0.2$, the method yields PSNR 24.65, SSIM 0.868, LPIPS 0.150 [S1, unofficial]. On the DB dataset with $\delta=0.2$, it yields PSNR 29.92, SSIM 0.911, LPIPS 0.240 [S1, unofficial]. These are the best or near-best results compared to other $\delta$ values ($0, 0.4, 0.6, 0.8, 1$) [S1, unofficial].
- **Strengths:** Prevents over-concentration on high-complexity regions, improves coverage, and leads to more stable training, especially on indoor scenes [S1, unofficial].
- **Limitations:** Requires careful tuning of $\delta$; poor choices ($0, 0.6, 0.8$) degrade performance [S1, unofficial].
- **When to use:** When densification repeatedly targets the same high-complexity regions or overfits to local optima [S1, unofficial].
- **When not to use:** When opacity sampling alone is sufficient or when computational budget is extremely tight [G].

## Background
The method was introduced in the KoalaGS paper [S1, unofficial]. It is designed as a regularization technique for densification in Gaussian Splatting to balance structural refinement with spatial coverage [S1, unofficial]. The technique is part of the broader family of output noise regularization methods used in differentiable volume rendering [S1, unofficial].

## Sources
[S1] KoalaGS: Complexity-Aware Continuous Level of Detail for Gaussian Splatting, https://arxiv.org/abs/2610.28615, fetched 2026-10-26 (unofficial)
