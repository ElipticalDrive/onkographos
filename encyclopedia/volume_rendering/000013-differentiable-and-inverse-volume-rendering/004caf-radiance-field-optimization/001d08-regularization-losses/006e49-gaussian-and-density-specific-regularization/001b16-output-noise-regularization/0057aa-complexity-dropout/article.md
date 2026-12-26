# Complexity Dropout
## Overview
Complexity Dropout is a training regularization technique that probabilistically excludes the complexity term from the importance score calculation during densification [S1, unofficial]. It solves the problem of densification repeatedly targeting the same high-complexity regions, which prevents opacity sampling from covering remaining areas and leads to suboptimal reconstruction [S1, unofficial]. It interpolates between always-applying the complexity term ($\delta=0$) and pure opacity sampling ($\delta=1$) via a single dropout rate parameter [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Current set of Gaussian primitives, their importance scores (which include a complexity term), and the dropout rate parameter $\delta$ [S1, unofficial].
- Output: Modified importance scores used to select primitives for densification [S1, unofficial].

**Data Structures:**
- Primitive List: A list of $N$ Gaussian primitives [G].
- Each primitive stores an importance score containing a complexity component [G].
- Dropout Mask: A binary vector $M \in \{0, 1\}^N$ where $m_i=1$ indicates the complexity term is kept, and $m_i=0$ indicates it is dropped [G].

**Parameters:**
- $\delta$: The dropout rate, $\delta \in [0, 1]$ [S1, unofficial].
  - $\delta = 0$: Always applies the complexity term [S1, unofficial].
  - $\delta = 1$: Reduces to pure opacity sampling (complexity term always dropped) [S1, unofficial].
  - Default: $\delta = 0.2$ [S1, unofficial].

**Steps:**
1. **Compute Importance Scores:** Calculate the base importance score for each primitive, incorporating a complexity term [G].
2. **Generate Dropout Mask:** For each primitive $i$, sample $m_i \sim \text{Bernoulli}(1 - \delta)$ [G]. The mask is $M = [m_1, \dots, m_N]$.
3. **Modify Importance Score:** Compute the modified score $I'_i$ by excluding the complexity term when $m_i=0$ [S1, unofficial]. The exact mathematical combination of the base score and complexity term is implementation-dependent [G].
4. **Select Primitives:** Rank primitives by $I'_i$ and select the highest values for densification [S1, unofficial].

**Edge Cases and Pitfalls:**
- $\delta = 0$ is not beneficial and falls below opacity sampling on Deep Blending (29.00 vs 29.28 AUC PSNR) [S1, unofficial].
- Large intermediate rates ($\delta \in \{0.6, 0.8\}$) perform worst on both evaluated datasets [S1, unofficial].
- Precision: Ensure the complexity term is normalized relative to the base importance score to prevent one term from dominating the selection signal [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def complexity_dropout(importance_scores, dropout_rate):
    """
    Applies complexity dropout to primitive importance scores.
    
    Args:
        importance_scores: Array of shape (N,) containing importance scores with complexity terms.
        dropout_rate: Float, delta (0 to 1).
        
    Returns:
        Modified importance scores.
    """
    n = len(importance_scores)
    if n == 0:
        return np.array([])
    
    # Generate dropout mask: m_i = 1 with probability (1 - delta), 0 with probability delta
    mask = np.random.binomial(1, 1 - dropout_rate, n)
    
    # The evidence states the complexity term is probabilistically excluded from the importance score calculation [S1, unofficial].
    # The exact weighting of base score vs complexity is not provided in the sources [G].
    # Implementation typically scales or masks the complexity component based on the dropout mask.
    modified_scores = importance_scores * mask
    
    return modified_scores
```

## Subtopics

### [Linearly Annealed Dropout](17550-linearly-annealed-dropout.md)
Linearly Annealed Dropout (LAD) is a training regularization technique that applies a time-decaying Bernoulli mask to Gaussian primitives to suppress fragile co-adaptation and needle-like anisotropic structures in sparse-view tomography. It enforces cross-view consistency by applying a single shared mask to all projection views in an iteration, preventing per-view masking from weakening the consistency signal. Unlike fixed dropout, which can over-smooth density structures, LAD gradually reduces regularization to allow late-stage refinement.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On the TandT dataset with $\delta=0.2$, the method yields PSNR 24.65, SSIM 0.868, LPIPS 0.150 [S1, unofficial]. On the DB dataset with $\delta=0.2$, it yields PSNR 29.92, SSIM 0.911, LPIPS 0.240 [S1, unofficial]. These are the best or near-best results compared to other $\delta$ values ($0, 0.4, 0.6, 0.8, 1$) [S1, unofficial].
- **Strengths:** Prevents over-concentration on high-complexity regions, improves coverage, and leads to more stable training, especially on indoor scenes [S1, unofficial].
- **Limitations:** Requires careful tuning of $\delta$; poor choices ($0, 0.6, 0.8$) degrade performance [S1, unofficial].
- **When to use:** When densification repeatedly targets the same high-complexity regions or overfits to local optima [S1, unofficial].
- **When not to use:** When opacity sampling alone is sufficient or when computational budget is extremely tight [G].

## Background
The technique is described in [S1, unofficial] as a regularization method for densification in Gaussian Splatting to balance structural refinement with spatial coverage [S1, unofficial].

## Sources
[S1] KoalaGS: Complexity-Aware Continuous Level of Detail for Gaussian Splatting, https://arxiv.org/abs/2610.28615, fetched 2026-10-26 (unofficial)
