# Loss Combination


## Overview
Loss Combination aggregates photometric, geometric, and coverage error signals into a single scalar value for backpropagation during differentiable volume rendering training [S1, unofficial]. It extends composite image reconstruction losses by incorporating auxiliary geometric and occupancy constraints to regularize the optimization landscape [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `color_loss`: Scalar value representing the sum of L1 and SSIM losses averaged over views [S1, unofficial].
    *   `d_loss`: Scalar value representing the depth loss averaged over views [S1, unofficial].
    *   `coverage_loss`: Scalar value representing the coverage constraint [S1, unofficial].
    *   `depth_lambda`: Hyperparameter weight for the depth loss [S1, unofficial].
    *   `coverage_lambda`: Hyperparameter weight for the coverage loss [S1, unofficial].
*   **Output:**
    *   `loss`: A single scalar tensor representing the total training objective [S1, unofficial].

**Data Structures:**
The method operates on scalar tensors produced by upstream loss modules [G].

**Steps:**
1.  Compute `color_loss` by summing the L1 loss and SSIM loss, then averaging over all training views [S1, unofficial].
2.  Compute `d_loss` by averaging the depth error over all training views [S1, unofficial].
3.  Compute `coverage_loss` based on visibility or occupancy statistics of the rendered volume (exact formulation not provided in sources) [G].
4.  Calculate the final scalar loss using the weighted sum formula:
    $$ \text{loss} = \text{color\_loss} + \text{depth\_lambda} \times \text{d\_loss} + \text{coverage\_lambda} \times \text{coverage\_loss} $$
    where `depth_lambda` and `coverage_lambda` are fixed hyperparameters [S1, unofficial].

**Parameters:**
*   `depth_lambda`: Weight for depth loss. Typical values are not specified in the sources [S1, unofficial].
*   `coverage_lambda`: Weight for coverage loss. Typical values are not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Gradient Dominance:** The relative magnitudes of `depth_lambda` and `coverage_lambda` must be tuned to prevent one term from overwhelming the photometric gradient during backpropagation [G].
*   **View Averaging:** Both `color_loss` and `d_loss` must be averaged over views before combination to maintain consistent scale across different batch sizes [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_total_loss(color_loss, d_loss, coverage_loss, depth_lambda, coverage_lambda):
    """
    Computes the final scalar loss by combining photometric, depth, and coverage terms.
    
    Args:
        color_loss (float or Tensor): Sum of L1 and SSIM losses averaged over views.
        d_loss (float or Tensor): Depth loss averaged over views.
        coverage_loss (float or Tensor): Coverage loss metric.
        depth_lambda (float): Weight for depth loss.
        coverage_lambda (float): Weight for coverage loss.
        
    Returns:
        Tensor: The final scalar loss value.
    """
    # Weighted sum as defined in [S1, unofficial]
    total_loss = color_loss + (depth_lambda * d_loss) + (coverage_lambda * coverage_loss)
    return total_loss
```

## Subtopics

### [Multi-Modal Supervision Loss](21642-multi-modal-supervision-loss.md)
Extends this scalar combination to include non-photometric modalities such as pseudo-ground-truth surface normals and sky priors. Chosen when strict geometric alignment and elimination of floating artifacts are required beyond standard photometric supervision.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
