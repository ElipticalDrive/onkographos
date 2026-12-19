# Elastic Weight Consolidation (EWC)

## Overview
Elastic Weight Consolidation (EWC) is a regularization technique that constrains current model parameters to remain close to previous parameters, weighted by the importance of each parameter [S1]. It addresses catastrophic forgetting in continual learning scenarios by penalizing changes to weights deemed critical for prior tasks [S2]. Unlike spectral or geometric constraints, EWC operates directly on the parameter space, adapting the penalty based on the Fisher information matrix [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current model parameters $\theta_t$, previous model parameters $\theta_{t-1}$, Fisher information matrix diagonal $F$, regularization weight $\lambda$ [S1, S2].
- **Output:** Regularization loss term $\mathcal{L}_{\text{EWC}}$ [S1].

**Data Structures:**
- $\theta_t$: Vector of current neural network weights [S1].
- $\theta_{t-1}$: Vector of weights from the previous training stage or task [S1].
- $F$: Diagonal matrix (or vector) where $F_i$ represents the importance of the $i$-th parameter [S1].

**Formulas:**
The EWC regularization loss is defined as [S1]:
$$ \mathcal{L}_{\text{EWC}}(\theta_t) = \sum_i \frac{\lambda}{2} F_i (\theta_{t,i} - \theta_{t-1,i})^2 $$
where:
- $\theta_{t,i}$ is the $i$-th element of the current parameter vector [S1].
- $\theta_{t-1,i}$ is the $i$-th element of the previous parameter vector [S1].
- $F_i$ is the $i$-th element of the diagonal of the Fisher information matrix [S1].
- $\lambda$ is the hyperparameter controlling regularization strength [S1].

**Steps:**
1. Compute the Fisher information matrix diagonal $F$ at the end of the previous training stage (task $t-1$) [S1].
2. Store the optimal parameters $\theta_{t-1}$ from the end of the previous stage [S1].
3. During training for stage $t$, compute the squared difference between current and previous parameters for each weight [S1].
4. Scale each squared difference by the corresponding Fisher information value $F_i$ and the global weight $\lambda$ [S1].
5. Sum these weighted squared differences to obtain $\mathcal{L}_{\text{EWC}}$ [S1].
6. Add $\mathcal{L}_{\text{EWC}}$ to the primary photometric reconstruction loss $\mathcal{L}_{\text{recon}}$ to form the total loss [S1].

**Parameters:**
- $\lambda$: Regularization strength. In NeRF contexts, sources suggest grid searching from $10^3$ to $10^9$ [S1]. A value of $10^5$ makes the regularization term roughly 10% of the photometric loss [S1]. Another source uses $10^8$ to achieve a similar ~10% ratio [S2].

**Edge Cases and Pitfalls:**
- The regularization term is generally small compared to the photometric loss, requiring careful tuning of $\lambda$ [S1, S2].
- If $F_i$ is zero or near-zero, the parameter is considered unimportant and can change freely [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ewc_loss(theta_t, theta_prev, fisher_diag, lambda_reg):
    """
    Computes the Elastic Weight Consolidation regularization loss.
    
    Args:
        theta_t: Current model parameters (list or array).
        theta_prev: Previous model parameters (list or array).
        fisher_diag: Diagonal of the Fisher Information Matrix (list or array).
        lambda_reg: Regularization strength scalar.
        
    Returns:
        ewc_loss: Scalar loss value.
    """
    # Calculate squared difference between current and previous weights
    diff_sq = [(t - p) ** 2 for t, p in zip(theta_t, theta_prev)]
    
    # Weight by Fisher information and lambda
    weighted_diff = [lambda_reg * 0.5 * f * d for f, d in zip(fisher_diag, diff_sq)]
    
    # Sum over all parameters
    ewc_loss = sum(weighted_diff)
    
    return ewc_loss
```

## Subtopics

### EWC with NeRF
A specific application of EWC for continual learning in Neural Radiance Fields, designed to penalize changes to important weights when training on new scenes or sequences [S2]. It uses a regularization weight of $10^8$ to make the loss approximately 10% of the photometric loss [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Effective at preventing catastrophic forgetting in continual learning settings by protecting important weights [S1, S2].
- **Limitations:** Tuning $\lambda$ requires grid search and depends on the specific dataset to maintain the regularization term at roughly 10% of the photometric loss [S1, S2].

## Background
EWC has been adapted to NeRF training to handle continual learning scenarios, such as those found in CLNeRF [S1] and SCARF [S2]. It is applied as an auxiliary term to the primary photometric reconstruction loss to stabilize training in inverse volume rendering problems [S1, S2].

## Sources
[S1] CLNeRF: Continual Learning Meets NeRF, https://doi.org/10.1109/iccv51070.2023.02119, fetched 2026-10-26
[S2] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
