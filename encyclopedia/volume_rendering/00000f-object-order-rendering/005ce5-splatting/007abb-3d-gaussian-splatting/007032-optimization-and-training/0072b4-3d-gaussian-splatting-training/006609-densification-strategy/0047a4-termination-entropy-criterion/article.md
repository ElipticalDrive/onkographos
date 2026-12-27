# Termination entropy criterion
## Overview
The termination entropy criterion is a metric used in active 3D reconstruction to calculate information gain and guide viewpoint selection [S1, unofficial]. It uses entropy to determine when a scene representation has sufficient coverage, allowing an agent to explore diverse viewpoints and build better 3D models with a limited number of observations [S1, unofficial].
## How it works
**Inputs and Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.
**Steps:**
1. Query the current scene representation at a candidate viewpoint to obtain a probability distribution over the rendered pixels or volume [S1, unofficial].
2. Compute the termination entropy of the resulting distribution [S1, unofficial].
3. Calculate information gain by comparing the current entropy against a baseline or prior state [S1, unofficial].
4. Select the viewpoint that maximizes information gain, or terminate exploration if the gain falls below a threshold [S1, unofficial].
**Formulas:** Not given in the sources.
**Parameters:** Maximum number of viewpoints is 10 in the reported experiments [S1, unofficial]. Thresholds and exact entropy formulations are not given in the sources.
**Edge Cases:** Not given in the sources.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_entropy(probabilities):
    """Compute Shannon entropy from a list of probabilities."""
    eps = 1e-7
    entropy = 0.0
    for p in probabilities:
        p_clamped = max(eps, min(1.0 - eps, p))
        entropy -= p_clamped * math.log(p_clamped)
    return entropy

def evaluate_termination(candidate_distributions, prior_distribution):
    """Select viewpoint maximizing information gain or terminate if gain is insufficient."""
    # Query scene representation and compute distributions per candidate view. [G]
    best_view_idx = None
    max_gain = -math.inf
    for i, current_distribution in enumerate(candidate_distributions):
        current_entropy = compute_entropy(current_distribution)
        # Information gain formula is not given in the sources. [G]
        gain = compute_entropy(prior_distribution) - current_entropy
        if gain > max_gain:
            max_gain = gain
            best_view_idx = i
    return best_view_idx, max_gain
```
## Subtopics

### [SAES (Sliding-Window-Averaged Early Stopping)](17544-saes-sliding-window-averaged-early-stopping.md)
SAES is an intrinsic training termination criterion for 3D Gaussian Splatting that prevents over-training and the accumulation of needle-like primitives caused by null-space ambiguity in sparse-view reconstruction.

## Operating characteristics
- Performance: The method performs consistently better than baselines across all tested scenes, enabling the agent to explore more diverse viewpoints and build better 3D models with a limited number of viewpoints [S1, unofficial].
- Time and memory complexity, scaling, strengths, limitations, and usage conditions: Not given in the sources.
## Background
Proposed in the context of active 3D reconstruction and mapping [S1, unofficial]. It addresses the problem of selecting optimal viewpoints by using entropy as a measure of information gain [S1, unofficial]. The method was evaluated on NeRF-Synthetic and Tanks & Temple datasets, demonstrating superior performance compared to baseline active viewing strategies [S1, unofficial].
## Sources
[S1] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
