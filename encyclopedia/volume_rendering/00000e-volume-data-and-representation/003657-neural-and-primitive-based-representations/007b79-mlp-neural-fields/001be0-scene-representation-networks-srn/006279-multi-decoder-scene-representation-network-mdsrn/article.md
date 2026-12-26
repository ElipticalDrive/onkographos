# Multi-Decoder Scene Representation Network (MDSRN)
Also called: multi-decoder SRN
## Overview
MDSRN is a parameter-efficient ensemble architecture for feature grid Scene Representation Networks (SRNs) that shares a single feature grid encoder among multiple member networks while employing completely separate MLP decoders for each member [S1]. It solves the problem of quantifying prediction uncertainty (variance) in neural field reconstruction without the prohibitive parameter cost of training independent full networks [S1]. Unlike Deep Ensemble (DE) methods which scale parameters linearly with the number of members, MDSRN allows for higher-resolution shared grids and larger individual decoder capacities within a fixed parameter budget, improving mean prediction accuracy while providing variance estimates for quality-informed reconstruction [S1].

## How it works
**Inputs and Outputs**
- **Input:** A set of $B$ coordinate-value pairs $(x_b, y_b)$ for training, where $x_b \in \mathbb{R}^3$ is a spatial coordinate and $y_b \in \mathbb{R}$ is the ground truth scalar value (e.g., density or color) [S1].
- **Output:** For any query coordinate $x$, the method outputs a mean prediction $\mu(x)$ and an unbiased sample variance $\sigma^2(x)$, along with the individual member predictions $f_i(x)$ [S1].

**Data Structures**
The architecture consists of two main components:
1.  **Shared Encoder $E$:** A feature grid-based encoder (e.g., from APMGSRN, NGP, or fV-SRN) that maps coordinate $x$ to a feature vector $h = E(x)$ [S1]. This structure is shared identically by all $M$ members [S1].
2.  **Member Decoders $\{D_i\}_{i=1}^M$:** A set of $M$ distinct Multi-Layer Perceptrons (MLPs) [S1]. Each decoder $D_i$ takes the feature vector $h$ and outputs a scalar prediction $f_i(x)$ [S1]. The decoders are not shared; each has its own independent weights [S1].

**Numbered Steps**
1.  **Initialize:** Construct an ensemble of $M$ member predictors where each member $i$ is defined as $f_i(x) = D_i(E(x))$, sharing the same encoder $E$ but having different decoders $D_i$ [S1].
2.  **Encode:** For a batch of $B$ input coordinates $\{x_b\}_{b=1}^B$, compute the shared feature representation $h_b = E(x_b)$ [S1].
3.  **Decode:** For each member $i \in \{1, \dots, M\}$, compute the prediction $f_i(x_b) = D_i(h_b)$ [S1].
4.  **Compute Mean:** Calculate the mean prediction $\mu(x_b)$ for each coordinate in the batch:
    $$ \mu(x_b) = \frac{1}{M} \sum_{i=1}^{M} f_i(x_b) $$
5.  **Compute Variance:** Calculate the unbiased sample variance $\sigma^2(x_b)$ for each coordinate:
    $$ \sigma^2(x_b) = \frac{1}{M-1} \sum_{i=1}^{M} (f_i(x_b) - \mu(x_b))^2 $$
6.  **Compute Loss:** Calculate the total training loss $L_{MDSRN}$ using the sum of mean squared errors (MSE) between each member's prediction and the ground truth $y_b$:
    $$ L_{MDSRN} = \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{M} (f_i(x_b) - y_b)^2 $$
7.  **Optimize:** Update the weights of the shared encoder $E$ and all decoders $D_i$ using gradient descent to minimize $L_{MDSRN}$ [S1].

**Formulas**
-   **Member Prediction:** $f_i(x) = D_i(E(x))$ for $i = 1, \dots, M$ [S1].
-   **Mean Prediction:** $\mu(x) = \frac{1}{M} \sum_{i=1}^{M} f_i(x)$ [S1].
-   **Variance:** $\sigma^2(x) = \frac{1}{M-1} \sum_{i=1}^{M} (f_i(x) - \mu(x))^2$ [S1].
-   **Training Loss:** $L_{MDSRN} = \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{M} (f_i(x_b) - y_b)^2$ [S1].

**Parameters**
-   **$M$ (Number of Members):** The number of member networks in the ensemble. Typical values are 3 or 5, balancing accuracy against parameter count [S1].
-   **$B$ (Batch Size):** The number of coordinate-value pairs in a training batch [S1].

**Edge Cases and Pitfalls**
-   **Homogenous Variance:** Using identical or too-similar decoders leads to spatially homogenous variance, which fails to distinguish challenging regions from easy ones [S1]. This is prevented by using completely separate MLPs for different members [S1].
-   **Training Time:** Training time scales with the number of decoder members $M$, as each member requires forward and backward passes [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_mdsrn(encoder, decoders, x):
    """
    Forward pass for MDSRN.
    Args:
        encoder: Shared feature grid encoder function E(x).
        decoders: List of M decoder functions D_i.
        x: Tensor of shape (B, 3) containing batch coordinates.
    Returns:
        mean_pred: Tensor of shape (B,)
        variance: Tensor of shape (B,)
        member_preds: Tensor of shape (B, M)
    """
    features = encoder(x)
    member_preds = []
    for i in range(len(decoders)):
        pred = decoders[i](features)
        member_preds.append(pred)
    # Stack predictions to shape (B, M)
    member_preds = stack(member_preds, dim=1)
    
    # Compute mean: mu(x) = (1/M) * sum_i f_i(x)
    mean_pred = sum(member_preds, dim=1) / len(decoders)
    
    # Compute unbiased variance: sigma^2(x) = (1/(M-1)) * sum_i (f_i(x) - mu(x))^2
    diff_sq = (member_preds - mean_pred) ** 2
    variance = sum(diff_sq, dim=1) / (len(decoders) - 1)
    
    return mean_pred, variance, member_preds

def compute_mdsrn_loss(x, y, encoder, decoders):
    """
    Compute the MDSRN training loss.
    Args:
        x: Tensor of shape (B, 3).
        y: Tensor of shape (B,) containing ground truth values.
    Returns:
        loss: Scalar tensor representing L_MDSRN.
    """
    _, _, member_preds = forward_mdsrn(encoder, decoders, x)
    # Expand y to shape (B, 1) for broadcasting
    y_expanded = y.unsqueeze(1)
    # Compute MSE for each member: (f_i(x) - y)^2
    mse_per_member = (member_preds - y_expanded) ** 2
    # Sum over members and batch, then divide by B
    loss = sum(mse_per_member) / x.shape[0]
    return loss
```

## Subtopics

### Adaptively Placed Multi-Grid Scene Representation Network (APMGSRN)
A feature grid SRN architecture that MDSRN can be applied to by sharing its encoder among multiple decoders [S1]. Not given in the sources.

### SRN+Linear
A variant of SRN [G]. Not given in the sources.

## Operating characteristics
-   **Parameter Efficiency:** MDSRN shares the feature grid encoder, avoiding the linear parameter scaling of Deep Ensemble (DE) methods [S1]. This allows for higher-resolution grids and larger individual decoder capacities within a fixed parameter budget [S1].
-   **Accuracy:** For the same total parameter count, an ensemble of fewer, larger member SRNs (enabled by sharing) often yields more accurate mean predictions than an ensemble of many smaller independent SRNs [S1].
-   **Training Time:** Training time scales linearly with the number of decoder members $M$, as each member requires independent forward and backward passes through its decoder [S1].
-   **Variance Quality:** Without additional regularization, the spatial pattern of variance may not always align with the actual error pattern [S1]. This limitation requires post-training confidence evaluation or additional regularization losses (e.g., RMDSRN) to mitigate [S1].
-   **Applicability:** Can be applied to state-of-the-art feature grid SRNs including APMGSRN, NGP, and fV-SRN [S1].

## Background
MDSRN was proposed to address the poor parameter scaling of Deep Ensemble (DE) methods in the context of Scene Representation Networks (SRNs) [S1]. The method was introduced in the paper "Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network" [S1]. It builds on the observation that the bottleneck for ensemble accuracy in SRNs is often the capacity of individual member networks, which is constrained by total parameter budgets [S1]. By sharing the feature grid encoder, MDSRN enables the use of larger, more accurate member decoders [S1].

## Sources
[S1] Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network, https://doi.org/10.1109/tvcg.2024.3456357, fetched 2026-10-26
