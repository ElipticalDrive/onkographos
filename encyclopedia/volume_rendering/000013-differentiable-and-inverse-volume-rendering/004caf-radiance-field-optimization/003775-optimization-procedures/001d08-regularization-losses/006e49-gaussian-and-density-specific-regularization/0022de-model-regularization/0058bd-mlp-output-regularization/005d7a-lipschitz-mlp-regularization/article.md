# Lipschitz MLP Regularization

Also called: Lipschitz Constant Regularization, Lipschitz Loss

## Overview
Lipschitz MLP Regularization is a technique applied to the scene manipulator MLP to ensure that interpolated latent codes yield plausible, visually natural deformations by bounding the Lipschitz constant of the network [S1]. It sets itself apart from standard weight decay or gradient penalty methods by explicitly parameterizing the layer-wise Lipschitz bounds as trainable constants, allowing the network to adapt its smoothness during optimization [S1].

## How it works
**Inputs and Outputs:**
- Input: The weights $W_l$ of the $l$-th layer in the scene manipulator MLP, and the set of trainable Lipschitz constants $\{c_l\}_{l=1}^L$ [S1].
- Output: Modified weights $\hat{W}_l$ that satisfy the Lipschitz constraint, and the scalar Lipschitz loss $L_{lip}$ [S1].

**Data Structures:**
- $W_l$: A matrix of shape $(N_{out}, N_{in})$ representing the weights of layer $l$ [G].
- $W_{lj}$: The $j$-th row of $W_l$, a vector of size $N_{in}$ [S1].
- $c_l$: A scalar trainable parameter for layer $l$ [S1].
- $L$: The total number of layers in the MLP [S1].

**Formulas:**
A function $f$ is $c$-Lipschitz if $\|f(w_1) - f(w_2)\|_p \leq c\|w_1 - w_2\|_p$ [S1]. For a network with $L$ layers and piecewise linear activation functions (e.g., ReLU), the global Lipschitz bound $c$ is approximated as the product of the layer-wise norms:
$$ c = \prod_{i=1}^L \|W_i\|_p $$
where $\|W_i\|_p$ is the induced matrix norm [S1]. To enforce this bound, the weights are modified using a trainable constant $c_l$ [S1]:
$$ \hat{W}_{lj} = W_{lj} \cdot \min\left(1, \frac{c_l}{\|W_{lj}\|_\infty}\right) $$
where $\|W_{lj}\|_\infty$ is the infinity norm (maximum absolute element for a row vector) of the $j$-th row of $W_l$ [S1]. The Lipschitz loss is defined as the product of the softplus of the trainable constants:
$$ L_{lip} = \prod_{l=1}^L \text{softplus}(c_l) $$
where $\text{softplus}(x) = \ln(1 + e^x)$ [S1].

**Parameters:**
- $\lambda_{lip}$: Hyper-parameter weight for the Lipschitz loss term in the scene manipulator objective [S1].
- $c_l$: Trainable scalar for each layer $l$, initialized to a small positive value or 1.0 [G].

**Steps:**
1. For each layer $l$ from 1 to $L$:
    a. Compute the infinity norm of each row $j$ of the weight matrix $W_l$: $n_{lj} = \|W_{lj}\|_\infty$ [S1].
    b. Compute the scaling factor for each row: $s_{lj} = \min(1, \frac{c_l}{n_{lj}})$ [S1].
    c. Update the weights: $\hat{W}_{lj} = W_{lj} \cdot s_{lj}$ [S1].
2. Compute the Lipschitz loss: $L_{lip} = \prod_{l=1}^L \text{softplus}(c_l)$ [S1].
3. Add $\lambda_{lip} L_{lip}$ to the total loss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def lipschitz_regularization(weights_list, c_list, lambda_lip):
    """
    weights_list: List of weight matrices W_l for each layer l.
    c_list: List of trainable Lipschitz constants c_l for each layer l.
    lambda_lip: Scalar weight for the Lipschitz loss.
    Returns: Modified weights list, Lipschitz loss value.
    """
    modified_weights = []
    lip_loss = 1.0
    
    for l, W_l in enumerate(weights_list):
        c_l = c_list[l]
        # W_l shape: (N_out, N_in)
        # Compute infinity norm for each row (max absolute value)
        row_norms = [max(abs(x) for x in row) for row in W_l]
        
        # Compute scaling factors: min(1, c_l / row_norm)
        scaling_factors = []
        for norm in row_norms:
            if norm == 0.0:
                scale = min(1.0, c_l) # Safe fallback [G]
            else:
                scale = min(1.0, c_l / norm)
            scaling_factors.append(scale)
        
        # Apply scaling to each row
        W_hat = [[W_l[i][j] * scaling_factors[i] for j in range(len(W_l[i]))] for i in range(len(W_l))]
        modified_weights.append(W_hat)
        
        # Compute softplus(c_l) = log(1 + exp(c_l))
        softplus_c = math.log(1.0 + math.exp(c_l))
        lip_loss *= softplus_c
        
    total_lip_loss = lambda_lip * lip_loss
    return modified_weights, total_lip_loss
```

**Edge Cases and Pitfalls:**
- If $\|W_{lj}\|_\infty = 0$, the division in the scaling factor is undefined. The implementation handles this by replacing 0 norms with 1.0 for division, effectively applying a scale of $\min(1, c_l)$, which is safe [G].
- The product of softplus terms can lead to vanishing gradients if $c_l$ are large negative numbers, but since $c_l$ are trainable and typically initialized to positive values, this is less likely. However, numerical stability of `exp(c_l)` should be considered [G].
- The approximation of the Lipschitz bound using the product of layer norms is valid for piecewise linear networks (e.g., ReLU) [S1]. It may not hold for other activation functions [S1].

## Subtopics

### Feature Repulsion and Probability Rejection
A mechanism to avoid sampling conflicts and feature oscillations at boundaries of adjacent local deformable regions by introducing a repulsion loss and truncating low-probability samples [S2, unofficial]. It sets itself apart by operating on interaction probability features rather than raw MLP weights, enforcing separation across local deformable spaces [S2, unofficial]. Choose it when dealing with multiple interacting deformable regions in a scene [S2, unofficial].
- **Definition:** Introduces a repulsion loss $L_{repuls}$ and probability rejection to handle boundary conflicts [S2, unofficial].
- **Formula:** $L_{repuls} = \text{ELU}(K - \|(M_i \odot M_j)(F_i - F_j)\|)$, where $K$ is a constant hyperparameter, $M_i, M_j$ are ground truth masks of rays $r_i, r_j$, and $F_i, F_j$ are the last-layer features of the interaction probability decoder [S2, unofficial].
- **Probability Rejection:** If the maximum deformable probability $P$ at sample $p$ is smaller than threshold $s$, select the background feature directly: $u = \arg\max_i \{P_i\}$ if $P_i \geq s$, else $-1$ [S2, unofficial].
- **Parameters:** $K$ (constant hyperparameter), $s$ (threshold for probability rejection) [S2, unofficial].
- **Steps:** During training, randomly select ray pairs and apply $L_{repuls}$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The regularization adds a linear pass over the weight matrices to compute norms and scaling factors, which is negligible compared to the forward/backward pass of the MLP [G].
- **Memory Complexity:** Requires storing the trainable constants $c_l$ for each layer, which is minimal [G].
- **Performance:** Improves the visual quality of interpolated deformations by ensuring smooth transitions between latent codes [S1].
- **Strengths:** Adapts the Lipschitz bound during training, allowing the network to learn the appropriate level of smoothness [S1].
- **Limitations:** The approximation of the Lipschitz bound is specific to piecewise linear activations [S1]. May not generalize to other network architectures or activation functions [G].
- **When to use:** When performing text-driven or latent code interpolation in deformable NeRFs to avoid unnatural deformations [S1].
- **When not to use:** When the network uses non-piecewise-linear activations or when interpolation is not a primary operation [G].

## Background
Introduced in FaceCLIPNeRF for text-driven 3D face manipulation [S1]. The method was introduced to address the issue that interpolated latent codes between learned codes often produce visually unnatural deformations [S1]. It builds on the idea that bounding the Lipschitz constant of the scene manipulator MLP ensures that small changes in latent codes result in small, controlled changes in the output, leading to more plausible deformations [S1].

## Sources
[S1] FaceCLIPNeRF: Text-driven 3D Face Manipulation using Deformable Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.00321, fetched 2026-10-29
[S2] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
