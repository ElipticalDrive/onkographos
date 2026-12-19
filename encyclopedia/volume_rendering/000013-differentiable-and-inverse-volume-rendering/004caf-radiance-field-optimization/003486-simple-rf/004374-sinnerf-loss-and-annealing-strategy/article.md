# SinNeRF Loss and Annealing Strategy

Also called: SinNeRF Total Loss and Annealing

## Overview
This method defines the composite objective function and its temporal scheduling for optimizing the SinNeRF radiance field [S1]. It balances global structural coherence with local high-frequency detail reconstruction during single-image NeRF training by decoupling supervision into distinct loss terms ($\mathcal{L}_{\text{cls}}$ and $\mathcal{L}_{\text{adv}}$) and annealing their weights inversely to the training stride [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Current training iteration $t$, total training iterations $T$, initial weights $\lambda_1, \lambda_2, \lambda_3$, and computed loss components $\mathcal{L}_{\text{pix}}$, $\mathcal{L}_{\text{geo}}$, $\mathcal{L}_{\text{adv}}$, $\mathcal{L}_{\text{cls}}$ [S1].
*   **Outputs:** Scalar total loss $\mathcal{L}_{\text{total}}$ for backpropagation [S1].

**Data Structures**
*   Loss weights: Scalar floats mapped to loss keys, updated linearly over the normalized iteration $t/T$ [S1].

**Formulas**
The total loss is defined as [S1]:
$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pix}} + \lambda_1 \mathcal{L}_{\text{geo}} + \lambda_2 \mathcal{L}_{\text{adv}} + \lambda_3 \mathcal{L}_{\text{cls}}
$$
Where:
*   $\mathcal{L}_{\text{pix}}$: Pixel-wise reconstruction loss [S1].
*   $\mathcal{L}_{\text{geo}}$: Geometric regularization loss [S1].
*   $\mathcal{L}_{\text{adv}}$: Adversarial loss for local texture guidance [S1].
*   $\mathcal{L}_{\text{cls}}$: Classification loss using DINO-ViT for global structure prior [S1].
*   $\lambda_1, \lambda_2, \lambda_3$: Time-dependent weighting factors [S1].

**Parameters**
*   Initial weights [S1]: $\lambda_1 = 8$, $\lambda_2 = 0.1$, $\lambda_3 = 0$.
*   Annealing targets [S1]: The source text contains a contradiction regarding the annealing direction: one paragraph states $\lambda_3$ decreases and $\lambda_2$ increases, while the implementation details explicitly state $\lambda_2$ decreases to $0$ and $\lambda_3$ increases to $0.1$ linearly [S1]. The schedule below follows the explicit numerical targets [S1].

**Algorithm**
1. Compute base losses $\mathcal{L}_{\text{pix}}$, $\mathcal{L}_{\text{geo}}$, $\mathcal{L}_{\text{adv}}$, $\mathcal{L}_{\text{cls}}$ for the current batch/patch [S1].
2. Calculate the annealing coefficient $\alpha = t / T$ [S1].
3. Update weights linearly [S1]:
   *   $\lambda_2(t) = 0.1 \times (1 - \alpha)$
   *   $\lambda_3(t) = 0.1 \times \alpha$
   *   $\lambda_1$ remains constant at $8$.
4. Compute $\mathcal{L}_{\text{total}}$ using the formula above [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sinnerf_loss(l_pix, l_geo, l_adv, l_cls, t, T):
    lambda_1 = 8.0
    lambda_2_init = 0.1
    lambda_3_init = 0.0
    lambda_3_target = 0.1

    alpha = min(max(t / T, 0.0), 1.0)
    
    lambda_2 = lambda_2_init * (1.0 - alpha)
    lambda_3 = lambda_3_init + (lambda_3_target - lambda_3_init) * alpha
    
    l_total = l_pix + (lambda_1 * l_geo) + (lambda_2 * l_adv) + (lambda_3 * l_cls)
    
    return l_total
```

**Edge Cases and Pitfalls**
*   **Stride Dependency:** The annealing strategy is coupled with the sampling stride [S1]. Early training uses large strides covering major regions, justifying high $\lambda_3$ [S1]. Late training uses small strides for high-frequency details, requiring high $\lambda_2$ [S1].
*   **Zero Weighting:** At $t=0$, $\lambda_3=0$, meaning no global structure prior is applied initially [S1]. At $t=T$, $\lambda_2=0$, meaning adversarial texture guidance is dropped [S1]. Ensure the respective loss terms are computed even if their weight is zero to avoid graph errors, or conditionally skip computation if performance is critical [G].

## Subtopics

### Sigmoid Narrowing Factor
A technique used in related Visual Error Tomography (VET) frameworks to transition the alpha renderer to traditional depth testing [S2]. It uses a sigmoid narrowing factor $f$ to control the smoothness of this transition [S2]. Large values of $f$ cause abrupt changes during training, impacting quality [S2]. The recommended value is $f = 0.01$ [S2]. On the Redwood Chair scene, switching after 400 epochs (final at 600) with $f=10^{-2}$ yields an LPIPS of 0.186, compared to 0.200 for $f=100$ and 0.191 for $f=10^{-3}$ [S2].

## Operating characteristics
*   **Complexity:** The addition of $\mathcal{L}_{\text{cls}}$ (DINO-ViT) and $\mathcal{L}_{\text{adv}}$ (Discriminator) significantly increases computational cost per iteration compared to standard NeRF, requiring resizing patches to $224 \times 224$ for DINO-ViT [S1].
*   **Performance:** The annealing strategy allows the model to first capture global geometry and then refine textures [S1].
*   **Limitations:** The method relies on the availability of a pre-trained DINO-ViT and a GAN discriminator, increasing memory footprint and implementation complexity [S1].

## Background
SinNeRF was introduced to train Neural Radiance Fields on complex scenes from a single image [S1]. The method builds on the original NeRF architecture [S1].

## Sources
[S1] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
[S2] VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering, https://doi.org/10.1145/3610548.3618212, fetched 2026-10-26
