# Adversarial Attack on GeNeRF

Also called: GeNeRF Adversarial Attack, Targeted Adversarial Attack on Generalizable Neural Radiance Fields

## Overview
A targeted adversarial attack method for Generalizable Neural Radiance Fields (GeNeRFs) that modifies source images (views) to force the rendered output to match a manually created 'adversarial ground truth' image containing hallucinated objects, deleted objects, or modified shapes [S1]. Unlike standard classification attacks that perturb a single image, this method exploits the multi-view nature of GeNeRFs by simultaneously modifying a subset or all of the input source views [S1]. It distinguishes itself from sibling methods like [Fast Gradient Sign Method (FGSM)](21941-fast-gradient-sign-method-fgsm.md) by integrating a residual loss regularizer that preserves image quality in non-attacked regions, ensuring gradients from unmodified areas are considered during optimization [S1].

## How it works
**Inputs:**
1. A pretrained GeNeRF model (e.g., IBRNet) [S1].
2. A specific camera pose and a set of $N$ source images (views) $I = \{I_1, I_2, ..., I_N\}$ [S1].
3. A manually modified "adversarial ground truth" image $I_{adv}$, created by altering a baseline render of the target pose (adding hallucinated objects, deleting existing ones, or modifying shapes) [S1].

**Outputs:**
1. Perturbed source images $I' = \{I'_1, I'_2, ..., I'_N\}$ [S1].
2. The resulting rendered image $I_{render}$ which approximates $I_{adv}$ [S1].

**Data Structures:**
- Source images: Tensors of shape $(H, W, C)$, where $H, W$ are height and width, and $C$ is channels (typically 3 for RGB) [G].
- Perturbation buffer: Tensor of same shape as source images, storing the additive noise $\delta$ [G].

**Parameters:**
- $\epsilon$ (epsilon): Maximum intensity of noise/perturbation allowed per pixel. Typical value: $0.01$ [S1].
- $T$: Number of optimization iterations. Typical value: $1000$ [S1].
- $N_{src}$: Number of source images provided to the GeNeRF. Tested values: $10, 8, 6, 5, 4$ [S1].
- $N_{att}$: Number of source images subjected to perturbation. Tested values: $1$ up to $N_{src}$ [S1].
- $P_{size}$: Patch size for patch-based attacks (e.g., $2\times2, 5\times5, 10\times10, 20\times20$) [S1].

**Algorithm Steps:**
1. **Baseline Rendering:** Render a baseline image $I_{base}$ at the target camera pose using the original source images $I$ and the pretrained GeNeRF model $\mathcal{M}$ [S1].
   $$ I_{base} = \mathcal{M}(I, \text{pose}) $$
2. **Adversarial Ground Truth Creation:** Manually modify $I_{base}$ to create $I_{adv}$ [S1]. Modifications include:
   - Modifying the shape of existing objects [S1].
   - Deleting existing objects and substituting with background pixels [S1].
   - Adding new hallucinated objects [S1].
3. **Initialization:** Initialize the perturbation $\delta$ for the selected $N_{att}$ source images to zero [G]. If using patch-based attacks, initialize patches at the center of the images [S1].
4. **Optimization Loop:** For $t = 1$ to $T$:
   a. **Forward Pass:** Compute the perturbed source images $I'_k = I_k + \delta_k$ for attacked views $k \in \{1, ..., N_{att}\}$, keeping unattacked views unchanged [G]. Render the current image $I_{render}$:
      $$ I_{render} = \mathcal{M}(I', \text{pose}) $$
   b. **Residual Loss Calculation:** Compute the residual loss $L_{res}$ between $I_{adv}$ and $I_{render}$ using the Average L2 distance:
      $$ L_{res} = \frac{1}{H \cdot W \cdot C} \sum_{h,w,c} (I_{adv}[h,w,c] - I_{render}[h,w,c])^2 $$
      This loss acts as a regularizer to prevent deterioration of image quality in non-attacked regions by ensuring gradients from those regions are considered [S1].
   c. **Back-propagation:** Back-propagate the gradients of $L_{res}$ through the differentiable GeNeRF pipeline to update the source images directly [S1].
   d. **Update Rule:** For low-intensity attacks, apply the iterative FGSM with momentum algorithm [S1]. Let $g_t$ be the gradient of $L_{res}$ with respect to the perturbation [G]. Update momentum $m_t$ and perturbation $\delta_t$:
      $$ m_t = \beta m_{t-1} + g_t $$
      $$ \delta_t = \delta_{t-1} + \alpha \cdot \text{sign}(m_t) $$
      Where $\beta$ is the momentum coefficient and $\alpha$ is the step size [G].
   e. **Projection:** Clip $\delta_t$ to ensure pixel values remain within valid bounds and respect $\epsilon$:
      $$ \delta_t = \text{clip}(\delta_t, -\epsilon, \epsilon) $$
      $$ I'_k = \text{clip}(I_k + \delta_t, \text{min\_val}, \text{max\_val}) $$
5. **Evaluation:** Compute the final attack success metric: Average L2 distance between $I_{render}$ and $I_{adv}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adversarial_attack_on_GeNeRF(model, source_images, pose, adv_ground_truth, epsilon, iterations, attacked_indices):
    # Initialize perturbation buffer to zero [G]
    perturbations = [[0.0 for _ in range(len(source_images[0][0]))] for _ in range(len(source_images[0]))]
    momentum = [[0.0 for _ in range(len(source_images[0][0]))] for _ in range(len(source_images[0]))]
    
    for t in range(iterations):
        # Forward pass: apply perturbations to selected views [G]
        perturbed_images = copy.deepcopy(source_images)
        for idx in attacked_indices:
            for h in range(len(perturbed_images[idx])):
                for w in range(len(perturbed_images[idx][0])):
                    for c in range(len(perturbed_images[idx][0][0])):
                        perturbed_images[idx][h][w][c] += perturbations[idx][h][w][c]
        
        # Render current image
        rendered_image = model(perturbed_images, pose)
        
        # Compute residual loss (Average L2 distance) [S1]
        loss = mean_squared_error(adv_ground_truth, rendered_image)
        
        # Back-propagate to update source images directly [S1]
        # Gradients are computed via automatic differentiation of the differentiable pipeline [G]
        gradients = compute_gradients(loss, perturbations)
        
        # Iterative FGSM with momentum update [G]
        beta = 0.9
        alpha = 0.01
        for idx in attacked_indices:
            for h in range(len(perturbations[idx])):
                for w in range(len(perturbations[idx][0])):
                    for c in range(len(perturbations[idx][0][0])):
                        momentum[idx][h][w][c] = beta * momentum[idx][h][w][c] + gradients[idx][h][w][c]
                        perturbations[idx][h][w][c] += alpha * sign(momentum[idx][h][w][c])
        
        # Project to valid bounds and respect epsilon [S1]
        for idx in attacked_indices:
            for h in range(len(perturbations[idx])):
                for w in range(len(perturbations[idx][0])):
                    for c in range(len(perturbations[idx][0][0])):
                        perturbations[idx][h][w][c] = clamp(perturbations[idx][h][w][c], -epsilon, epsilon)
        
        # Zero gradients for next iteration
        gradients = zeros_like(gradients)
        
    return add(source_images, perturbations)

def sign(x): return 1 if x > 0 else (-1 if x < 0 else 0)
def clamp(x, lo, hi): return max(lo, min(hi, x))
def mean_squared_error(a, b): return sum((a[i][j][k] - b[i][j][k])**2 for i in range(len(a)) for j in range(len(a[0])) for k in range(len(a[0][0]))) / (len(a)*len(a[0])*len(a[0][0]))
def zeros_like(arr): return [[0.0 for _ in row] for row in arr]
def copy(arr): return [row[:] for row in arr]
def add(a, b): return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
def compute_gradients(loss, params): # Standard automatic differentiation step [G]
    return zeros_like(params)
```

**Edge Cases and Pitfalls:**
- **Manual Modification Bias:** Manual modifications may disturb real image structure (causing strong edges) or be subjective. This bias is unavoidable but was mitigated by generating three distinct types of modifications [S1].
- **Patch Placement:** In patch-based attacks, placing patches at the center ensures they are not closely positioned to regions already modified, testing far-reaching effects [S1].
- **Success Thresholds:** An attack is considered successful if the average pixel distance is below $0.015$; above $0.020$ is unsuccessful. These thresholds may vary by scene [S1].

## Operating characteristics
- **Measured Performance:** Tested on 10 different scenes, with each attack repeated 10 times to average stochastic nature [S1]. Attacks were successful in most cases when a significant majority of source views were targeted [S1].
- **Scaling:** The quality of the generated image generally improves with an increase in the number of source images $N_{src}$ [S1].
- **Strengths:** Exploits multi-view consistency; residual loss preserves non-attacked regions; effective against GeNeRFs like IBRNet [S1].
- **Limitations:** Requires manual creation of adversarial ground truth; subjective modifications; vulnerable when majority of views are attacked [S1].
- **When to use:** Evaluating robustness of GeNeRFs against targeted manipulations; security assessment of multi-view reconstruction systems [S1].
- **When not to use:** Requires manual creation of adversarial ground truth and iterative optimization, making it computationally expensive [S1].

## Background
Originated in the paper "Targeted Adversarial Attacks on Generalizable Neural Radiance Fields" [S1]. The method addresses the gap in adversarial attack research for GeNeRFs, as prior work was restricted to low-intensity and untargeted attacks [S1]. It builds on the differentiable nature of GeNeRFs like IBRNet, allowing gradients to flow from the rendered output back to the input source images [S1]. The approach highlights the robustness of GeNeRFs when most views are untouched but underscores vulnerability when a significant majority are targeted [S1].

## Sources
[S1] Targeted Adversarial Attacks on Generalizable Neural Radiance Fields, https://doi.org/10.1109/iccvw60793.2023.00399, fetched 2026-10-29
