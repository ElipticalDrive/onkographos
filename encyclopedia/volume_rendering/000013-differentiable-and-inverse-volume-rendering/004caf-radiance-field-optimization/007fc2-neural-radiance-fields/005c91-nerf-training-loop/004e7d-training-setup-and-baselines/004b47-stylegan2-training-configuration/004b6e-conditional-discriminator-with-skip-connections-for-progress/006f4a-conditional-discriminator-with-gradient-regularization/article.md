# Conditional Discriminator with Gradient Regularization

Also called: CoRF Discriminator, Ladv Loss

## Overview
A conditional discriminator used in the Controllable Radiance Fields (CoRF) framework for dynamic face synthesis, which integrates camera pose and motion features into the adversarial training loop [S1]. It distinguishes itself from standard discriminators by explicitly conditioning on semantic controls (pose $\xi$ and motion $m$) and employing a non-saturating loss with a gradient penalty to stabilize training of the generative model [S1].

## How it works
The discriminator $D$ evaluates the realism of synthesized images $I_0$ against real images $I$, conditioned on camera pose $\xi$ and motion feature $m$ [S1]. This conditioning ensures the generated content adheres to the desired dynamic and viewpoint constraints [S1].

**Inputs and Outputs:**
*   **Inputs:**
    *   $I_0$: A synthesized image from the generator $G$ [S1].
    *   $I$: A real training image [S1].
    *   $\xi$: Camera pose vector [S1].
    *   $m$: Motion feature vector [S1].
*   **Outputs:**
    *   Scalar discriminator logits for $D(I_0, \xi, m)$ and $D(I)$ [S1].

**Data Structures:**
*   **Discriminator $D$:** A neural network following the conditional strategy of StyleGAN2-ADA [S1].
*   **Motion Feature $m$:** Extracted from training data using an external method [12] and embedded into a layered latent motion space [S1].
*   **Pose $\xi$:** Estimated camera pose parameters associated with the training image [S1].

**Numbered Steps:**
1.  **Sample Data:** Randomly sample a real training image $I$ from the real data distribution $p_{real}$ [S1].
2.  **Extract Controls:** Obtain the corresponding estimated camera pose $\xi$ and motion feature $m$ for the sampled image $I$ from the training data [S1].
3.  **Synthesize:** Generate a corresponding image $I_0$ using the generator $G$, conditioned on the same pose $\xi$ and motion feature $m$ [S1].
4.  **Evaluate Discriminator:** Compute the discriminator logits for the real image $D(I)$ and the synthesized image $D(I_0, \xi, m)$ [S1].
5.  **Compute Loss:** Calculate the adversarial loss $L_{adv}$ using the non-saturating formulation with gradient regularization [S1].

**Formulas:**
The adversarial loss $L_{adv}$ is defined as [S1]:

$$
L_{adv} = \mathbb{E}_{I_0 \sim p_{syn}, m \sim p_m, \xi \sim p_\xi}[f(D(I_0, \xi, m))] + \mathbb{E}_{I \sim p_{real}}[f(-D(I)) + \lambda \|\nabla_D(I)\|_2]
$$

Where:
*   $f(u) = -\log(1 + \exp(-u))$ is the non-saturating loss function [S1].
*   $p_{syn}$ is the distribution of synthesized images [S1].
*   $p_m$ and $p_\xi$ are the distributions over motion vectors and pose, respectively [S1].
*   $\lambda$ is the gradient regularization weight [S1].
*   $\|\nabla_D(I)\|_2$ is the gradient penalty term applied to the discriminator with respect to the real image input $I$ [S1].

**Parameters:**
*   **$\lambda$ (Gradient Regularization Weight):** Coefficient for the gradient penalty term. The exact numerical value is not explicitly stated in the text, but it follows the standard gradient regularization approach referenced as [30] [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The use of $-\log(1 + \exp(-u))$ avoids saturation for positive logits, which is numerically more stable than the saturating formulation when $D$ outputs large positive values for real images [G].
*   **Conditioning Consistency:** The motion features and pose must be accurately estimated for real images to ensure the discriminator learns the correct conditional mapping [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def conditional_discriminator_loss(D, G, real_images, poses, motion_features, lambda_grad):
    """
    Computes the conditional adversarial loss with gradient regularization.
    
    Args:
        D: Discriminator network.
        G: Generator network.
        real_images: Tensor of real images I ~ p_real.
        poses: Tensor of camera poses xi.
        motion_features: Tensor of motion features m.
        lambda_grad: Gradient regularization weight lambda.
        
    Returns:
        loss: Scalar loss value.
    """
    # Step 3: Synthesize images conditioned on pose and motion
    synthesized_images = G(motion_features, poses)
    
    # Step 4: Evaluate Discriminator
    logits_syn = D(synthesized_images, poses, motion_features)
    logits_real = D(real_images)  # Formula notation D(I)
    
    # Step 5: Compute Loss
    # f(u) = -log(1 + exp(-u))
    loss_syn = -torch.log(1 + torch.exp(-logits_syn)).mean()
    loss_real = -torch.log(1 + torch.exp(logits_real)).mean()
    
    # Gradient Regularization: lambda * ||grad_D(I)||_2
    real_images.requires_grad_(True)
    logits_real_grad = D(real_images)
    grad_real = torch.autograd.grad(
        outputs=logits_real_grad.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    grad_penalty = (grad_real.view(grad_real.size(0), -1).norm(2, dim=1)).mean()
    
    return loss_syn + loss_real + lambda_grad * grad_penalty
```

## Subtopics

### [GRAM Training Strategy](24551-gram-training-strategy.md)
The GRAM training strategy is a specific optimization procedure for Generative Radiance Manifolds (GRAM) that combines non-saturating adversarial loss with R1 gradient regularization. It addresses the instability of training 3D-aware generative models by optionally adding a pose regularization term to prevent geometric artifacts, such as convex objects becoming concave, which can occur due to sensitivity to random initialization. It builds on [Conditional Discriminator with Gradient Regularization](21815-conditional-discriminator-with-gradient-regularization.md) by specifying the exact loss functions, parameters, and architectural additions (pose branch) required for the GRAM implementation.

## Operating characteristics
*   **Time Complexity:** Dominated by the forward pass of the discriminator and generator, plus the backward pass for the gradient penalty term, which requires an additional forward-backward pass to compute $\nabla_D(I)$ [S1].
*   **Memory Complexity:** Standard for GAN training [G].
*   **Strengths:** The conditional nature allows for precise control over 3D-aware face dynamics (pose and motion) [S1]. The non-saturating loss and gradient regularization help stabilize training, which is critical for high-resolution image synthesis [S1].
*   **Limitations:** Relies on accurate estimation of motion features and pose from training data [S1]. The specific value of $\lambda$ is not tuned in the text, relying on external references [S1].

## Background
This method is part of the Controllable Radiance Fields (CoRF) framework for dynamic face synthesis, introduced in 2022 [S1]. It builds upon the StyleGAN2-ADA architecture for conditional generation and incorporates gradient regularization, a technique popularized in prior GAN literature (referenced as [30] in the source) [S1]. The approach addresses the challenge of synthesizing realistic, dynamic 3D faces with controllable motion and viewpoint [S1].

## Sources
[S1] Controllable Radiance Fields for Dynamic Face Synthesis, https://doi.org/10.1109/3dv57658.2022.00075, fetched 2026-10-29
