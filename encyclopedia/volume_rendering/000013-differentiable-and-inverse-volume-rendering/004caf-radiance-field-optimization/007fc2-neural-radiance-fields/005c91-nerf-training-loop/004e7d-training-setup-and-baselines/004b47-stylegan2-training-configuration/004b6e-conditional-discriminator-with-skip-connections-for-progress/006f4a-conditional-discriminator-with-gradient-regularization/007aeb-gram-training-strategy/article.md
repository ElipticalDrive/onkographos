# GRAM Training Strategy
Also called: GRAM GAN loss
## Overview
The GRAM training strategy is a specific optimization procedure for Generative Radiance Manifolds (GRAM) that combines non-saturating adversarial loss with R1 gradient regularization [S1]. It addresses the instability of training 3D-aware generative models by optionally adding a pose regularization term to prevent geometric artifacts, such as convex objects becoming concave, which can occur due to sensitivity to random initialization [S1]. It builds on [Conditional Discriminator with Gradient Regularization](21815-conditional-discriminator-with-gradient-regularization.md) by specifying the exact loss functions, parameters, and architectural additions (pose branch) required for the GRAM implementation [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Latent codes $z \sim p_z$, camera poses $\theta \sim p_\theta$, real images $I \sim p_{real}$ with ground truth poses $\hat{\theta}$, and hyperparameters $\lambda$ (R1 weight) [S1].
*   **Outputs:** Updated weights for the Generator $G$ (manifold predictor $M$ and radiance generator $\Phi$) and Discriminator $D$ [S1].

**Data Structures**
*   **Discriminator $D$:** A CNN structure identical to that used in StyleGAN2 [11] (as cited in [S1]). It includes an additional output branch $D_p$ that predicts the camera pose [S1].
*   **Generator $G$:** Takes $z$ and $\theta$ to generate image $I_{gen} = G(z, \theta)$ [S1].

**Parameters**
*   **Generator Learning Rate:** $2 \times 10^{-5}$ [S1].
*   **Discriminator Learning Rate:** $2 \times 10^{-4}$ [S1].
*   **Optimizer:** Adam [S1].
*   **R1 Regularization Weight ($\lambda$):** Not given in the sources [S1].
*   **Hardware:** 8 NVIDIA Tesla V100 GPUs with 32GB memory [S1].

**Formulas**
The total loss consists of the adversarial loss and an optional pose regularization term [S1].

1.  **Adversarial Loss ($L_{adv}$):**
    Uses the non-saturating GAN formulation with R1 regularization [S1]:
    $$
    L(D, G) = \mathbb{E}_{z \sim p_z, \theta \sim p_\theta} [f(D(G(z, \theta)))] + \mathbb{E}_{I \sim p_{real}} [f(-D(I)) + \lambda ||\nabla_D(I)||^2]
    $$
    Where $f(u) = \log(1 + \exp(u))$ is the Softplus function [S1]. The term $||\nabla_D(I)||^2$ denotes the squared L2 norm of the gradient of the discriminator output with respect to the real image input $I$ [S1].

2.  **Pose Regularization Loss ($L_{pose}$):**
    Optional term to enforce geometric consistency [S1]:
    $$
    L_{pose} = \mathbb{E}_{z \sim p_z, \theta \sim p_\theta} ||D_p(G(z, \theta)) - \theta||^2 + \mathbb{E}_{I \sim p_{real}} ||D_p(I) - \hat{\theta}||^2
    $$
    Where $D_p$ is the pose-prediction branch of the discriminator, $\theta$ is the ground truth pose, and $\hat{\theta}$ is the ground truth pose for the real image $I$ [S1].

**Numbered Steps**
1.  Sample a batch of latent codes $z$ from $p_z$ and camera poses $\theta$ from $p_\theta$ [S1].
2.  Generate images $I_{gen} = G(z, \theta)$ using the generator [S1].
3.  Sample real images $I$ from the training dataset $p_{real}$ [S1].
4.  Compute the discriminator loss $L_D$ using the adversarial loss formula, including the R1 penalty on real images [S1].
5.  Update discriminator weights $D$ using Adam with learning rate $2 \times 10^{-4}$ [S1].
6.  Compute the generator loss $L_G$. This includes the adversarial term $f(D(G(z, \theta)))$ and, if enabled, the pose regularization term $L_{pose}$ [S1].
7.  Update generator weights $G$ (including $M$ and $\Phi$) using Adam with learning rate $2 \times 10^{-5}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gram_training_step(generator, discriminator, pose_branch, real_images, real_poses, 
                       latent_batch, pose_batch, lambda_r1, optimizer_D, optimizer_G):
    """
    One step of GRAM training.
    """
    # 1. Generate fake images
    fake_images = generator(latent_batch, pose_batch)
    
    # 2. Discriminator Forward Pass
    fake_scores = discriminator(fake_images)
    real_scores = discriminator(real_images)
    
    # 3. Compute R1 Gradient Penalty
    grad_real = compute_gradient(discriminator, real_images)
    r1_penalty = lambda_r1 * mean(square(grad_real))
    
    # 4. Adversarial Loss (Non-saturating with Softplus)
    fake_adv_loss = softplus(fake_scores)
    real_adv_loss = softplus(-real_scores)
    
    loss_D = mean(real_adv_loss) + mean(fake_adv_loss) + r1_penalty
    
    # 5. Update Discriminator
    optimizer_D.zero_grad()
    loss_D.backward()
    optimizer_D.step()
    
    # 6. Generator Forward Pass
    fake_scores_gen = discriminator(fake_images)
    
    # 7. Adversarial Loss for Generator
    adv_loss_G = mean(softplus(fake_scores_gen))
    
    # 8. Pose Regularization Loss (Optional)
    fake_poses_pred = pose_branch(fake_images)
    real_poses_pred = pose_branch(real_images)
    
    pose_loss_G = mean(square(fake_poses_pred - pose_batch))
    pose_loss_D_term = mean(square(real_poses_pred - real_poses))
    
    pose_loss = pose_loss_G + pose_loss_D_term
    
    # Total Generator Loss
    loss_G = adv_loss_G + pose_loss
    
    # 9. Update Generator
    optimizer_G.zero_grad()
    loss_G.backward()
    optimizer_G.step()
    
    return loss_D, loss_G

def softplus(u):
    return log(1 + exp(u))

def compute_gradient(model, input_img):
    # Compute gradient of model output w.r.t input_img
    # Requires requires_grad=True on input_img
    model.zero_grad()
    output = model(input_img)
    grad = gradient(outputs=output, inputs=input_img, grad_outputs=ones_like(output), create_graph=True)
    return grad
```

**Edge Cases and Pitfalls**
*   **Geometric Artifacts:** Training with only adversarial loss is sensitive to random initialization, potentially causing convex objects to become concave [S1]. This is mitigated by adding $L_{pose}$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Trained on 8 NVIDIA Tesla V100 GPUs with 32GB memory [S1].
*   **Strengths:** Produces high-quality images with fine details and maintains strong visual 3D consistency for thin structures (e.g., hair, whiskers) [S1]. Allows explicit control of camera viewpoint [S1].
*   **Limitations:** Sensitive to initialization without pose regularization [S1].
*   **When to use:** When training GRAM models and geometric consistency of convex objects is a concern [S1].
*   **When not to use:** If computational resources are limited (requires 8 V100s) or if pose conditioning is not required [S1].

## Background
The GRAM training strategy was introduced in the paper "GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation" [S1]. It was developed to enable 3D-aware image generation with explicit camera control [S1]. The method builds upon the StyleGAN2 discriminator architecture [11] and incorporates R1 regularization [39] to stabilize training [S1]. The specific issue of convex-to-concave geometry artifacts was identified during the development of the GRAM model [S1].

## Sources
[S1] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27
