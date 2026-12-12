# Fast Per-subject Fine-tuning
## Overview
Fast Per-subject Fine-tuning is a compensation strategy that addresses artifacts and imperfections in novel view synthesis for unseen persons by fine-tuning specific network parameters after an initial generalizable training phase [S1]. It treats the network optimized on a diverse set of performers as an initialization state, allowing rapid adaptation to a new subject's specific appearance and geometry using sparse input views [S1]. Unlike full re-optimization, this approach freezes the feature blending network and only optimizes the deformation field and the generalizable neural radiance field [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse multi-view images of an unseen subject (performer) across time frames [S1].
*   **Output:** Refined parameters for the deformation field ($MLP_d$) and the generalizable neural radiance field ($\Phi$) [S1].

**Data Structures:**
The method builds on the architecture from [Dynamic and Deformable Fields](11366-dynamic-and-deformable-fields.md) [G]. The core components are:
1.  **Deformation Field ($MLP_d$):** Maps canonical coordinates to dynamic coordinates to handle motion [S1].
2.  **Generalizable Neural Radiance Field ($\Phi$):** Maps encoded coordinates to density and color features [S1].
3.  **Feature Blending Network ($MLP_B$):** Blends features from different views or time steps to recover texture information [S1].

**Numbered Steps:**
1.  **Generalizable Pre-training:** Train the network on a dataset comprising various subjects/performers to learn common representations of human geometry and appearance [S1].
2.  **Freezing:** Freeze the parameters of the feature blending network ($MLP_B$) [S1]. The network retains the generalizable blending logic learned from the diverse training set [S1].
3.  **Initialization:** For a new, unseen subject, initialize the deformation field ($MLP_d$) and the generalizable neural radiance field ($\Phi$) with the weights obtained from the pre-training phase [S1].
4.  **Per-subject Optimization:** Optimize only the parameters of $MLP_d$ and $\Phi$ using the sparse input views of the unseen subject [S1]. Gradients are backpropagated through the volumetric rendering integral to update these networks, adapting the model to the subject's unique details and correcting artifacts caused by view sparsity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import copy as std_copy

def copy_params(src_dict):
    """Returns a deep copy of parameter dictionaries."""
    return {k: std_copy.deepcopy(v) for k, v in src_dict.items()}

def adam_update(params, state_dict, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    """Performs one Adam optimizer step on a list of parameter tensors."""
    for p in params:
        if p.grad is None: continue
        g = p.grad
        if p not in state_dict:
            state_dict[p] = {'m': zero_like(p), 'v': zero_like(p)}
        m, v = state_dict[p]['m'], state_dict[p]['v']
        m = m * beta1 + g * (1 - beta1)
        v = v * beta2 + g * g * (1 - beta2)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (v_hat.sqrt() + eps)
    return state_dict

def render_scene(cameras, W_d, Phi, W_B, rays):
    """Samples rays, queries deformation and radiance fields, blends features, and composites colors."""
    # Standard volumetric rendering: sample points, compute sigma/c, blend with MLP_B, alpha composite
    return rendered_images

def compute_mse(pred, target):
    """Computes mean squared error between predicted and target images."""
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

def fast_per_subject_finetuning(unseen_subject_images, cameras, pretrained_weights, num_epochs=100, lr=1e-4):
    # Initialize parameters with pre-trained weights
    W_d = copy_params(pretrained_weights['W_d'])
    Phi = dict(pretrained_weights['Phi'])
    W_B = pretrained_weights['W_B']  # Will be frozen

    # Freeze MLP_B parameters (no gradient updates)
    for p in W_B.values():
        p.requires_grad = False

    # Define optimizer state for only W_d and Phi
    optimizer_state = {}
    trainable_params = list(W_d.values()) + list(Phi.values())

    for epoch in range(1, num_epochs + 1):
        # Zero gradients
        for p in trainable_params:
            if p.grad is not None: p.grad = zero_like(p)

        # Render images using current W_d, Phi, and frozen W_B
        rendered_images = render_scene(cameras, W_d, Phi, W_B, unseen_subject_images)

        # Compute loss against ground truth
        loss = compute_mse(rendered_images, unseen_subject_images)

        # Backpropagate
        loss.backward()

        # Update only W_d and Phi
        optimizer_state = adam_update(trainable_params, optimizer_state, lr, epoch)

    return W_d, Phi
```

**Edge Cases and Pitfalls:**
*   **View Sparsity Artifacts:** Sparse input views may cause artifacts and loss of high-frequency details, which this fine-tuning step specifically compensates for [S1].

## Subtopics

### [Meta-learning Pretraining for Portrait NeRF](13404-meta-learning-pretraining-for-portrait-nerf.md)
A meta-learning approach to pretrain a NeRF model parameter $\theta_p^*$ that can easily adapt to capturing an unseen subject’s appearance and geometry by learning common representations (head geometry, occlusion) from a dataset of subjects.

## Operating characteristics
*   **Time Complexity:** Significantly faster than full re-training because only a subset of parameters ($MLP_d$ and $\Phi$) are updated, while $MLP_B$ remains frozen [S1].
*   **Memory Complexity:** Requires storing the pre-trained weights and the gradients for $MLP_d$ and $\Phi$ only [S1].
*   **Strengths:** Effectively reduces artifacts and recovers high-frequency details that are lost due to sparse input views by leveraging generalizable knowledge from diverse subjects [S1].
*   **Limitations:** Performance depends heavily on the diversity and quality of the generalizable pre-training dataset [S1]. It is designed for human subjects/performers where motion and appearance variations are modeled by the deformation field [S1].

## Background
The method was introduced in "HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs" [S1]. It addresses the limitation that standard NeRF training on sparse inputs for unseen individuals results in artifacts and lack of high-frequency details [S1]. The approach is inspired by image-based rendering methods, noting that texture information can be recovered from adjacent input views, but uses neural networks for refinement [S1].

## Sources
[S1] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
