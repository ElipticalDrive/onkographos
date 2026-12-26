# Fast Per-subject Fine-tuning
## Overview
Fast Per-subject Fine-tuning is a compensation strategy that addresses artifacts and imperfections in novel view synthesis for unseen persons by fine-tuning specific network parameters after an initial generalizable training phase [S1]. It treats the network optimized on a diverse set of performers as an initialization state, allowing rapid adaptation to a new subject's specific appearance and geometry using sparse input views [S1]. Unlike full re-optimization, this approach freezes the feature blending network and only optimizes the deformation field and the generalizable neural radiance field [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse multi-view images of an unseen subject (performer) across time frames [S1].
*   **Output:** Refined parameters for the deformation field ($MLP_d$) and the generalizable neural radiance field ($\Phi$) [S1].

**Data Structures:**
The method builds on the architecture from [Dynamic and Deformable Fields](11366-dynamic-and-deformable-fields.md) [G]. The core components are:
1.  **Deformation Field ($MLP_d$):** Optimized during fine-tuning to adapt to the unseen subject [S1].
2.  **Generalizable Neural Radiance Field ($\Phi$):** Maps encoded coordinates to density and color features [S1].
3.  **Feature Blending Network ($MLP_B$):** Blends features from different views or time steps to recover texture information [S1].

**Numbered Steps:**
1.  **Generalizable Pre-training:** Train the network on a dataset comprising various subjects/performers to learn common representations of human geometry and appearance [S1].
2.  **Freezing:** Freeze the parameters of the feature blending network ($MLP_B$) [S1]. The network retains the generalizable blending logic learned from the diverse training set [S1].
3.  **Initialization:** For a new, unseen subject, initialize the deformation field ($MLP_d$) and the generalizable neural radiance field ($\Phi$) with the weights obtained from the pre-training phase [S1].
4.  **Per-subject Optimization:** Optimize only the parameters of $MLP_d$ and $\Phi$ using the sparse input views of the unseen subject [S1]. Gradients are backpropagated through the volumetric rendering integral to update these networks, adapting the model to the subject's unique details and correcting artifacts caused by limited training data and identity diversity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zero_like(x):
    """Returns a tensor of zeros with the same shape as x."""
    return [0] * len(x)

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
        p[:] = p - lr * m_hat / (v_hat.sqrt() + eps)
    return state_dict

def fast_per_subject_finetuning(unseen_subject_images, cameras, pretrained_weights, num_epochs=100, lr=1e-4):
    # Initialize parameters with pre-trained weights
    W_d = {k: v for k, v in pretrained_weights['W_d'].items()}
    Phi = {k: v for k, v in pretrained_weights['Phi'].items()}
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

        # Standard volumetric rendering from [Dynamic and Deformable Fields]
        rendered_images = render_scene(cameras, W_d, Phi, W_B, unseen_subject_images)

        # Compute loss against ground truth
        loss = sum((pred - target) ** 2 for pred, target in zip(rendered_images, unseen_subject_images)) / len(rendered_images)

        # Backpropagate
        loss.backward()

        # Update only W_d and Phi
        optimizer_state = adam_update(trainable_params, optimizer_state, lr, epoch)

    return W_d, Phi
```

**Edge Cases and Pitfalls:**
*   **Limited Data Artifacts:** Limited training data along with diversity among different identities and scenes can cause artifacts and imperfections, which this fine-tuning step specifically compensates for [S1].

## Subtopics

### [Meta-learning Pretraining for Portrait NeRF](13404-meta-learning-pretraining-for-portrait-nerf.md)
A meta-learning approach to pretrain a NeRF model parameter $\theta_p^*$ that can easily adapt to capturing an unseen subject’s appearance and geometry by learning common representations (head geometry, occlusion) from a dataset of subjects.

## Operating characteristics
*   **Time Complexity:** Significantly faster than full re-training because only a subset of parameters ($MLP_d$ and $\Phi$) are updated, while $MLP_B$ remains frozen [S1].
*   **Memory Complexity:** Requires storing the pre-trained weights and the gradients for $MLP_d$ and $\Phi$ only [S1].
*   **Strengths:** Effectively reduces artifacts and recovers high-frequency details that are lost due to sparse input views by leveraging generalizable knowledge from diverse subjects [S1].
*   **Limitations:** Performance may degrade if the pre-training dataset lacks sufficient diversity or quantity, as limited training data and identity diversity can still cause artifacts [S1].

## Background
The method was introduced in "HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs" [S1]. It addresses the limitation that standard NeRF training on sparse inputs for unseen individuals results in artifacts and lack of high-frequency details [S1]. The approach is inspired by image-based rendering methods, noting that texture information can be recovered from adjacent input views, but uses neural networks for refinement [S1].

## Sources
[S1] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
