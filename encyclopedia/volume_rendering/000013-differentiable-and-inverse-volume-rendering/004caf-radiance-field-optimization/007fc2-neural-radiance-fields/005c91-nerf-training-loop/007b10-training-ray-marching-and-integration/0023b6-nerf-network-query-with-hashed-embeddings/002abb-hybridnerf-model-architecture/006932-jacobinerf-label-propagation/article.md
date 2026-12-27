# JacobiNeRF Label Propagation

Also called: Adaptive Gradient Sampling, J-NeRF 2D, J-NeRF 3D

## Overview
JacobiNeRF Label Propagation is a test-time method for transferring semantic or instance segmentation labels from a source view to novel target views in a trained NeRF [S2]. It operates by perturbing the NeRF's network parameters along gradients of mutual information associated with labeled pixels, synthesizing perturbed images, and analyzing the response to assign labels [S2]. Unlike methods that append a semantic branch to the network (e.g., Semantic-NeRF) or rely on feature similarity in a separate latent space (e.g., DINO-NeRF), JacobiNeRF leverages the second-order geometry of the radiance field itself to propagate information through mutual-information-induced synergies [S2]. It distinguishes itself from its siblings by utilizing a "shaping" technique that aligns gradients of correlated entities, allowing value information to propagate via the network's parameter space rather than just the feature space [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained JacobiNeRF model $\Phi_J$ with parameters $\theta$; a source view with known labels (sparse: one pixel per class, or dense: all pixels labeled); a target view defined by camera pose $(o_t, v_{pt_t})$; number of classes $K$ [S2].
*   **Output:** Predicted semantic/instance labels for pixels in the target view [S2].

**Data Structures:**
*   **JacobiNeRF Model $\Phi_J$:** The radiance field network [G]. The specific internal architecture (hashing, MLPs) is defined in [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md) [G].
*   **Gradients $\partial \Phi_{J,s_k}$:** The gradient of the mutual information shaping objective with respect to network parameters $\theta$, computed for a specific labeled pixel $s_k$ in the source view [S2]. The norm of these gradients is normalized to be close to 1.0 [S2].
*   **Perturbation Magnitude $\sigma$:** A scalar hyper-parameter controlling the step size of the parameter perturbation [S2].

**Parameters:**
*   $\sigma = 0.1$: Empirically set perturbation magnitude [S2].
*   $K$: Number of semantic/instance classes [S2].
*   $N_{sample} = 20$: Number of gradient combinations sampled per iteration in the dense setting [S2].
*   $N_{select} = 5$: Number of qualified gradient selections required to terminate the adaptive sampling loop [S2].

**Algorithm Steps:**

The method supports two settings: Sparse and Dense [S2].

1.  **Gradient Computation:** For each labeled pixel $s_k$ in the source view (where $k=1 \dots K$), compute the gradient $\partial \Phi_{J,s_k}$ of the mutual information shaping objective with respect to the network parameters $\theta$ [S2]. Normalize $\|\partial \Phi_{J,s_k}\| \approx 1.0$ [S2].
2.  **Perturbation and Synthesis (Core Propagation):** For each selected gradient index $k \in \{1, \dots, K\}$:
    a. Generate a perturbed model instance: $\Phi_J(\cdot; \theta + \sigma \partial \Phi_{J,s_k})$ [S2].
    b. Synthesize the perturbed image at the target pixel $p_{t_i}$ with origin $o_t$ and direction $v_{pt_t}$: $I_k(p_{t_i}) = \Phi_J(o_t, v_{pt_t}; \theta + \sigma \partial \Phi_{J,s_k})$ [S2]. This yields a $K$-dimensional response vector for the target pixel, where the $k$-th component corresponds to the response induced by perturbing along the gradient of the $k$-th class label [S2].
3.  **Label Assignment (Sparse Setting):** For each target pixel, assign the label $k$ corresponding to the maximum response in the $K$-dimensional vector: $\hat{y} = \arg\max_k I_k(p_{t_i})$ [S2].
4.  **Adaptive Gradient Sampling (Dense Setting):** In the dense setting, perturbing along all labeled pixels is redundant [S2]. An adaptive sampling strategy selects representative gradients [S2].
    a. **Initialization:** Randomly select 20 combinations of labeled pixels. Each combination contains $K$ pixels (one for each class) [S2].
    b. **Response Evaluation:** For each combination, perturb the model along the corresponding $K$ gradients and synthesize the response for the *source* view (where the ground truth dense label is known) [S2].
    c. **Selection Metric:** Calculate the gain in mean Intersection over Union (mIoU) between the predicted label (derived from the $\arg\max$ of the response) and the ground truth dense label [S2].
    d. **Selection:** Choose the combination of gradients that yields the largest positive gain [S2]. Discard the combination if the gain is $\le 0$ [S2].
    e. **Iteration:** Repeat steps (a-d) for subsequent iterations, sampling new combinations [S2].
    f. **Termination:** Stop when 5 qualified selections (combinations) are obtained. This results in a total of $5 \times K$ selected gradients used for the final propagation [S2].
5.  **Aggregation MLP (Dense Setting):** To enhance the $\arg\max$ operator, a lightweight decoding MLP is applied [S2].
    a. Input: The $K$-dimensional perturbation response vector for each pixel [S2].
    b. Process: Map the response to $K$-dimensional segmentation logits [S2].
    c. Output: Refined logits used for final label assignment via $\arg\max$ [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_gradient(model, params, pixel_coords, class_id, epsilon=1e-4):
    """Compute gradient of MI-shaping loss w.r.t. params using finite differences [G]."""
    grad = [0.0] * len(params)
    base_loss = model.mi_shaping_loss(params, pixel_coords, class_id)
    for i in range(len(params)):
        params_plus = params[:]
        params_plus[i] += epsilon
        loss_plus = model.mi_shaping_loss(params_plus, pixel_coords, class_id)
        grad[i] = (loss_plus - base_loss) / epsilon
    return grad

def normalize_vector(v):
    """L2 normalize a list/vector."""
    norm = math.sqrt(sum(x**2 for x in v))
    if norm == 0: return v[:]
    return [x / norm for x in v]

def stack_responses(responses, axis=-1):
    """Stack K response images into a (H, W, K) structure."""
    H, W = len(responses[0]), len(responses[0][0])
    stacked = [[[0.0]*len(responses) for _ in range(W)] for _ in range(H)]
    for k, img in enumerate(responses):
        for h in range(H):
            for w in range(W):
                stacked[h][w][k] = img[h][w]
    return stacked

def calculate_miou(pred_labels, gt_labels):
    """Calculate mean IoU between prediction and ground truth label grids."""
    classes = sorted(set(gt_labels))
    ious = []
    for c in classes:
        pred_c = [1 if p == c else 0 for p in pred_labels]
        gt_c = [1 if g == c else 0 for g in gt_labels]
        intersection = sum(p & g for p, g in zip(pred_c, gt_c))
        union = sum(p | g for p, g in zip(pred_c, gt_c))
        ious.append(intersection / union if union > 0 else 1.0)
    return sum(ious) / len(ious) if ious else 0.0

def aggregation_mlp_forward(response_map):
    """Lightweight MLP to map K-dim responses to K-dim logits [G]."""
    H, W, K = len(response_map), len(response_map[0]), len(response_map[0][0])
    W1 = [[0.1]*K for _ in range(K)]
    b1 = [0.0]*K
    W2 = [[0.1]*K for _ in range(K)]
    logits = [[[0.0]*K for _ in range(W)] for _ in range(H)]
    for h in range(H):
        for w in range(W):
            x = response_map[h][w]
            h1 = [max(0, sum(x[j]*W1[j][k] for j in range(K)) + b1[k]) for k in range(K)]
            logits[h][w] = [sum(h1[j]*W2[j][k] for j in range(K)) for k in range(K)]
    return logits

def jacobi_label_propagation_sparse(model, theta, source_labels, target_view, sigma=0.1, K=10):
    """Sparse setting: one labeled pixel per class in source view."""
    gradients = {}
    for pixel, class_id in source_labels:
        grad = compute_gradient(model, theta, pixel, class_id)
        gradients[class_id] = normalize_vector(grad)

    responses = []
    for k in range(K):
        if k not in gradients: continue
        grad_k = gradients[k]
        theta_perturbed = [theta[i] + sigma * grad_k[i] for i in range(len(theta))]
        perturbed_image = model(theta_perturbed, target_view)
        responses.append(perturbed_image)

    response_map = stack_responses(responses, axis=-1)
    predicted_labels = []
    for h in range(len(response_map)):
        for w in range(len(response_map[0])):
            predicted_labels.append(response_map[h][w].index(max(response_map[h][w])))
    return predicted_labels

def jacobi_label_propagation_dense(model, theta, source_dense_labels, source_view, target_view, sigma=0.1, K=10):
    """Dense setting with adaptive sampling and aggregation MLP."""
    selected_gradients = []
    qualified_count = 0
    iteration = 0

    while qualified_count < 5:
        candidates = []
        for _ in range(20):
            combo = []
            for k in range(K):
                class_pixels = [i for i, c in enumerate(source_dense_labels) if c == k]
                combo.append(random.choice(class_pixels))
            candidates.append(combo)

        best_gain = -1.0
        best_grads = None

        for combo in candidates:
            combo_grads = []
            for pixel in combo:
                class_id = source_dense_labels[pixel]
                grad = compute_gradient(model, theta, pixel, class_id)
                combo_grads.append(normalize_vector(grad))

            source_responses = []
            for grad in combo_grads:
                theta_pert = [theta[i] + sigma * grad[i] for i in range(len(theta))]
                src_img = model(theta_pert, source_view)
                source_responses.append(src_img)

            response_map = stack_responses(source_responses, axis=-1)
            logits = aggregation_mlp_forward(response_map)
            pred_labels = []
            for h in range(len(logits)):
                for w in range(len(logits[0])):
                    pred_labels.append(logits[h][w].index(max(logits[h][w])))

            gain = calculate_miou(pred_labels, source_dense_labels)

            if gain > best_gain:
                best_gain = gain
                best_grads = combo_grads

        if best_gain > 0:
            selected_gradients.extend(best_grads)
            qualified_count += 1
        else:
            break

        iteration += 1
        if iteration > 100: break

    final_responses = []
    for grad in selected_gradients:
        theta_pert = [theta[i] + sigma * grad[i] for i in range(len(theta))]
        tgt_img = model(theta_pert, target_view)
        final_responses.append(tgt_img)

    response_map = stack_responses(final_responses, axis=-1)
    final_logits = aggregation_mlp_forward(response_map)
    final_labels = []
    for h in range(len(final_logits)):
        for w in range(len(final_logits[0])):
            final_labels.append(final_logits[h][w].index(max(final_logits[h][w])))
    return final_labels
```

**Edge Cases and Pitfalls:**
*   **Perturbation Magnitude ($\sigma$):** If $\sigma$ is too small, the propagation response is weak and noisy, leading to failure [S2]. If $\sigma$ is too large, the first-order Taylor expansion approximation underlying the method becomes invalid, degrading results [S2]. The value $\sigma=0.1$ is recommended [S2].
*   **Gradient Norm:** Gradients must be normalized to have a norm close to 1.0 to ensure the cosine similarity approximation holds [S2].
*   **Dense Sampling Failure:** If the adaptive sampling yields no combinations with positive gain, the process may stall [S2]. The implementation should discard such gradients [S2].

## Subtopics

### J-NeRF 2D
An implementation scheme that utilizes the 2D structure of the NeRF for label propagation [S2]. It differs from J-NeRF 3D in how it handles the spatial structure during perturbation and aggregation [S2].

### J-NeRF 3D
An implementation scheme that leverages the 3D structure of the NeRF for label propagation [S2]. It differs from J-NeRF 2D by explicitly considering the volumetric nature of the radiance field during the gradient computation and perturbation steps [S2].

## Operating characteristics
*   **Time Complexity:** The method requires $O(N_{grad} \cdot N_{pixels})$ forward passes, where $N_{grad}$ is the number of selected gradients (e.g., $5K$ in dense setting) and $N_{pixels}$ is the number of target pixels [S2]. In the dense adaptive sampling phase, this is multiplied by the number of iterations and candidate combinations (20 per iteration) [S2].
*   **Memory Complexity:** Requires storing the perturbed model parameters for each gradient evaluation [G].
*   **Performance:** On ScanNet, JacobiNeRF achieves higher mIoU and Total Accuracy compared to S-NeRF and D-NeRF, particularly in far-view scenarios (e.g., 0.47 mIoU vs 0.28 for S-NeRF in far views with 1 source view) [S2].
*   **Strengths:** Does not require retraining the network; leverages mutual information gradients for robust propagation; effective for both sparse and dense label transfer [S2].
*   **Limitations:** Requires computing gradients of the NeRF parameters, which can be computationally expensive; sensitive to the choice of $\sigma$; the adaptive sampling in dense settings adds overhead [S2].

## Background
JacobiNeRF was introduced in the paper "JacobiNeRF: NeRF Shaping with Mutual Information Gradients" [S2]. The method is based on the concept of "NeRF Shaping," where the network parameters are adjusted to align gradients of correlated entities (via mutual information) in the tangent space [S2]. This alignment allows the NeRF to propagate value information (such as semantic labels) from selected quantities to other correlated quantities through the network's parameter space [S2]. The label propagation technique was developed as a test-time application of this shaping framework, demonstrating its ability to transfer semantic and instance information without modifying the network architecture or retraining [S2].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] JacobiNeRF: NeRF Shaping with Mutual Information Gradients, https://doi.org/10.1109/cvpr52729.2023.01583, fetched 2026-10-29
