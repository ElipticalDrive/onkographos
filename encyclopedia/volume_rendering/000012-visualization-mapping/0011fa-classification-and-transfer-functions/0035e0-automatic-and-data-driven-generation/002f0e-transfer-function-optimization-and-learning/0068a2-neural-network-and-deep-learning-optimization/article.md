# Neural Network and Deep Learning Optimization
## Overview
This family employs neural networks to automate the generation or optimization of transfer functions (TFs) for volume rendering, replacing manual tuning or heuristic search with data-driven learning [S1, unofficial]. It distinguishes itself from sibling methods by directly mapping input data features to TF parameters using differentiable architectures, rather than relying on evolutionary fitness scores or static lookup table interpolation [G].
## Shared principles
Builds on [Transfer Function Optimization and Learning](5933-transfer-function-optimization-and-learning.md). All methods in this family utilize a neural network architecture to approximate the classification function $C(\mathbf{x})$ or its parameters [G]. The core mechanism involves converting volume data or rendered images into a tensor format suitable for neural processing [S1, unofficial], using feed-forward networks (MLPs) to process inputs [S1, unofficial], producing TF parameters that define opacity and color mappings [S1, unofficial], and minimizing a loss function to adjust network weights [S1, unofficial].
## Subtopics

### [AI-Based Transfer Function Peak Prediction](2921-ai-based-transfer-function-peak-prediction.md)
This method automates the selection of the `peak` parameter for a volume rendering transfer function by analyzing rendered frames using a lightweight neural network [2921-ai-based-transfer-function-peak-prediction.md]. It solves the tedious manual tuning required when browsing many volume/surface pairs [2921-ai-based-transfer-function-peak-prediction.md]. It is distinct from general TF optimization by focusing specifically on predicting a single scalar parameter (`peak`) rather than optimizing the full TF curve, and from MLLM-guided optimization by using a deterministic, lightweight CNN (MobileNetV3) running in WebAssembly rather than a large language model [2921-ai-based-transfer-function-peak-prediction.md].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def dilate_binary_mask(mask, kernel_size=3):
    """Morphological dilation on a binary mask using a max filter [G]."""
    padded = np.pad(mask, kernel_size // 2, mode='constant', constant_values=0)
    dilated = np.zeros_like(mask)
    h, w = mask.shape
    for i in range(h):
        for j in range(w):
            region = padded[i:i+kernel_size, j:j+kernel_size]
            dilated[i, j] = np.max(region)
    return dilated

def predict_peak(renderer_ctx, model_session, expected_watermark_byte):
    renderer_ctx.set_peak(255)
    high_peak_buffer = renderer_ctx.render()
    renderer_ctx.set_peak(0)
    low_peak_buffer = renderer_ctx.render()
    renderer_ctx.set_surface_only(True)
    surface_buffer = renderer_ctx.render()
    renderer_ctx.set_surface_only(False)
    center_y, center_x = renderer_ctx.height // 2, renderer_ctx.width // 2
    captured_blue = high_peak_buffer[center_y, center_x, 2]
    if captured_blue != expected_watermark_byte:
        raise ValueError("Watermark verification failed")
    green_mask = (surface_buffer[:, :, 1] > 128).astype(np.uint8)
    dilated_mask = dilate_binary_mask(green_mask)
    crop_region = np.ones((192, 192), dtype=np.uint8)
    h, w = high_peak_buffer.shape[:2]
    y_start, y_end = (h - 192) // 2, (h + 192) // 2
    x_start, x_end = (w - 192) // 2, (w + 192) // 2
    high_red = high_peak_buffer[y_start:y_end, x_start:x_end, 0]
    low_red = low_peak_buffer[y_start:y_end, x_start:x_end, 0]
    tensor = np.stack([dilated_mask, crop_region, high_red, low_red], axis=-1)
    tensor = tensor.astype(np.float32) / 255.0
    input_name = model_session.get_inputs()[0].name
    output = model_session.run(None, {input_name: tensor})
    predicted_peak = int(output[0][0][0])
    return predicted_peak
```

### [MLLM-Guided Transfer Function Optimization](17715-mllm-guided-transfer-function-optimization.md)
MLLM-Guided Transfer Function Optimization (IntuiTF) is an evolutionary optimization method that uses a Multimodal Large Language Model (MLLM) as a perceptual evaluator to guide the search for optimal transfer functions in direct volume rendering [17715-mllm-guided-transfer-function-optimization.md]. It solves the problem of subjective quality assessment in automatic transfer function generation by translating qualitative pairwise comparisons into quantitative fitness scores via an Elo rating system [17715-mllm-guided-transfer-function-optimization.md]. The method integrates user intents expressed via text or reference images to align visualizations with human perceptual preferences [17715-mllm-guided-transfer-function-optimization.md].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def calculate_elo_expected_score(sigma_i, sigma_j):
    return (1 + 10 ** ((sigma_j - sigma_i) / 400)) ** -1

def update_elo_ratings(sigma_i, sigma_j, outcome_i):
    K = 32
    E_ij = calculate_elo_expected_score(sigma_i, sigma_j)
    delta = K * (outcome_i - E_ij)
    return sigma_i + delta, sigma_j - delta

def calculate_dynamic_pressure(current_gen, max_gen, min_pressure=1.2, max_pressure=4.0, k=2.0):
    progress = min(1.0, current_gen / max_gen)
    return min_pressure + (max_pressure - min_pressure) * (progress ** k)

def calculate_fitness(rank, population_size, current_pressure):
    return (population_size - rank + 1) ** current_pressure

def mllm_evaluate(image_left, image_right, aspects, user_intent):
    # MLLM evaluation call [G]
    decision = "Left is better" # External MLLM inference [G]
    return 1 if decision == "Left is better" else 0

def generate_swiss_pairs(n, elo_ratings):
    indices = list(range(n))
    random.shuffle(indices)
    indices.sort(key=lambda i: elo_ratings[i], reverse=True)
    pairs = []
    used = set()
    for i in indices:
        if i in used: continue
        for j in indices:
            if j != i and j not in used:
                pairs.append((i, j))
                used.add(i)
                used.add(j)
                break
    return pairs

def render(tf, volumetric_data):
    # Standard differentiable volume renderer [G]
    return standard_volume_render(tf, volumetric_data)

def evolutionary_step(tf_population, fitness_scores, gen, max_gen, stage="Exploration"):
    n = len(tf_population)
    probs = [f / sum(fitness_scores) for f in fitness_scores]
    parents = random.choices(tf_population, weights=probs, k=n)
    children = []
    for i in range(0, n, 2):
        p1, p2 = parents[i], parents[(i+1) % n]
        child = uniform_crossover(p1, p2) # Crossover operator [G]
        if stage == "Exploration":
            child = gaussian_mutation(child, rate=0.1) # Mutation operator [G]
        elif stage == "Customization":
            child = gaussian_mutation(child, rate=0.15, reduce_mu_rate=True)
        elif stage == "Refinement":
            child = gaussian_mutation(child, rate=0.05, freeze_non_selected=True)
        children.append(child)
    return children

def run_intutfo(tf_population, volumetric_data, user_intent, max_gen):
    n = len(tf_population)
    elo_ratings = [1600.0] * n
    for gen in range(max_gen):
        if gen < max_gen // 3: stage = "Exploration"
        elif gen < 2 * max_gen // 3: stage = "Customization"
        else: stage = "Refinement"
        pairs = generate_swiss_pairs(n, elo_ratings)
        for i, j in pairs:
            img_i = render(tf_population[i], volumetric_data)
            img_j = render(tf_population[j], volumetric_data)
            outcome_i = mllm_evaluate(img_i, img_j, aspects=["information_richness", "feature_discrimination", "color_harmony", "text_intent_alignment", "visual_intent_alignment"], user_intent=user_intent)
            elo_ratings[i], elo_ratings[j] = update_elo_ratings(elo_ratings[i], elo_ratings[j], outcome_i)
        current_pressure = calculate_dynamic_pressure(gen, max_gen)
        sorted_indices = sorted(range(n), key=lambda k: elo_ratings[k], reverse=True)
        fitness_scores = [calculate_fitness(rank_idx + 1, n, current_pressure) for rank_idx, _ in enumerate(sorted_indices)]
        tf_population = evolutionary_step(tf_population, fitness_scores, gen, max_gen, stage)
    best_idx = sorted_indices[0]
    return tf_population[best_idx]
```

### [Neural Network for Transfer Function Parameterization](23740-neural-network-for-transfer-function-parameterization.md)
This method uses a trained multilayer feed-forward neural network to automatically determine the position and size of Gaussian filters for 2D transfer functions in volume rendering [23740-neural-network-for-transfer-function-parameterization.md]. It solves the problem of manual transfer function setup by mapping input patterns from a 2D histogram of attenuation coefficient and gradient magnitude directly to filter parameters [23740-neural-network-for-transfer-function-parameterization.md]. Unlike sibling methods that predict peak locations or use large language models for guidance, this approach treats the transfer function generation as a pattern recognition task, outputting specific geometric parameters for Gaussian kernels [23740-neural-network-for-transfer-function-parameterization.md]. It builds on [Neural Network and Deep Learning Optimization](20170-neural-network-and-deep-learning-optimization.md).
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def forward_pass(input_data, weights, thresholds):
    activations = [input_data]
    for layer_idx in range(len(weights)):
        prev_activations = activations[-1]
        layer_weights = weights[layer_idx]
        layer_threshold = thresholds[layer_idx]
        layer_outputs = []
        for j in range(len(layer_weights[0])):
            net_input = layer_threshold[j]
            for i in range(len(prev_activations)):
                net_input += layer_weights[i][j] * prev_activations[i]
            output = 1.0 / (1.0 + math.exp(-net_input))
            layer_outputs.append(output)
        activations.append(layer_outputs)
    return activations

def backward_pass(activations, targets, weights, learning_rate):
    deltas = [None] * len(weights)
    output_activations = activations[-1]
    output_deltas = []
    for j in range(len(output_activations)):
        y_prime = output_activations[j] * (1.0 - output_activations[j])
        delta = y_prime * (targets[j] - output_activations[j])
        output_deltas.append(delta)
    deltas[-1] = output_deltas
    for layer_idx in range(len(weights) - 2, -1, -1):
        next_layer_deltas = deltas[layer_idx + 1]
        next_layer_weights = weights[layer_idx + 1]
        layer_activations = activations[layer_idx + 1]
        layer_deltas = []
        for i in range(len(layer_activations)):
            y_prime = layer_activations[i] * (1.0 - layer_activations[i])
            weighted_delta_sum = 0.0
            for j in range(len(next_layer_deltas)):
                weighted_delta_sum += next_layer_weights[i][j] * next_layer_deltas[j]
            delta = y_prime * weighted_delta_sum
            layer_deltas.append(delta)
        deltas[layer_idx] = layer_deltas
    for layer_idx in range(len(weights)):
        prev_activations = activations[layer_idx]
        layer_deltas = deltas[layer_idx]
        for i in range(len(prev_activations)):
            for j in range(len(layer_deltas)):
                weights[layer_idx][i][j] += learning_rate * layer_deltas[j] * prev_activations[i]
    return weights
```

### MLP Transfer Function Optimization
- **Definition:** Optimizing a transfer function using an MLP representation with two hidden layers, trained with ray jittering enabled [S1, unofficial].
- **Parameters:** MLP hidden layers: 2 [S1, unofficial]. Learning rate for MLP: 0.05 [S1, unofficial].
- **Pitfalls:** MLPs can converge to a black image (fully transparent TF) which is a strong local minimum of the MSE loss function. Once fully transparent, gradient back-propagation is unable to recover because no samples contribute to the final color, so no gradient update propagates into the TF [S1, unofficial].
- **Comparison:** MLP parametrization performs considerably worse than trained Lookup tables for scalar-valued feature spaces, with average training time increased by a factor of 2.0 (s=0.25) to 6.19 (s=2.0) and high variability due to random initialization [S1, unofficial].

## Background
The application of deep learning to volume rendering transfer functions emerged as a means to automate the subjective and time-consuming process of TF design [G]. Early work focused on mapping image features to TF parameters using MLPs [S1, unofficial]. More recent approaches leverage large language models and multimodal architectures to incorporate human intent and perceptual quality directly into the optimization loop [17715-mllm-guided-transfer-function-optimization.md]. These methods are primarily used in scientific visualization and medical imaging where rapid, high-quality visualization of complex datasets is required [G].
## Sources
[S1] Deep Direct Volume Rendering: Learning Visual Feature Mappings From Exemplary Images, https://doi.org/10.48550/arxiv.2106.05429, fetched 2026-10-26 (unofficial)
