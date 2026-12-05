# MTL-FeatureNet

Also called: Multi-Task Learning Feature Network

## Overview
MTL-FeatureNet is a feature extraction network for multi-task learning that improves the accuracy and relevance of features extracted from a single 2D input view [S1]. It addresses the challenge of adapting a single feature representation to multiple distinct tasks by integrating task dynamic attention modulation and a dynamic adapter layer [S1]. Unlike standard NeRF encodings which map 3D coordinates to radiance field properties, MTL-FeatureNet operates on 2D image features to support downstream tasks, distinguishing it from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) which focus on 3D coordinate encoding and density/color prediction [S1, 18457].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D image $I$ and a set of tasks $\{T_1, T_2, \dots, T_n\}$ [S1].
*   **Output:** A set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Data Structures:**
*   $C_i$: Initial features extracted for task $T_i$ [S1].
*   $TR_i$: Task relevance score for task $T_i$ [S1].
*   $Q, K, V$: Query, Key, and Value matrices for attention mechanisms [S1].
*   $F_{global}$: Global feature representation used as input to the dynamic adapter layer [S1].
*   $\gamma_{task}$: Learnable scaling factor for task $i$ [S1].
*   $W_{task}$: Task-specific weight matrix [S1].
*   $b_{task}$: Task-specific bias term [S1].
*   $v_{ij}$: Dynamically adjusted weight for cross-task consistency between tasks $i$ and $j$ [S1].

**Positional Encoding:**
The method modifies standard positional encoding by multiplying it with a task relevance score $TR$ [S1]. For a position $pos$, index $i$, and model dimension $d_{model}$:
$$ PE(pos, 2i) = \sin\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
$$ PE(pos, 2i + 1) = \cos\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
where $TR$ is the task relevance score from the task dynamic modulation layer [S1].

**Algorithm Steps:**
1.  **Feature Extraction and Task Relevance:** For each task $T_i$, extract initial features $C_i$ from the input image $I$ [S1]. Compute the task relevance score $TR_i$ using a task-specific Multi-Layer Perceptron: $TR_i = \text{MLP}_{task}(C_i)$ [S1].
2.  **Task Dynamic Attention Modulation:** For each task $T_i$, adjust the attention mechanism using the computed relevance score [S1]. The attention output $A_{t_i}$ is calculated as: $A_{t_i}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} \cdot \exp(TR_i)\right) \cdot V$, where $d_k$ is the dimension of the key vectors [S1].
3.  **Dynamic Adapter Layer (DAL):** Compute the final task-specific features $F_{task_i}$ using a dynamic adapter layer that applies task-specific scaling and transformation to the global features $F_{global}$: $F_{task_i} = \sigma\left(\gamma_{task} \cdot W_{task} \cdot F_{global} + b_{task}\right)$, where $\sigma$ is an activation function, $\gamma_{task}$ is a learnable scaling factor, $W_{task}$ is the task-specific weight matrix, and $b_{task}$ is the bias term [S1].
4.  **Loss Computation (Training):** The total loss $L$ combines task-specific losses $L_k$ and a cross-task consistency loss $L_{cross}$: $L = \sum_k \lambda_k \cdot L_k + \mu \cdot L_{cross}(F_{task1}, F_{task2}, \dots)$, where $\lambda_k$ is the weight for task $k$ and $\mu$ is the weight for the cross-task loss [S1]. The cross-task consistency loss is defined as: $L_{cross}(F_{task1}, F_{task2}, \dots) = \sum_{i \ne j} v_{ij} \cdot \|F_{task_i} - F_{task_j}\|^2$, where $v_{ij}$ is a dynamically adjusted weight based on the correlation between tasks $i$ and $j$ [S1].
5.  **Output:** Return the set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MTL_FeatureNet(I, tasks):
    task_features = {}
    task_relevance = {}
    # Step 1: Feature Extraction and Task Relevance
    for t in tasks:
        Ci = I  # [G] Source does not specify the backbone network for extracting Ci from I
        TR_i = linear(Ci)  # [G] Source does not specify MLP_task architecture; assume linear projection
        task_relevance[t] = TR_i
    # Step 2: Task Dynamic Attention Modulation
    Q = K = V = I  # [G] Source does not specify how Q, K, V are derived from I; assume identity projection
    dk = Q.shape[-1]
    attention_outputs = {}
    for t in tasks:
        TR_i = task_relevance[t]
        attn = softmax((Q @ K.T) / sqrt(dk) * exp(TR_i))
        attention_outputs[t] = attn @ V
    # Step 3: Dynamic Adapter Layer (DAL)
    for t in tasks:
        F_global = attention_outputs[t]
        gamma = 1.0  # [G] Source does not specify gamma_task initialization
        W = eye(F_global.shape[0])  # [G] Source does not specify W_task initialization
        b = zeros(F_global.shape[0])  # [G] Source does not specify b_task initialization
        F_task = relu(gamma * (W @ F_global) + b)  # [G] Source does not specify activation sigma; assume ReLU
        task_features[t] = F_task
    return task_features

def compute_loss(task_features, tasks, labels):
    total_loss = 0.0
    cross_task_loss = 0.0
    for t in tasks:
        L_k = mse(task_features[t], labels[t])  # [G] Source does not specify task loss function; assume MSE
        lambda_k = 1.0  # [G] Source does not specify lambda_k initialization
        total_loss += lambda_k * L_k
    task_list = list(task_features.values())
    n = len(task_list)
    for i in range(n):
        for j in range(i + 1, n):
            F_i = task_list[i]
            F_j = task_list[j]
            v_ij = 1.0  # [G] Source does not specify how v_ij is dynamically adjusted
            cross_task_loss += v_ij * norm_squared(F_i - F_j)
    mu = 1.0  # [G] Source does not specify mu initialization
    total_loss += mu * cross_task_loss
    return total_loss
```

**Parameters:**
*   $\gamma_{task}$: A scaling factor customized for each task, automatically adjusted through learning to optimize transformation efficiency [S1].
*   $v_{ij}$: A dynamically adjusted weight that adjusts the effect of feature differences between each pair of tasks according to the correlation between different tasks [S1].
*   $d_{model}$: Model dimension used in positional encoding [S1].
*   $d_k$: Dimension of key vectors in attention mechanism [S1].

**Edge Cases and Pitfalls:**
*   The source does not specify how $Q, K, V$ are initialized or derived from the input image $I$ [S1].
*   The source does not specify the architecture of the `MLP_task` or the activation function $\sigma$ [S1].
*   The source does not specify how $v_{ij}$ is dynamically adjusted [S1].

## Subtopics

### Multi-Task Learning
MTL-FeatureNet is a specific implementation of multi-task learning for feature extraction, differing from general NeRF architectures by focusing on 2D image features and task relevance [S1].

### Dynamic Attention
The method uses task relevance to modulate attention, a technique distinct from the static positional encoding used in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method is reported to improve accuracy and relevance of features extracted from a single 2D toy view [S1].
*   **Strengths:** Handles demands of multiple tasks efficiently by improving feature accuracy and relevance [S1].
*   **Limitations:** The source does not provide quantitative performance metrics or comparison with other methods [S1].
*   **When to use:** When a single 2D view needs to support multiple downstream tasks with varying requirements [S1].
*   **When not to use:** When 3D coordinate-based radiance field prediction is the primary goal, as this method operates on 2D features [S1].

## Background
MTL-FeatureNet was introduced in the paper "3D reconstruction of toys based on adaptive scaled neural radiation field" [S1]. The work aims to enhance NeRF performance for toy 3D models by combining adaptive scale adjustment and spectral perception, with MTL-FeatureNet serving as the feature extraction component [S1].

## Sources
[S1] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
