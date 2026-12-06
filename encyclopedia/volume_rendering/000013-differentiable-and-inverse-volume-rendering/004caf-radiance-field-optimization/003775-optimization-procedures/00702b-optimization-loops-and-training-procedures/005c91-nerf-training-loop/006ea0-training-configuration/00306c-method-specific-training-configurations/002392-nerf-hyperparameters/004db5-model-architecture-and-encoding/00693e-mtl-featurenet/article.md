# MTL-FeatureNet

Also called: Multi-Task Learning Feature Network

## Overview
MTL-FeatureNet is a feature extraction network designed for multi-task learning that improves the accuracy and relevance of features extracted from a single 2D input view [S1]. It addresses the challenge of adapting a single feature representation to multiple distinct tasks by integrating task dynamic attention modulation and a dynamic adapter layer [S1]. The method dynamically modulates positional encodings and attention mechanisms based on computed task relevance scores [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D image $I$ and a set of tasks $\{T_1, T_2, \dots, T_n\}$ [S1].
*   **Output:** A set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Data Structures:**
*   **Task Relevance ($TR_i$):** A scalar score computed for each task $T_i$ [S1].
*   **Positional Encoding ($PE$):** A vector where even indices use sine and odd indices use cosine, scaled by task relevance [S1].
*   **Attention ($A_{t_i}$):** The result of the task dynamic attention modulation for task $T_i$ [S1].
*   **Global Feature ($F_{global}$):** The aggregated feature representation before task-specific adaptation [S1].

**Parameters:**
*   $d_{model}$: The model dimension used in positional encoding [S1].
*   $d_k$: The dimension of the key vectors in the attention mechanism [S1].
*   $\gamma_{task}$: A learnable scaling factor customized for each task [S1].
*   $W_{task}$: A task-specific weight matrix [S1].
*   $b_{task}$: A task-specific bias term [S1].
*   $\lambda_k$: Weight for the loss of task $k$ [S1].
*   $\mu$: Weight for the cross-task consistency loss [S1].
*   $v_{ij}$: A dynamically adjusted weight based on the correlation between tasks $i$ and $j$ [S1].

**Steps:**
1.  **Feature Extraction and Task Relevance:** For each task $T_i$, extract initial features $C_i$ from the input image $I$. Compute the task relevance score $TR_i$ using a task-specific Multi-Layer Perceptron (MLP): $TR_i = \text{MLP}_{task}(C_i)$ [S1].
2.  **Task Dynamic Attention Modulation:** Adjust the attention mechanism for each task $T_i$ using the computed relevance score. The attention output $A_{t_i}$ is calculated as: $A_{t_i}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} \cdot \exp(TR_i)\right) \cdot V$, where $Q, K, V$ are the query, key, and value matrices, respectively [S1].
3.  **Dynamic Positional Encoding:** The positional encoding is modulated by the task relevance score $TR$ to reflect specific task needs. For a position $pos$ and index $i$: even indices use $PE(pos, 2i) = \sin\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR$, and odd indices use $PE(pos, 2i + 1) = \cos\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR$ [S1].
4.  **Dynamic Adapter Layer (DAL) and Feature Transformation:** The DAL operates after the multi-head self-attention mechanism to optimize and synthesize features for multiple task requirements [S1]. The task-specific feature $F_{task}$ is computed from the global feature $F_{global}$: $F_{task} = \sigma(\gamma_{task} \cdot W_{task} \cdot F_{global} + b_{task})$, where $\sigma$ is an activation function, $\gamma_{task}$ is a learnable scaling factor, $W_{task}$ is the task-specific weight matrix, and $b_{task}$ is the bias term [S1].
5.  **Output Features:** Return the set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Loss Function:**
The training objective includes a composite loss function combining individual task losses and a cross-task consistency loss: $L = \sum_k \lambda_k \cdot L_k + \mu \cdot L_{cross}(F_{task1}, F_{task2}, \dots)$, where $L_k$ is the loss for task $k$, $\lambda_k$ is the weight for task $k$, and $\mu$ is the weight for the cross-task loss [S1].
The cross-task consistency loss $L_{cross}$ facilitates knowledge sharing and complementarity by comparing feature representations: $L_{cross}(F_{task1}, F_{task2}, \dots) = \sum_{i \ne j} v_{ij} \cdot \|F_{taski} - F_{taskj}\|^2$, where $v_{ij}$ is a dynamically adjusted weight based on the correlation between tasks $i$ and $j$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def softmax(x):
    max_val = max(x)
    exp_x = [math.exp(xi - max_val) for xi in x]
    sum_exp = sum(exp_x)
    return [xi / sum_exp for xi in exp_x]

def mtl_feature_net(I, tasks):
    """
    Input: I (2D image), tasks (list of tasks T1...Tn)
    Output: task_features (list of features F_task1...F_taskn)
    """
    task_features = []
    task_relevance_scores = {}
    initial_features = {}

    # Step 1: Feature Extraction and Task Relevance
    # Source does not specify the exact architecture for extracting Ci from I [S1].
    for task in tasks:
        Ci = [0.0] * 64  # Placeholder dimension for initial features
        initial_features[task] = Ci
        # Source does not specify MLP architecture for TR_i computation [S1].
        TR_i = sum(Ci) * 0.1  # Simplified relevance score
        task_relevance_scores[task] = TR_i

    # Step 2: Task Dynamic Attention Modulation
    attended_features = {}
    for task in tasks:
        Ci = initial_features[task]
        TR_i = task_relevance_scores[task]
        # Source does not specify Q, K, V generation from Ci [S1].
        Q, K, V = Ci, Ci, Ci
        dk = len(Q)
        # Compute attention logits: (QK^T / sqrt(dk)) * exp(TR_i)
        logits = [dot(Q, K) / math.sqrt(dk)]
        modulated_logits = [logit * math.exp(TR_i) for logit in logits]
        attention_weights = softmax(modulated_logits)
        At_i = [attention_weights[0] * vi for vi in V]
        attended_features[task] = At_i

    # Step 3 & 4: Dynamic Adapter Layer and Feature Transformation
    # Source does not specify how F_global is aggregated from attended features [S1].
    attended_values = list(attended_features.values())
    dk = len(attended_values[0])
    F_global = [sum(attended_values[i][j] for i in range(len(attended_values))) / len(attended_values) for j in range(dk)]

    for task in tasks:
        # Source does not specify initialization for gamma_task, W_task, b_task [S1].
        gamma_task = 1.0
        W_task = [[1.0] * dk for _ in range(dk)]
        b_task = 0.0
        # ReLU activation assumed as standard for MLP hidden layers [G]
        pre_activation = [gamma_task * sum(W_task[j][k] * F_global[k] for k in range(dk)) + b_task for j in range(dk)]
        F_task = [max(0.0, x) for x in pre_activation]
        task_features.append(F_task)

    return task_features
```

**Edge Cases and Pitfalls:**
*   **Dynamic Weight $v_{ij}$:** The source states $v_{ij}$ is dynamically adjusted based on task correlation, but does not specify the update rule or initialization [S1].
*   **Attention Scaling:** The formula applies $\exp(TR_i)$ to attention logits, which may require $TR_i$ to be bounded to prevent overflow, though the source does not specify a clamp or normalization [S1].
*   **Global Feature Aggregation:** The method assumes $F_{global}$ exists but does not specify the aggregation operation from task-specific attended features [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method improves rendering accuracy and color reproduction fidelity for toy 3D models compared to standard NeRF [S1].
*   **Strengths:** Improves accuracy and relevance of features for multiple tasks from a single view by dynamically modulating positional encodings and attention [S1].
*   **Limitations:** The source evaluates the method exclusively on 2D toy views and toy 3D models [S1].

## Background
MTL-FeatureNet was introduced in the context of 3D reconstruction of toys using adaptive scaled neural radiation fields [S1]. The work combines adaptive scaling with spectral sensing to enhance NeRF performance for toy models [S1]. The feature extraction network is designed to handle multi-task learning demands by improving feature relevance [S1].

## Sources
[S1] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
