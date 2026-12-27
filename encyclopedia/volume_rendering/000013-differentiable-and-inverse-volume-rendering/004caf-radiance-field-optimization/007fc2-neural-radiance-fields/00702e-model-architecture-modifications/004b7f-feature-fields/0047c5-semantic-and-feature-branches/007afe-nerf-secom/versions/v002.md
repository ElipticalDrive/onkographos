# NeRF-SeCom

Also called: NeRF-SeCom Framework, NeRF-SeCom Workflow, Semantic communication framework for 3D human face reconstruction using NeRF

## Overview
NeRF-SeCom is a semantic communication framework for transmitting 3D human face content over rate-constrained links by leveraging Neural Radiance Fields (NeRF) [S1]. It improves visualization quality while minimizing overhead by pre-training a shared NeRFBlendShape-based facial knowledge base and transmitting only essential semantic expression features rather than raw 3D data [S1]. Unlike sibling methods that optimize rendering or point clouds, NeRF-SeCom focuses on the transmission protocol, using feature selection and LSTM-based prediction to adapt to bandwidth constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A monocular video sequence of a human face; communication rate $R$ (bits/s); latency constraint $\tau$ (s); video chunk size $N$ (frames); expression coefficient dimension $M$ [S1].
*   **Output:** Reconstructed 3D face video at the receiver; transmitted bitstream containing static features and a subset of dynamic features [S1].

**Data Structures:**
*   **Knowledge Base:** A pre-trained NeRFBlendShape model $F_{KB}$ mapping pose and expression parameters to density and color, shared between transmitter and receiver [S1].
*   **Expression Coefficients:** A vector $\mathbf{e}_i \in \mathbb{R}^M$ for frame $i$, representing facial expression parameters [S1].

**Numbered Steps:**
1.  **Offline Pre-training:** Train the NeRFBlendShape-based facial knowledge base using a segment of monocular video of the target person in an offline manner [S1]. Transmit this knowledge base once to the receiver [S1]. The knowledge base corresponds to facial identity and remains constant for the same person over long periods [S1].
2.  **Feature Extraction:** For each frame $i$ in a video chunk, extract the expression coefficient vector $\mathbf{e}_i \in \mathbb{R}^M$ using the pre-trained model [S1].
3.  **Feature Classification:** Classify expression features into static and dynamic types to optimize transmission efficiency [S1]. Static features are transmitted once for all frames in a chunk [S1]. The exact classification rule is not detailed in the sources, but a variance threshold $\delta$ is provided as a parameter [S1].
4.  **Dynamic Feature Transmission:** Calculate the maximum number of frames $\hat{N}_f$ that can transmit dynamic features within the rate and latency constraints [S1]. Select $\hat{N}_f$ frames to transmit the full dynamic coefficient vector $\mathbf{e}_i$ [S1]. The specific frame selection strategy is not detailed in the sources [S1].
5.  **Feature Prediction:** For frames $i \in \{\hat{N}_f + 1, \dots, N\}$, predict the dynamic coefficients $\hat{\mathbf{e}}_i$ using an LSTM network [S1]. The LSTM takes the previous $d$ coefficients as input [S1].
6.  **Reconstruction:** The receiver uses the shared knowledge base $F_{KB}$, the transmitted static coefficients, and the transmitted or predicted dynamic coefficients to render the face [S1].

**Formulas:**
*   Maximum transmission frames: $\hat{N}_f = \frac{\tau R}{Q M}$, where $R$ is the available communication rate, $Q$ is the quantization bits per coefficient, and $M$ is the coefficient dimension [S1].
*   LSTM prediction: $\hat{e}_i^m = L_{\alpha}(\mathbf{e}_{i-d:i-1}^m)$, where $\hat{e}_i^m$ is the predicted coefficient for frame $i$ and dimension $m$, $L_{\alpha}$ is the LSTM prediction function with parameters $\alpha$, and $\mathbf{e}_{i-d:i-1}^m$ is the sequence of $d$ previous coefficients [S1].

**Parameters:**
*   $M = 47$: Total dimension of expression coefficients [S1].
*   $N = 100$: Fixed maximum number of frames in one video chunk [S1].
*   $Q = 16$: Quantization bits per coefficient [S1].
*   $\tau = 1$ ms: Latency constraint [S1].
*   $\delta = 0.01$: Variance threshold used in feature classification [S1].
*   $d = 5$: LSTM network step size (look-back window) [S1].

**Edge Cases and Pitfalls:**
*   **Error Accumulation:** In low-rate regimes, long time-step predictions lead to accumulated errors [S1]. Each sliding window shift incorporates current predicted results as true values for subsequent predictions, compromising performance as the number of predicted frames increases [S1].
*   **High Rate Redundancy:** In high-rate regimes, the need for feature selection and prediction diminishes because the rate is sufficient for direct transmission, making the complexity of the selection/prediction modules less beneficial [S1].

## Subtopics

### NeRF-SeCom without Feature Selection
A benchmark scheme where the feature selection module is deactivated [S1]. Both static and dynamic expression coefficients are treated uniformly and transmitted over a portion of frames determined by rate constraints, with the remaining frames predicted using the LSTM mechanism [S1]. The total number of transmission frames is $\hat{N}_f = \tau R / QM$, and the expression coefficients for remaining frames are predicted as $\hat{e}_i^m = L_{\alpha}(e_{i-d:i-1}^m)$ for $i \in \{N_f+1, \dots, N\}$ and $\forall m \in \{1, \dots, M\}$ [S1].

## Operating characteristics
*   **Complexity:** The offline training is performed once. Real-time transmission latency is dominated by feature extraction and LSTM prediction, which are lightweight compared to full NeRF rendering [S1].
*   **Performance:** Evaluated by average PSNR over a chunk of 100 frames [S1]. Outperforms benchmark methods in delivering high-quality 3D visualizations under rate constraints [S1].
*   **Strengths:** Minimizes communication overhead by transmitting semantic features instead of raw 3D data; leverages shared knowledge base to reduce real-time latency [S1].
*   **Limitations:** Performance degrades in low-rate regimes due to prediction error accumulation; high-rate regimes see limited gains from the selection/prediction modules [S1].
*   **Use Case:** Immersive 6G communications, teleconferencing, and VR/AR applications requiring efficient 3D face transmission [S1].

## Background
NeRF-SeCom was proposed to address the challenges of transmitting 3D human face content for immersive communications in 6G networks [S1]. It builds on the success of NeRFBlendShape, which allows swift face rendering by avoiding frequent querying [S1]. The framework integrates semantic communications, where a shared semantic knowledge base (the pre-trained NeRF model) facilitates feature extraction and data recovery [S1]. The work was presented in 2024 [S1].

## Sources
[S1] Semantic Communications for 3D Human Face Transmission with Neural Radiance Fields, https://doi.org/10.1109/ISWCS61526.2024.10639144, fetched 2026-10-27
