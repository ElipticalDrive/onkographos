# Partially Learned Reconstruction Scheme

Also called: Partially learned gradient scheme, Partially learned pseudo-inverse

## Overview
The Partially Learned Reconstruction Scheme is an iterative method for solving ill-posed inverse problems that integrates explicit prior knowledge of the forward operator, data acquisition geometry, noise models, and regularization into a learned updating operator [S1]. Numerical experiments on tomographic data demonstrate that it yields notably better reconstructions than traditional Filtered Back Projection (FBP) and Total Variation (TV) regularization [S1]. It performs especially well when the available training data is much smaller than the size of the parameter space [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Noisy measurement vector $g \in Y$, where $Y$ is the measurement space [S1].
*   **Output:** Reconstructed object estimate $f \in X$, where $X$ is the object space [S1].
*   **Parameters:** $\Theta$, the learnable parameters of the updating operator, uniquely defined by hyper-parameters and training data [S1].

**Data Structures:**
The scheme relies on a neural network or differentiable function approximator representing the update rule [S1]. The exact architecture is not specified in the sources [G].

**Algorithm Steps:**
The sources do not provide explicit iterative pseudocode for the update step [G]. The method applies the learned updating operator to the measurements to generate the reconstruction [S1]. The operator $\mathcal{T}_\Theta^\dagger$ is trained to minimize a loss functional that accounts for data fidelity and implicit regularization [S1].

**Formulas:**
The convergence criteria for the partially learned pseudo-inverse $\mathcal{T}_\Theta^\dagger$ is formally defined as [S1]:

$$
\left\| \mathcal{T}_\Theta^\dagger(\mathcal{T}(f_{\text{true}}) + \delta g) - f^* \right\|_X \rightarrow 0 \quad \text{whenever} \quad \|\delta g\|_Y \rightarrow 0
$$

Where:
*   $f_{\text{true}}$ is the true object [S1].
*   $\delta g$ is the noise in the measurements [S1].
*   $f^* \in X$ is a minimum norm solution to the inverse problem [S1].
*   $\mathcal{T}$ is the forward operator [S1].

**Parameters:**
*   $\Theta$: The parameters of the learned updating operator, optimized to balance reconstruction quality and execution time [S1].

**Edge Cases and Pitfalls:**
*   **Noise Sensitivity:** Convergence to zero error requires that the hyper-parameters and training data used to learn $\Theta$ are re-chosen as the data noise level tends to zero [S1].
*   **Training Mismatch:** If the model is trained on noisy data but applied to noiseless data, the error will be lower than in the noisy case, but there is currently no rigorous proof that the error converges to zero in this scenario [S1].
*   **Stability:** The method assumes the regularizer $\mathcal{S}: X \rightarrow \mathbb{R}$ and the forward operator are Lipschitz continuous [S1]. Under these conditions, the partially learned pseudo-inverse $\mathcal{T}_\Theta^\dagger$ is also Lipschitz continuous, implying stability [S1].

## Subtopics

### Feature Reconstruction via Composed Operator
An extension of the partially learned reconstruction scheme that integrates feature extraction (e.g., segmentation, object recognition) directly into the reconstruction process [S1]. It composes the learned reconstruction operator $\mathcal{T}_{\Theta}^{\dagger}$ with a differentiable feature extraction operator $\mathcal{R}: X \rightarrow \mathbb{F}$, where $\mathbb{F}$ is a vector space of features [S1]. The loss functional is defined using the composed operator $\mathcal{R} \circ \mathcal{T}_{\Theta}^{\dagger}$, enabling end-to-end optimization of task-dependent reconstruction schemes for general inverse problems [S1]. This approach overcomes the computational demands and limited feature extraction capabilities of traditional methods [S1].

## Operating characteristics
*   **Performance:** Numerical experiments on tomographic data demonstrate that the method yields notably better reconstructions than traditional Filtered Back Projection (FBP) and Total Variation (TV) regularization [S1].
*   **Data Efficiency:** The method performs especially well when the available training data is much smaller than the size of the parameter space, leveraging prior knowledge to compensate for limited data [S1].
*   **Generalization:** The method does not use an explicit regularization parameter; instead, regularization properties are implicitly contained in the training dataset [S1]. Changing the forward operator requires only modest fine-tuning, where existing parameters $\Theta$ can serve as an initial guess [S1].
*   **Limitations:** Rigorous convergence proofs for zero-error in noiseless scenarios when trained on noisy data are unavailable [S1].

## Background
The partially learned reconstruction scheme was motivated by the need to solve ill-posed inverse problems more effectively than classical iterative regularization schemes, which can become infeasible for large-scale data [S1]. It was presented in the context of tomographic reconstruction, comparing against FBP and TV regularization [S1]. The approach builds on the idea that integrating prior knowledge about the forward operator, data acquisition, noise models, and regularizers can significantly improve the performance of deep learning-based approaches [S1]. Future work includes tackling fully three-dimensional tomographic problems while training on two-dimensional data [S1].

## Sources
[S1] Solving ill-posed inverse problems using iterative deep neural networks, https://doi.org/10.1088/1361-6420/aa9581, fetched 2026-10-29
