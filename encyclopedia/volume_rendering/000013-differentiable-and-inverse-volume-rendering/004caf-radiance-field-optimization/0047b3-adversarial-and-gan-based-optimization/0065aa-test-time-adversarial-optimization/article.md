# Test-time Adversarial Optimization

Also called: Adversarial refinement, Discriminator test-time optimization

## Overview
Test-time adversarial optimization is a post-processing step that refines generated results (such as virtual object insertions or lighting predictions) at inference time by minimizing an adversarial loss [S1]. It addresses artifacts like incorrect shadow directions or erroneous specular highlights that arise from low-resolution rendering during end-to-end training [S1]. Unlike training-time GANs which optimize network weights globally, this method optimizes specific scene parameters or network weights for a single input instance using a frozen discriminator [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Initial editing result $\hat{I}_{edit}$ (e.g., image with inserted object), a discriminator $D$, and optionally a lighting prediction network with weights $\Theta$ [S1].
*   **Outputs:** Refined result $\hat{I}_{edit}'$ or optimized weights $\Theta'$ that minimize the adversarial loss [S1].

**Data Structures:**
*   **Discriminator $D$:** A neural network trained to distinguish real images from generated ones [S1].
*   **Lighting Prediction Network:** A network predicting lighting parameters [S1].
*   **Optimizer:** Adam optimizer with learning rate $1e-4$ [S1].
*   **Exact Layouts:** Not given in the sources.

**Steps:**
1.  **Initialization:** Load the discriminator $D$ and the initial result $\hat{I}_{edit}$ (or the lighting network weights $\Theta$) from the middle of the training process (e.g., 10-th epoch) [S1].
2.  **Forward Pass:** Generate the current prediction $\hat{I}_{edit}$ using the current parameters [S1].
3.  **Loss Computation:** Calculate the adversarial loss $L_{adv} = -D(\hat{I}_{edit})$ [S1].
4.  **Backward Pass:** Compute gradients $\nabla_\Theta L_{adv}$ with respect to the lighting prediction network weights $\Theta$ (or other scene parameters) [S1]. The discriminator $D$ and any pre-trained sky decoders are kept frozen [S1].
5.  **Parameter Update:** Update $\Theta$ using the Adam optimizer with a learning rate of $1e-4$ [S1].
6.  **Iteration:** Repeat steps 2-5 for a small number of iterations (e.g., 5-10) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def test_time_adversarial_optimization(initial_edit, discriminator, lighting_net, num_iterations=10):
    # Initialize Adam optimizer for lighting network weights Theta with lr=1e-4 [S1]
    optimizer = Adam(params=lighting_net.parameters(), lr=1e-4)
    
    for step in range(num_iterations):
        optimizer.zero_grad()
        
        # Forward pass: generate current prediction
        current_edit = lighting_net(initial_edit)
        
        # Loss computation: L_adv = -D(I_edit) [S1]
        discriminator_score = discriminator(current_edit)
        loss = -discriminator_score
        
        # Backward pass: compute gradients w.r.t. lighting weights [S1]
        loss.backward()
        
        # Parameter update: Adam step [S1]
        optimizer.step()
        
    # Final render with optimized weights
    optimized_edit = lighting_net(initial_edit)
    return optimized_edit

class Adam:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.state = {p: {'m': 0.0, 'v': 0.0} for p in self.params}
        self.t = 0
        
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
                
    def step(self):
        self.t += 1
        for p in self.params:
            if p.grad is None: continue
            g = p.grad
            m = self.state[p]['m']
            v = self.state[p]['v']
            # Standard Adam update (beta1=0.9, beta2=0.999, eps=1e-8) [G]
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            m_hat = m / (1 - 0.9**self.t)
            v_hat = v / (1 - 0.999**self.t)
            p.data -= self.lr * m_hat / (v_hat.sqrt() + 1e-8)
```

**Parameters:**
*   **Learning Rate:** $1e-4$ [S1].
*   **Optimizer:** Adam [S1].
*   **Iterations:** Typically 5-10 iterations [S1].

**Edge Cases and Pitfalls:**
*   **Low-Resolution Artifacts:** Initial edits may contain pixelated effects or incorrect shadows due to low-resolution rendering during end-to-end training [S1]. This method corrects these specific artifacts [S1].
*   **Discriminator State:** The discriminator should be taken from the middle of training (e.g., 10-th epoch) rather than the final state, as it captures the “photorealism” signal implicitly perceived during training [S1].
*   **Frozen Components:** The discriminator and pre-trained sky decoder must remain frozen to ensure the optimization only adjusts the target parameters (lighting/insertion) [S1].

## Subtopics

### Test-time Adversarial Optimization for Lighting Prediction
A specific application focused on optimizing lighting prediction network weights $\Theta$ to minimize the discriminator loss $L_{adv} = -D(\hat{I}_{edit})$ [S1]. It is chosen when the goal is to correct lighting-specific artifacts (e.g., wrong shadow direction, incorrect highlights) in virtual object insertion [S1]. It differs from general adversarial refinement by specifically targeting the lighting prediction network's weights while keeping the discriminator and pre-trained sky decoder frozen [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. Adds latency to inference as it is performed per instance [S1].
*   **Memory Complexity:** Not given in the sources [S1]. Requires memory for the discriminator and lighting prediction network [S1].
*   **Strengths:** Corrects high-frequency artifacts (shadows, highlights) difficult to learn during standard training due to resolution limits [S1]. Improves perceptual realism and user preference [S1].
*   **Limitations:** Adds inference time [S1].
*   **When to Use:** When virtual object insertion results exhibit lighting inconsistencies (wrong shadows, erroneous highlights) despite good geometric alignment [S1].
*   **When Not to Use:** When real-time inference is critical and added latency is unacceptable [S1]. When the discriminator is not available or not trained [S1].

## Background
Originated in the context of Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion [S1]. The method was introduced to address the limitation of generating realistic cast shadows and handling extreme HDR in outdoor scenes [S1]. It leverages the discriminator's implicit understanding of photorealism to refine lighting predictions at test time [S1].

## Sources
[S1] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
