# Neural Network for Transfer Function Parameterization

Also called: Back-propagation network, MLP for TF Parameterization, Multi-layer perceptron, Multilayer Feed-Forward Neural Network for 2D Histogram Pattern Recognition

## Overview
This method uses a trained multilayer feed-forward neural network to automatically determine the position and size of Gaussian filters for 2D transfer functions in volume rendering, based on input patterns from a 2D histogram of attenuation coefficient and gradient magnitude [S1, unofficial]. It solves the problem of manual transfer function setup by converting histogram features into network inputs, allowing the network to predict filter parameters that highlight specific materials [S1, unofficial]. Unlike sibling methods that may predict peak locations or use large language models, this approach directly parameterizes Gaussian filters via pattern recognition on reduced histogram data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D histogram of attenuation coefficient vs. gradient magnitude, originally a 256x256 grayscale image [S1, unofficial].
*   **Output:** 8 values representing the x and y positions and x and y sizes for two Gaussian filters: $xpos_1, ypos_1, xsize_1, ysize_1, xpos_2, ypos_2, xsize_2, ysize_2$ [S1, unofficial].

**Data Structures:**
The network architecture consists of three layers:
1.  **Input Layer:** 2048 neurons, resulting from preprocessing the 256x256 histogram [S1, unofficial].
2.  **Hidden Layer:** 1 hidden layer with 16 neurons [S1, unofficial].
3.  **Output Layer:** 8 neurons [S1, unofficial].

**Preprocessing Steps:**
Before feeding the histogram into the network, the following steps are applied to reduce input size and remove noise [S1, unofficial]:
1.  Remove the upper half of the 256x256 histogram, keeping only the lower half [S1, unofficial].
2.  Downscale the remaining histogram by a factor of 4 to yield 2048 inputs and smooth out noise from tuples with few assigned voxels [S1, unofficial].

**Neural Network Architecture and Training:**
The network is a multilayer feed-forward network trained using the back-propagation algorithm [S1, unofficial].

**Formulas:**
*   **Neuron Output:** For a neuron $j$ in the current layer, the output $y_j$ is computed as [S1, unofficial]:
    $$ y_j = f\left(\theta + \sum_i w_{ij} * y_i\right) $$
    Where:
    *   $i$ is the index of a neuron in the previous layer [S1, unofficial].
    *   $j$ is the index of the current neuron [S1, unofficial].
    *   $y_i$ is the output of the previous neuron [S1, unofficial].
    *   $w_{ij}$ is the weight connecting neuron $i$ to neuron $j$ [S1, unofficial].
    *   $\theta$ is the threshold [S1, unofficial].
    *   $f$ is the activation function [S1, unofficial].
    *   For the input layer: $y_i = f(\theta + x_i)$ [S1, unofficial].

*   **Activation Function:** A logistic sigmoid function is used [S1, unofficial]:
    $$ f(x) = \frac{1}{1+e^{-x}} $$
    Its derivative, required for back-propagation, is calculated using the output value $y$ [S1, unofficial]:
    $$ y' = y * (1 - y) $$

*   **Error Delta (Output Layer):** For an output neuron $f$, the error delta $\delta_f$ is calculated as [S1, unofficial]:
    $$ \delta_f = y'_f * (desired_f - y_f) $$
    Where $y'_f$ is the derivative of the activation function at the output neuron's output point [S1, unofficial], $desired_f$ is the target value [S1, unofficial], and $y_f$ is the actual output [S1, unofficial].

*   **Weight Update Rule:** Weights are updated using the rule [S1, unofficial]:
    $$ w_{ij} = w_{ij} + \eta * \delta_j * y_i $$
    Where:
    *   $\eta$ is the learning rate (0.05 to 0.3) [S1, unofficial].
    *   $\delta_j$ is the error delta of the neuron the weight leads into [S1, unofficial].
    *   $y_i$ is the output of the neuron the weight comes from [S1, unofficial].

**Parameters:**
*   **Learning Rate ($\eta$):** A small value, typically between 0.05 and 0.3 [S1, unofficial].
*   **Training Samples:** Networks trained with 4 samples provide nearly the same results as those trained with 6, 8, or 10 samples, due to the typical shape of histograms [S1, unofficial].
*   **Validation:** A validation set is used to test capabilities before implementation to avoid over-training [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(y):
    return y * (1.0 - y)

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        # Initialize weights with small random values
        self.w_hidden = [[0.0 for _ in range(hidden_size)] for _ in range(input_size)]
        self.w_output = [[0.0 for _ in range(output_size)] for _ in range(hidden_size)]
        # Thresholds (biases)
        self.theta_hidden = [0.0 for _ in range(hidden_size)]
        self.theta_output = [0.0 for _ in range(output_size)]

    def forward(self, inputs):
        hidden_outputs = []
        for j in range(self.hidden_size):
            sum_val = self.theta_hidden[j]
            for i in range(self.input_size):
                sum_val += self.w_hidden[i][j] * inputs[i]
            hidden_outputs.append(sigmoid(sum_val))
        output_outputs = []
        for k in range(self.output_size):
            sum_val = self.theta_output[k]
            for j in range(self.hidden_size):
                sum_val += self.w_output[j][k] * hidden_outputs[j]
            output_outputs.append(sigmoid(sum_val))
        return hidden_outputs, output_outputs

    def train(self, inputs, targets, learning_rate):
        hidden_outputs, output_outputs = self.forward(inputs)
        # Output deltas
        output_deltas = []
        for k in range(self.output_size):
            y_prime = sigmoid_derivative(output_outputs[k])
            delta = y_prime * (targets[k] - output_outputs[k])
            output_deltas.append(delta)
        # Update output weights
        for j in range(self.hidden_size):
            for k in range(self.output_size):
                self.w_output[j][k] += learning_rate * output_deltas[k] * hidden_outputs[j]
        # Hidden deltas
        hidden_deltas = []
        for j in range(self.hidden_size):
            sum_error = 0.0
            for k in range(self.output_size):
                sum_error += output_deltas[k] * self.w_output[j][k]
            y_prime = sigmoid_derivative(hidden_outputs[j])
            hidden_deltas.append(y_prime * sum_error)
        # Update input weights
        for i in range(self.input_size):
            for j in range(self.hidden_size):
                self.w_hidden[i][j] += learning_rate * hidden_deltas[j] * inputs[i]
        # Update thresholds
        for j in range(self.hidden_size):
            self.theta_hidden[j] += learning_rate * hidden_deltas[j]
        for k in range(self.output_size):
            self.theta_output[k] += learning_rate * output_deltas[k]

def preprocess_histogram(histogram_256x256):
    # Step 1: Remove upper half, keep lower half
    lower_half = histogram_256x256[:128]
    # Step 2: Downscale by factor of 4 to 2048 inputs (implementation not specified in sources) [G]
    # Standard average pooling or strided sampling would be used here.
    return [0.0] * 2048

def load_training_data():
    # Returns list of (histogram_256x256, [8 targets])
    return []

def validate(network, data):
    # Returns validation error
    return 0.0

def train_network():
    nn = NeuralNetwork(input_size=2048, hidden_size=16, output_size=8)
    learning_rate = 0.1
    training_samples = load_training_data()
    max_epochs = 1000
    threshold = 0.01
    validation_data = load_training_data()

    for epoch in range(max_epochs):
        for histogram, targets in training_samples:
            inputs = preprocess_histogram(histogram)
            nn.train(inputs, targets, learning_rate)
        if validate(nn, validation_data) > threshold:
            break
```

## Operating characteristics
*   **Time Complexity:** Filter positioning time is reduced from 1-3 minutes to 10-30 seconds for fine-tuning after automatic generation [S1, unofficial].
*   **Memory Complexity:** The reduced input size (2048 neurons) significantly lowers memory requirements for weights compared to a full 256x256 input (which would require 16MB just for weights with 64 neurons in the second layer) [S1, unofficial].
*   **Performance:** Networks trained with 4 samples provide nearly the same results as those trained with 6, 8, or 10 samples, due to the typical shape of histograms [S1, unofficial].
*   **Strengths:** Automates filter setup, reduces manual effort, and improves generalization by removing noise through downscaling [S1, unofficial].
*   **Limitations:** Prone to over-training if not validated; requires a training set of manually labeled examples; limited to the types of histograms seen during training (e.g., heart CT scans) [S1, unofficial].
*   **When to use:** When automatic setup of 2D transfer functions for specific medical scan types (e.g., heart CT) is needed to save time [S1, unofficial].
*   **When not to use:** For datasets with atypical histogram shapes not represented in the training set, or when high precision manual tuning is required beyond the network's predictive ability [S1, unofficial].

## Background
This method was developed for use in the VolumeStudio software for automatic filter setup in 3D medical scan visualization [S1, unofficial]. It was conceived based on the properties of 2D histograms (showing attenuation coefficient and gradient magnitude) and the experience with neural networks [S1, unofficial]. The approach was evaluated on heart CT scans, where distinctive features like circular spots and arches in the histogram guide the transfer function setup [S1, unofficial]. The work is described in a preprint titled "Neural networks in 3D medical scan visualization" [S1, unofficial].

## Sources
[S1] Neural networks in 3D medical scan visualization, https://doi.org/10.48550/arxiv.0806.2925, fetched 2026-10-26 (unofficial)
