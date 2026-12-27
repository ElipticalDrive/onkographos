# Online Receding Horizon Replanning

Also called: Online Replanning Navigation Pipeline

## Overview
Online Receding Horizon Replanning is a vision-based robot navigation pipeline that combines a trajectory planner and a pose filter in a receding horizon loop to provide dynamic maneuvering through an environment using only an RGB camera for feedback [S1]. It solves the problem of navigating a robot equipped with a monocular camera through a pre-trained Neural Radiance Field (NeRF) by continuously re-optimizing the trajectory based on updated state beliefs derived from rendered image comparisons [S1]. Unlike static waypoint planners, this method allows the robot to change homotopy classes around obstacles in response to disturbances [S1].

## How it works
The method operates as a closed-loop system where a trajectory optimizer and a state estimator (pose filter) interact at each timestep [S1]. The trajectory optimizer uses the NeRF to evaluate collision metrics, while the state estimator uses the NeRF as a nonlinear measurement model to update the robot's pose belief based on captured images [S1].

**Inputs and Outputs:**
*   **Inputs:** Initial state prior $(\mu_0, \Sigma_0)$, goal state $x_{goal}$, trained NeRF model $\mathcal{N}$ of the environment [S1].
*   **Outputs:** Sequence of control actions $u$ executed by the robot [S1].

**Data Structures:**
*   **State Belief:** Represented by mean $\mu_t$ and covariance $\Sigma_t$ [S1].
*   **Waypoints:** A sequence $W$ of states defining the trajectory [S1].
*   **NeRF:** A neural network $\mathcal{N}$ that maps 3D coordinates and viewing directions to color and density, used for both collision checking and image synthesis [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the waypoint sequence $W$ using A* search between the initial mean state $\mu_0$ and the goal state $x_{goal}$ [S1].
2.  **Loop Condition:** Continue while the robot has not reached $x_{goal}$ [S1].
3.  **Trajectory Optimization:** Optimize the current waypoint sequence $W$ using `trajOpt` to minimize a NeRF-based collision metric, starting from the current mean state estimate [S1].
4.  **Action Extraction:** Extract the current state $x$ and the first control action $u[0]$ from the optimized trajectory $W$ [S1].
5.  **Image Capture:** The robot executes $u[0]$ and captures a noisy image $I$ from its onboard RGB camera [S1].
6.  **Pose Filtering:** Update the state belief $(\mu_t, \Sigma_t)$ using `poseFilter` with the new image $I$, the previous state belief $(\mu_{t-1}, \Sigma_{t-1})$, and the executed action $u[0]$ [S1].
7.  **Replanning Update:** Update the waypoint sequence $W$ by replacing the first waypoint with the new mean $\mu_t$ and keeping the remaining waypoints as a hot start [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def online_receding_horizon_replanning(initial_mu, initial_sigma, goal_state, nerf_model):
    # Step 1: Initialize waypoints using A* search between initial mean and goal [S1]
    waypoints = [initial_mu] + a_star_intermediate_points(initial_mu, goal_state) + [goal_state]
    
    current_mu = initial_mu
    current_sigma = initial_sigma
    
    # Step 2: Loop until goal is reached [S1]
    while vector_norm(current_mu - goal_state) > 1e-3:
        
        # Step 3: Optimize trajectory to minimize NeRF-based collision metric [S1]
        # Note: Exact optimization routine (e.g., SQP, gradient descent) is not specified in the source [Comment]
        waypoints = optimize_trajectory(waypoints, nerf_model)
        
        # Step 4: Extract states and actions from trajectory [S1]
        current_state = waypoints[0]
        first_action = waypoints[1] - waypoints[0]
        
        # Step 5: Execute action and capture image [S1]
        apply_control(first_action)
        image = capture_image()
        
        # Step 6: Update pose belief using NeRF as nonlinear measurement model [S1]
        # Note: Exact filter algorithm (e.g., EKF, particle filter) is not specified in the source [Comment]
        current_mu, current_sigma = update_pose_belief(image, current_mu, current_sigma, first_action, nerf_model)
        
        # Step 7: Update waypoints by replacing first with new mean, keeping rest [S1]
        # Source uses 1-indexed notation W[2:end]; Python uses 0-indexed waypoints[1:]
        if len(waypoints) > 1:
            waypoints = [current_mu] + waypoints[1:]
        else:
            waypoints = [current_mu]
            
    return

# Helper definitions to ensure self-contained pseudocode
def a_star_intermediate_points(start, goal):
    # Standard A* pathfinding on state space [G]
    return [start + (goal - start) * i / 5 for i in range(1, 5)]

def vector_norm(v):
    return sum(x**2 for x in v)**0.5

def optimize_trajectory(waypoints, nerf_model):
    # Minimizes NeRF-based collision metric along waypoints [S1]
    # Exact algorithm not specified [Comment]
    return waypoints

def apply_control(action):
    # Executes control action in simulation/environment [S1]
    pass

def capture_image():
    # Captures noisy RGB image from onboard camera [S1]
    return None

def update_pose_belief(image, mu, sigma, action, nerf_model):
    # Updates belief using NeRF as nonlinear measurement model [S1]
    # Exact filter algorithm not specified [Comment]
    return mu, sigma
```

**Formulas and Definitions:**
*   **Ray Casting for NeRF:** The NeRF evaluates density $\sigma$ and color $C$ along rays. For a ray $r(t) = o + td$, the rendered color is computed via volume rendering integration [G].
*   **Collision Metric:** The trajectory optimizer minimizes a metric based on the NeRF's density output at points approximating the robot body $B$ [S1].
*   **Pose Filter:** The filter treats the NeRF as a nonlinear measurement model to update the belief $(\mu_t, \Sigma_t)$ [S1].

**Parameters and Typical Values:**
*   **Robot Model:** Differentially flat robot model (e.g., quadrotor) [S1].
*   **Body Approximation:** Finite collection of points $B$ for collision checking [S1].
*   **Scene Examples:** Playground, church, Stonehenge (simulated) [S1].

**Edge Cases and Pitfalls:**
*   **Model Mismatch:** The method is evaluated on ground truth mesh models despite being trained on NeRFs, demonstrating robustness to mismatch, but performance may degrade if the NeRF is significantly inaccurate [S1].
*   **Disturbances:** The system is designed to handle disturbances by changing homotopy classes, which is difficult for static waypoint planners [S1].

## Subtopics

### Trajectory Optimization
Uses a NeRF-based collision metric to plan paths for differentially flat robots [S1]. It differs from existing differential flatness-based planners that use static waypoints by enabling dynamic replanning [S1]. Choose this when the environment is represented by a NeRF and collision avoidance is critical [S1].

### Pose Filtering
Uses the NeRF as a nonlinear measurement model to estimate robot state from RGB images [S1]. Choose this when dynamic replanning around obstacles is needed in a NeRF-represented environment using only an RGB camera [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The loop involves A* initialization, trajectory optimization, and pose filtering at each timestep [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Demonstrated in high-fidelity simulation environments (playground, church, Stonehenge) [S1]. The planner responds to vertical disturbances by opting to fly above arches rather than below, demonstrating dynamic replanning capabilities [S1].
*   **Strengths:** Allows dynamic maneuvering using only an RGB camera; enables changing homotopy classes around obstacles; modular design separates perception and control [S1].
*   **Limitations:** Requires a pre-trained NeRF of the environment; performance depends on the accuracy of the NeRF; computationally intensive due to repeated NeRF queries for both planning and filtering [S1].
*   **When to Use:** Vision-only navigation in environments where a NeRF has been pre-trained and the robot has limited sensing (monocular camera) [S1].
*   **When Not to Use:** Real-world deployment without significant simulation-to-reality gap handling; environments where NeRF training is not feasible or accurate [S1].

## Background
The method was introduced in "Vision-Only Robot Navigation in a Neural Radiance World" [S1]. It builds on the concept of using Neural Radiance Fields (NeRFs) not just for visualization, but as a geometric representation for robot navigation and localization [S1]. The work addresses the limitations of existing vision-only navigation systems that either rely on end-to-end learning with specific training data or lack the ability to dynamically replan in response to disturbances [S1]. It demonstrates the utility of NeRFs for both planning (collision avoidance) and localization (pose estimation) in a unified framework [S1].

## Sources
[S1] Vision-Only Robot Navigation in a Neural Radiance World, https://doi.org/10.1109/lra.2022.3150497, fetched 2026-10-26
