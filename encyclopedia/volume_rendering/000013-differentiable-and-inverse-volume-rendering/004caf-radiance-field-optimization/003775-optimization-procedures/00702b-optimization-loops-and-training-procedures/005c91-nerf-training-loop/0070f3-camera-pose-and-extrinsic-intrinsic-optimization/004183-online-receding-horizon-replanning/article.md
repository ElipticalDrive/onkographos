# Online Receding Horizon Replanning

Also called: Online Replanning Navigation Pipeline

## Overview
Online Receding Horizon Replanning is a vision-based robot navigation pipeline that combines a trajectory planner and a pose filter in a receding horizon loop to provide dynamic maneuvering through an environment using only an RGB camera for feedback [S1]. It solves the problem of navigating a robot equipped with a monocular camera through a pre-trained Neural Radiance Field (NeRF) by continuously re-optimizing the trajectory based on updated state beliefs derived from rendered image comparisons [S1]. Unlike static waypoint planners, this method allows the robot to change homotopy classes around obstacles in response to disturbances [S1].

## How it works
The method operates as a closed-loop system where a trajectory optimizer and a state estimator (pose filter) interact at each timestep. The trajectory optimizer uses the NeRF to evaluate collision probabilities, while the state estimator uses the NeRF as a nonlinear measurement model to update the robot's pose belief based on captured images [S1].

**Inputs and Outputs:**
*   **Inputs:** Initial state prior $(\mu_0, \Sigma_0)$, goal state $x_{goal}$, trained NeRF model $\mathcal{N}$ of the environment.
*   **Outputs:** Sequence of control actions $u$ executed by the robot.

**Data Structures:**
*   **State Belief:** Represented by mean $\mu_t$ and covariance $\Sigma_t$.
*   **Waypoints:** A sequence $W$ of states defining the trajectory.
*   **NeRF:** A neural network $\mathcal{N}$ that maps 3D coordinates and viewing directions to color and density, used for both collision checking and image synthesis [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the waypoint sequence $W$ using A* search between the initial mean state $\mu_0$ and the goal state $x_{goal}$ [S1].
2.  **Loop Condition:** Continue while the robot has not reached $x_{goal}$ [S1].
3.  **Trajectory Optimization:** Optimize the current waypoint sequence $W$ using `trajOpt` to minimize a NeRF-based collision metric, starting from the current mean state estimate [S1].
4.  **Action Extraction:** Extract the current state $x$ and the first control action $u[0]$ from the optimized trajectory $W$ [S1].
5.  **Image Capture:** The robot executes $u[0]$ and captures a noisy image $I$ from its onboard RGB camera [S1].
6.  **Pose Filtering:** Update the state belief $(\mu_t, \Sigma_t)$ using `poseFilter` with the new image $I$, the previous state belief $(\mu_{t-1}, \Sigma_{t-1})$, and the executed action $u[0]$ [S1].
7.  **Replanning Update:** Update the waypoint sequence $W$ by replacing the first waypoint with the new mean $\mu_t$ and keeping the remaining waypoints $W[2:end]$ as a hot start [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def online_receding_horizon_replanning(initial_prior_mu, initial_prior_sigma, goal_state, nerf_model):
    """
    Implements the Online Receding Horizon Replanning pipeline.
    
    Args:
        initial_prior_mu: Initial mean state estimate (vector).
        initial_prior_sigma: Initial covariance matrix (matrix).
        goal_state: Desired final state (vector).
        nerf_model: Trained NeRF model of the environment.
        
    Returns:
        None. Executes actions until goal is reached.
    """
    # Step 1: Initialize waypoints using A*
    # Note: A* here operates on the state space defined by the robot's differential flatness
    waypoints = a_star_search(initial_prior_mu, goal_state)
    
    current_mu = initial_prior_mu
    current_sigma = initial_prior_sigma
    
    # Step 2: Loop until goal is reached
    while not is_at_goal(current_mu, goal_state):
        
        # Step 3: Optimize trajectory
        # trajOpt minimizes a NeRF-based collision metric
        # It uses the current waypoints as a hot start
        waypoints = traj_optimization(waypoints, nerf_model)
        
        # Step 4: Get states and actions
        # Extract the first control action to execute
        current_state, first_action = get_states_and_actions(waypoints)
        
        # Step 5: Execute action and capture image
        # The robot applies the first control action
        execute_action(first_action)
        
        # Capture noisy image from onboard RGB camera
        image = get_camera_image()
        
        # Step 6: Update pose belief
        # poseFilter uses the NeRF as a nonlinear measurement model
        # It generates a posterior belief over the new state
        current_mu, current_sigma = pose_filter(
            image=image,
            previous_mu=current_mu,
            previous_sigma=current_sigma,
            action=first_action,
            nerf_model=nerf_model
        )
        
        # Step 7: Update waypoints for next iteration
        # Replace first waypoint with new mean, keep rest
        # This effectively shifts the horizon
        if len(waypoints) > 1:
            waypoints = [current_mu] + waypoints[1:]
        else:
            # Fallback if only one waypoint remains (should be goal)
            waypoints = [current_mu]
            
    return
```

**Formulas and Definitions:**
*   **Ray Casting for NeRF:** The NeRF evaluates density $\sigma$ and color $C$ along rays. For a ray $r(t) = o + td$, the rendered color is computed via volume rendering integration [G].
*   **Collision Metric:** The trajectory optimizer minimizes a metric based on the NeRF's density output at points approximating the robot body $B$. Collision probability is high where $\sigma$ is high [S1].
*   **Pose Filter:** The filter treats the NeRF as a nonlinear measurement model. It compares the captured image $I$ with images synthesized from the NeRF at the predicted pose to update the belief $(\mu_t, \Sigma_t)$ [S1].

**Parameters and Typical Values:**
*   **Robot Model:** Differentially flat robot model (e.g., quadrotor) [S1].
*   **Body Approximation:** Finite collection of points $B$ for collision checking [S1].
*   **Scene Examples:** Playground, church, Stonehenge (simulated) [S1].

**Edge Cases and Pitfalls:**
*   **Model Mismatch:** The method is evaluated on ground truth mesh models despite being trained on NeRFs, demonstrating robustness to mismatch, but performance may degrade if the NeRF is significantly inaccurate [S1].
*   **Disturbances:** The system is designed to handle disturbances by changing homotopy classes, which is difficult for static waypoint planners [S1].

## Subtopics

### Trajectory Optimization
Uses a NeRF-based collision metric to plan paths for differentially flat robots. It differs from standard geometric planners by using the learned implicit representation for collision checking. Choose this when the environment is represented by a NeRF and collision avoidance is critical. [Link to Trajectory Optimization details if available, otherwise link to Parent].

### Pose Filtering
Uses the NeRF as a nonlinear measurement model to estimate robot state from RGB images. It differs from traditional visual odometry by leveraging the global consistency of the NeRF. Choose this when precise localization is required in a NeRF-represented environment. [Link to Pose Filtering details if available, otherwise link to Parent].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The loop involves A* initialization, trajectory optimization, and pose filtering at each timestep.
*   **Memory Complexity:** Depends on the size of the NeRF model and the state covariance matrices.
*   **Measured Performance:** Demonstrated in high-fidelity simulation environments (playground, church, Stonehenge) [S1]. The planner responds to vertical disturbances by opting to fly above arches rather than below, demonstrating dynamic replanning capabilities [S1].
*   **Strengths:** Allows dynamic maneuvering using only an RGB camera; enables changing homotopy classes around obstacles; modular design separates perception and control [S1].
*   **Limitations:** Requires a pre-trained NeRF of the environment; performance depends on the accuracy of the NeRF; computationally intensive due to repeated NeRF queries for both planning and filtering [S1].
*   **When to Use:** Vision-only navigation in environments where a NeRF has been pre-trained and the robot has limited sensing (monocular camera).
*   **When Not to Use:** Real-world deployment without significant simulation-to-reality gap handling; environments where NeRF training is not feasible or accurate.

## Background
The method was introduced in "Vision-Only Robot Navigation in a Neural Radiance World" [S1]. It builds on the concept of using Neural Radiance Fields (NeRFs) not just for visualization, but as a geometric representation for robot navigation and localization [S1]. The work addresses the limitations of existing vision-only navigation systems that either rely on end-to-end learning with specific training data or lack the ability to dynamically replan in response to disturbances [S1]. It demonstrates the utility of NeRFs for both planning (collision avoidance) and localization (pose estimation) in a unified framework [S1].

## Sources
[S1] Vision-Only Robot Navigation in a Neural Radiance World, https://doi.org/10.1109/lra.2022.3150497, fetched 2026-10-26
