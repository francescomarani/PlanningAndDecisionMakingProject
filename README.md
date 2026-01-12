# Albert Mobile Manipulator - Barista Planning Project

This repository contains a PyBullet simulation of a mobile manipulator in a bar environment. The goal is to evaluate pick and place performance by comparing MPC-only control versus MPC combined with global planning (PRM, RRT, RRT*). The system includes a differential-drive base and a multi-DOF arm, and it runs end-to-end navigation and manipulation tasks in a cluttered scene.

Created by Javier Gil, Simone Utili, Núria Seguí, and Francesco Marani for the Planning and Decision Making course of the MSc Robotics program at TU Delft.

Final report: report/PDM_final_report.pdf

![](readme_imgs/env.png)

## Project idea

The project simulates a barista robot that navigates to a bottle, reaches it with the arm, and (optionally) places it at a second location. The intent is to compare:

- MPC alone (goal in the cost function)
- MPC tracking a global plan from PRM, RRT, or RRT*

## How it works

- The bar environment defines static furniture, optional dynamic obstacles, and named bottle poses.
- The base runs MPC either in planner mode (goal in cost) or tracker mode (follow a global plan).
- The arm runs MPC either in planner mode (IK goal in cost) or tracker mode (follow a joint-space plan).
- Global planners are PRM, RRT, and RRT* for the base; the arm uses PRM or RRT (RRT* falls back to RRT).
- The default task executes base approach and arm grasp; the place phase can be enabled in task_planner.py.
- Plots and metrics are generated at the end of a run.

## Setup

Commands below have not been fully tested on all machines. Please validate them in your environment.

From the repository root:

```bash
cd albert_planning
python3 -m venv venv
source venv/bin/activate
pip install -e .
cd planning
```

## Base command

```bash
python main.py --config default --render --approach_dist 0.6 --initial_x 4.0 --initial_y 2.0 --bottle_pose 0 --bottle_final_pose 1
```

## Project structure

- albert_planning/planning/main.py: CLI entry point
- albert_planning/planning/task_planner.py: task sequencing (base then arm)
- albert_planning/planning/mpc_controllers.py: base and arm MPC controllers
- albert_planning/planning/global_planners.py: PRM, RRT, RRT* for the base
- albert_planning/planning/arm_global_planners.py: PRM, RRT for the arm (RRT* falls back to RRT)
- albert_planning/planning/dynamics.py: base and arm dynamics
- albert_planning/planning/bar_env.py: bar environment, obstacles, bottle poses
- albert_planning/planning/configs.py: preset configurations

## Preset configurations

Default is MPC-only for both base and arm. The table below shows the exact planner choices from albert_planning/planning/configs.py.

| Config | Base mode | Base planner | Arm mode | Arm planner | Notes |
| --- | --- | --- | --- | --- | --- |
| default | planner | none | planner | none | MPC only for base and arm |
| tracker_prm | tracker | rrt | planner | none | name is historical; base uses RRT |
| tracker_rrt | tracker | rrt | planner | none | base uses RRT |
| tracker_rrt_star | tracker | rrt* | planner | none | base uses RRT* |
| arm_tracker_prm | planner | none | tracker | rrt | name is historical; arm uses RRT |
| arm_tracker_rrt | planner | none | tracker | rrt | arm uses RRT |
| both_tracker_prm | tracker | rrt* | tracker | rrt | both use tracking; planners are RRT* and RRT |
| both_tracker_mixed | tracker | rrt* | tracker | prm | base uses RRT*, arm uses PRM |

To list presets:

```bash
python main.py --list_configs
```

## Key CLI arguments

### Bottle pose selection

- --bottle_pose <index>
  - Selects a pose from BOTTLE_POSES in albert_planning/planning/bar_env.py
  - Also sets the target position to that pose
- --bottle_final_pose <index>
  - Selects the placement target from BOTTLE_POSES
  - The placement phase is currently disabled in task_planner.py (the task ends after grasp). Enable it to use this argument.

### Dynamic obstacles

- --dynamic_obstacles <int>: number of moving obstacles (0 disables)
- --dynamic_obs_speed <float>: obstacle speed in m/s
- --dynamic_obs_radius <float>: obstacle radius in m

## Results and plots

Plots are saved under:

- albert_planning/planning/PLOTS
- albert_planning/planning/Result Plots

Examples:

![](albert_planning/planning/PLOTS/arm_results.png)
![](albert_planning/planning/Result%20Plots/MPC_path.png)
![](albert_planning/planning/Result%20Plots/RRT_star_path.png)

## Trials (videos)

- https://www.youtube.com/watch?v=8MRPteQAve4
- https://youtu.be/gMZc4qK0IB0?si=QvLxtUtYgAtbLqFB
- https://youtu.be/tc6glKit_Fk?si=__FiP6poJfNYKey1

## Report

The final report is available at report/PDM_final_report.pdf.

## Authors

Javier Gil, Simone Utili, Núria Seguí, and Francesco Marani

MSc Robotics, Planning and Decision Making, TU Delft
