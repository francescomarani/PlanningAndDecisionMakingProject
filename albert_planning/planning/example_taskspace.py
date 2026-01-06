"""
Example: Task-Space Goal with IK and 3D Visualization

This example shows how to:
1. Define a goal in task space (3D end-effector position)
2. Use PyBullet IK to compute the joint configuration
3. Run MPC in joint space
4. Visualize the 3D trajectory of the end-effector
"""

import warnings
import numpy as np
import pybullet as p
from urdfenvs.robots.generic_urdf.generic_diff_drive_robot import GenericDiffDriveRobot
from bar_env import BarEnvironment
from planning.simulation import AlbertSimulation
from plotting_3d import compute_ik_pybullet, plot_arm_results_3d


def main():
    # ========== CONFIGURATION ==========
    dt = 0.02  # 50 Hz
    ee_link_name = "mmrobot_hand"  # End-effector link name
    
    # Define goal in TASK SPACE (3D position)
    ee_target = np.array([0.5, -0.2, 0.6])  # [x, y, z] in meters
    
    print("\n" + "="*70)
    print("TASK-SPACE ARM MPC CONTROL")
    print("="*70)
    print(f"Goal (task space): {ee_target} [m]")
    print(f"End-effector link: {ee_link_name}")
    
    # ========== STEP 1: Compute IK ==========
    print("\nStep 1: Computing Inverse Kinematics...")
    print("-" * 70)
    
    # Temporary environment for IK computation
    robot = [
        GenericDiffDriveRobot(
            urdf="albert.urdf",
            mode="acc",
            actuated_wheels=["wheel_right_joint", "wheel_left_joint"],
            castor_wheels=["rotacastor_right_joint", "rotacastor_left_joint"],
            wheel_radius=0.08,
            wheel_distance=0.494,
            spawn_rotation=0,
            facing_direction='-y',
        ),
    ]
    
    env_ik = BarEnvironment(dt=dt, robots=robot, render=False)
    robot = env_ik._robots[0]
    

    ob_ik = env_ik.reset(
        pos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.0, 1.8, 0.5])
    )
    
    arm_idxs = []
    for idx in range(2, robot.n() - 1):  # exclude base (0,1) and last gripper joint
        joint_name = robot._joint_names[idx]
        # Skip gripper/finger joints
        if 'finger' in joint_name.lower() or 'gripper' in joint_name.lower():
            print(f"Skipping gripper joint at index {idx}: {joint_name}")
            continue
        arm_idxs.append(idx)
    
    # Get PyBullet joint indices for arm joints
    arm_pb_idxs = [robot._robot_joints[i] for i in arm_idxs]
    
    # Get initial joint configuration
    arm_states = p.getJointStates(robot._robot, arm_pb_idxs)
    q_init = np.array([st[0] for st in arm_states])
    print(f"Initial joint config: {q_init}")
    
    # Compute IK
    q_goal, ee_link_name, ee_link_idx = compute_ik_pybullet(robot, ee_target, ee_link_name, q_init=q_init, arm_joints=arm_pb_idxs)
    
    ob_ik = env_ik.reset(
        pos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.0, 1.8, 0.5])
    )
    
    # Get initial EE position for reference
    link_state_init = p.getLinkState(robot._robot, ee_link_idx)
    ee_start = np.array(link_state_init[0])
    
    print(f"Initial EE position: {ee_start}")
    print(f"Target EE position: {ee_target}")
    print(f"Distance to goal: {np.linalg.norm(ee_target - ee_start)*1000:.1f} mm")
    
    # env_ik.close()
    
    # ========== STEP 2: Run MPC ==========
    print("\nStep 2: Running MPC with Joint-Space Target...")
    print("-" * 70)
    
    sim = AlbertSimulation(
        robot=robot,
        dt=dt,
        Base_N=70,
        Arm_N=20,  # Short horizon for real-time
        T=0,
    )
    history, q_arm_hist, qd_arm_hist, u_arm_hist, joint_names = sim.run_albert_arm(
        robots=robot,
        env=env_ik, ob=ob_ik,
        render=True,  # Set to False for faster execution
        q_target=q_goal,
        ee_target=ee_target,
        max_steps=500,
        arm_pb_idxs=arm_pb_idxs
    )
    
    # ========== STEP 3: Visualize 3D Trajectory ==========
    print("\nStep 3: Computing and Plotting 3D Trajectory...")
    print("-" * 70)
    
    # Plot with 3D trajectory
    plot_arm_results_3d(
        q_arm_hist,
        qd_arm_hist,
        u_arm_hist,
        robot=robot,
        ee_link_name=ee_link_name,
        ee_link_idx=ee_link_idx,
        q_target=q_goal,
        ee_target=ee_target,
        ee_start=ee_start,
        dt=dt,
        joint_names=joint_names,
        arm_idxs=arm_pb_idxs,
        save_path='arm_mpc_3d_trajectory.png',
    )
    
    env_ik.close()
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print(f"3D trajectory visualization saved to: arm_mpc_3d_trajectory.png")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()