
"""
Enhanced plotting for arm MPC with 3D end-effector trajectory visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pybullet as p


def compute_fk_trajectory(robot, q_hist, ee_link_name, ee_link_idx, arm_idxs):
    """
    Compute forward kinematics for entire trajectory.
    
    Args:
        robot: Robot instance with PyBullet
        q_hist: (n_joints, T) joint position history
        ee_link_name: name of end-effector link
    
    Returns:
        ee_pos_hist: (3, T) end-effector positions [x, y, z]
        ee_orn_hist: (4, T) end-effector orientations [qx, qy, qz, qw]
    """
    n_joints, T = q_hist.shape
    ee_pos_hist = np.zeros((3, T))
    ee_orn_hist = np.zeros((4, T))
    # Base reset to fixed position for FK consistency!!
    p.resetBasePositionAndOrientation(
        robot._robot,
        [0.0, 0.0, 0.15],  # Stessa posizione del secondo caso
        [0.0, 0.0, 0.0, 1.0]  # Orientazione identità
    )
    for t in range(T):
        # Set joint positions in PyBullet
        for i, joint_idx in enumerate(arm_idxs):
            p.resetJointState(robot._robot, joint_idx, q_hist[i, t])
        
        # Get end-effector state
        link_state = p.getLinkState(robot._robot, ee_link_idx)
        ee_pos_hist[:, t] = np.array(link_state[0])  # World position
        ee_orn_hist[:, t] = link_state[1]  # World orientation (quaternion)
    
    return ee_pos_hist, ee_orn_hist

def plot_arm_results_3d(q_arm_hist, qd_arm_hist, u_arm_hist, 
                        robot, ee_link_name, ee_link_idx,
                        q_target=None, ee_target=None, ee_start=None,
                        dt=0.02, joint_names=None, 
                        arm_idxs=None,
                        save_path='arm_mpc_results_3d.png'):
    """
    Plot comprehensive arm MPC results including 3D end-effector trajectory.
    
    Args:
        q_arm_hist: (n_joints, T+1) joint position history
        qd_arm_hist: (n_joints, T+1) joint velocity history
        u_arm_hist: (n_joints, T) commanded joint accelerations
        robot: Robot instance for FK computation
        ee_link_name: name of end-effector link
        q_target: target joint configuration (optional)
        ee_target: target end-effector position [x, y, z] (optional)
        ee_start: start end-effector position [x, y, z] (optional)
        dt: simulation timestep
        joint_names: list of joint names
        save_path: where to save figure
    """
    # Compute FK for entire trajectory
    print("Computing forward kinematics for trajectory...")
    ee_pos_hist, ee_orn_hist = compute_fk_trajectory(robot, q_arm_hist, ee_link_name, ee_link_idx, arm_idxs)
    
    print("COMPARING EE START POSE AND FIRST SAMPLE IN TRAJECTORY:")
    print(f"EE start provided: {ee_start}")
    print(f"EE start from trajectory: {ee_pos_hist[:,0]}")
    print(f"EE orientation from trajectory: {ee_orn_hist[:,0]}")
    
    n_joints, steps = q_arm_hist.shape
    T = steps - 1
    time_q = np.arange(steps) * dt
    time_u = np.arange(u_arm_hist.shape[1]) * dt
    
    # Create figure with 3D subplot
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3,
                         left=0.06, right=0.97, top=0.94, bottom=0.05)
    
    # ============= 3D End-Effector Trajectory (LARGE) =============
    ax_3d = fig.add_subplot(gs[:2, :2], projection='3d')
    
    # Plot trajectory
    ax_3d.plot(ee_pos_hist[0, :], ee_pos_hist[1, :], ee_pos_hist[2, :],
              'b-', linewidth=2.5, label='EE trajectory', alpha=0.8)
    
    # Start position
    if ee_start is not None:
        ax_3d.scatter(*ee_start, color='green', s=200, marker='o',
                     edgecolors='darkgreen', linewidths=3, label='Start', zorder=10)
    else:
        print("⚠️  No ee_start provided, using first position in trajectory as start.")
        raise ValueError("ee_start must be provided for start position marker.")
    
    # End position
    ax_3d.scatter(ee_pos_hist[0, -1], ee_pos_hist[1, -1], ee_pos_hist[2, -1],
                 color='blue', s=150, marker='s',
                 edgecolors='darkblue', linewidths=2, label='End', zorder=10)
    
    # Target position
    if ee_target is not None:
        ax_3d.scatter(*ee_target, color='red', s=250, marker='*',
                     edgecolors='darkred', linewidths=2, label='Target', zorder=10)
        
        # Draw target sphere (tolerance region)
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        radius = 0.02  # 2cm tolerance sphere
        x_sphere = ee_target[0] + radius * np.cos(u) * np.sin(v)
        y_sphere = ee_target[1] + radius * np.sin(u) * np.sin(v)
        z_sphere = ee_target[2] + radius * np.cos(v)
        ax_3d.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.15, color='red')
    
    # Orientation arrows along trajectory (every N points)
    arrow_step = max(1, steps // 15)
    for i in range(0, steps, arrow_step):
        # Convert quaternion to rotation matrix to get forward direction
        qx, qy, qz, qw = ee_orn_hist[:, i]
        # Simple forward direction (z-axis of EE frame)
        # For better viz, you'd convert quaternion to rotation matrix
        arrow_len = 0.05
        # Simplified: just show some direction
        ax_3d.quiver(ee_pos_hist[0, i], ee_pos_hist[1, i], ee_pos_hist[2, i],
                    arrow_len, 0, 0, color='orange', alpha=0.5, arrow_length_ratio=0.3)
    
    ax_3d.set_xlabel('X [m]', fontsize=11, labelpad=8)
    ax_3d.set_ylabel('Y [m]', fontsize=11, labelpad=8)
    ax_3d.set_zlabel('Z [m]', fontsize=11, labelpad=8)
    ax_3d.set_title('End-Effector 3D Trajectory (Task Space)', 
                   fontsize=14, fontweight='bold', pad=15)
    ax_3d.legend(fontsize=10, loc='upper left')
    ax_3d.grid(True, alpha=0.3)
    
    # Set aspect ratio to equal
    max_range = np.array([ee_pos_hist[0].max()-ee_pos_hist[0].min(),
                         ee_pos_hist[1].max()-ee_pos_hist[1].min(),
                         ee_pos_hist[2].max()-ee_pos_hist[2].min()]).max() / 2.0
    mid_x = (ee_pos_hist[0].max()+ee_pos_hist[0].min()) * 0.5
    mid_y = (ee_pos_hist[1].max()+ee_pos_hist[1].min()) * 0.5
    mid_z = (ee_pos_hist[2].max()+ee_pos_hist[2].min()) * 0.5
    ax_3d.set_xlim(mid_x - max_range, mid_x + max_range)
    ax_3d.set_ylim(mid_y - max_range, mid_y + max_range)
    ax_3d.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # ============= Joint Positions =============
    ax1 = fig.add_subplot(gs[0, 2])
    for j in range(min(n_joints, 7)):  # Limit to 7 for clarity
        label = joint_names[j] if joint_names and j < len(joint_names) else f"q{j}"
        ax1.plot(time_q, q_arm_hist[j, :], label=label, linewidth=1.5)
    if q_target is not None:
        for j in range(min(n_joints, 7)):
            ax1.axhline(y=q_target[j], color=f'C{j}', linestyle='--', alpha=0.4, linewidth=1)
    ax1.set_xlabel("Time [s]", fontsize=9)
    ax1.set_ylabel("Position [rad]", fontsize=9)
    ax1.set_title("Joint Positions", fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)
    
    # ============= Joint Velocities =============
    ax2 = fig.add_subplot(gs[1, 2])
    for j in range(min(n_joints, 7)):
        label = joint_names[j] if joint_names and j < len(joint_names) else f"qd{j}"
        ax2.plot(time_q, qd_arm_hist[j, :], label=label, linewidth=1.5)
    ax2.set_xlabel("Time [s]", fontsize=9)
    ax2.set_ylabel("Velocity [rad/s]", fontsize=9)
    ax2.set_title("Joint Velocities", fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7, ncol=2)
    
    # ============= EE Position vs Time =============
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(time_q, ee_pos_hist[0, :], 'r-', label='x', linewidth=2)
    ax3.plot(time_q, ee_pos_hist[1, :], 'g-', label='y', linewidth=2)
    ax3.plot(time_q, ee_pos_hist[2, :], 'b-', label='z', linewidth=2)
    if ee_target is not None:
        ax3.axhline(y=ee_target[0], color='r', linestyle='--', alpha=0.5)
        ax3.axhline(y=ee_target[1], color='g', linestyle='--', alpha=0.5)
        ax3.axhline(y=ee_target[2], color='b', linestyle='--', alpha=0.5)
    ax3.set_xlabel("Time [s]", fontsize=9)
    ax3.set_ylabel("EE Position [m]", fontsize=9)
    ax3.set_title("EE Position vs Time", fontsize=11, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # ============= EE Distance to Target =============
    ax4 = fig.add_subplot(gs[2, 1])
    if ee_target is not None:
        ee_error = np.linalg.norm(ee_pos_hist - np.array(ee_target).reshape(3, 1), axis=0)
        ax4.plot(time_q, ee_error * 1000, 'purple', linewidth=2.5)  # mm
        ax4.axhline(y=20, color='red', linestyle='--', linewidth=2, label='20mm tolerance')
        ax4.fill_between(time_q, 0, 20, alpha=0.2, color='green')
        ax4.set_ylabel("Distance [mm]", fontsize=9)
        ax4.set_yscale('log')
    else:
        # Plot distance from start
        ee_error = np.linalg.norm(ee_pos_hist - ee_pos_hist[:, 0:1], axis=0)
        ax4.plot(time_q, ee_error * 1000, 'purple', linewidth=2.5)
        ax4.set_ylabel("Distance from start [mm]", fontsize=9)
    ax4.set_xlabel("Time [s]", fontsize=9)
    ax4.set_title("EE Distance to Target", fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)
    
    # ============= Joint Acceleration Commands =============
    ax5 = fig.add_subplot(gs[2, 2])
    for j in range(min(n_joints, 7)):
        label = joint_names[j] if joint_names and j < len(joint_names) else f"u{j}"
        ax5.plot(time_u, u_arm_hist[j, :], label=label, linewidth=1.5, alpha=0.7)
    ax5.set_xlabel("Time [s]", fontsize=9)
    ax5.set_ylabel("Acceleration [rad/s²]", fontsize=9)
    ax5.set_title("Joint Accelerations", fontsize=11, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=7, ncol=2)
    
    # ============= Joint Error Norm =============
    ax6 = fig.add_subplot(gs[3, 0])
    if q_target is not None:
        q_error = np.linalg.norm(q_arm_hist - q_target.reshape(-1, 1), axis=0)
        ax6.plot(time_q, q_error, 'b-', linewidth=2.5)
        ax6.set_ylabel("||q - q*|| [rad]", fontsize=9)
    else:
        q_error = np.linalg.norm(q_arm_hist - q_arm_hist[:, -1:], axis=0)
        ax6.plot(time_q, q_error, 'b-', linewidth=2.5)
        ax6.set_ylabel("||q - q_final|| [rad]", fontsize=9)
    ax6.set_xlabel("Time [s]", fontsize=9)
    ax6.set_title("Joint Configuration Error", fontsize=11, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.set_yscale('log')
    
    # ============= Velocity Norm =============
    ax7 = fig.add_subplot(gs[3, 1])
    qd_norm = np.linalg.norm(qd_arm_hist, axis=0)
    ax7.plot(time_q, qd_norm, 'g-', linewidth=2.5)
    ax7.set_xlabel("Time [s]", fontsize=9)
    ax7.set_ylabel("||qd|| [rad/s]", fontsize=9)
    ax7.set_title("Joint Velocity Norm", fontsize=11, fontweight='bold')
    ax7.grid(True, alpha=0.3)
    
    # ============= Acceleration Norm =============
    ax8 = fig.add_subplot(gs[3, 2])
    u_norm = np.linalg.norm(u_arm_hist, axis=0)
    ax8.plot(time_u, u_norm, 'r-', linewidth=2.5)
    ax8.set_xlabel("Time [s]", fontsize=9)
    ax8.set_ylabel("||u|| [rad/s²]", fontsize=9)
    ax8.set_title("Acceleration Norm", fontsize=11, fontweight='bold')
    ax8.grid(True, alpha=0.3)
    
    # Overall title
    fig.suptitle("Arm MPC Results: Joint Space Control with Task Space Visualization", 
                 fontsize=16, fontweight="bold")
    
    # Print summary statistics
    print("\n" + "="*70)
    print("TRAJECTORY SUMMARY")
    print("="*70)
    if ee_target is not None:
        final_ee_error = np.linalg.norm(ee_pos_hist[:, -1] - ee_target)
        print(f"Final EE error: {final_ee_error*1000:.2f} mm")
        print(f"Max EE error: {np.max(ee_error)*1000:.2f} mm")
        print(f"Mean EE error: {np.mean(ee_error)*1000:.2f} mm")
    if q_target is not None:
        final_q_error = np.linalg.norm(q_arm_hist[:, -1] - q_target)
        print(f"Final joint error: {final_q_error:.6f} rad ({np.rad2deg(final_q_error):.3f}°)")
    print(f"Final velocity norm: {qd_norm[-1]:.6f} rad/s")
    print(f"Max acceleration: {np.max(np.abs(u_arm_hist)):.2f} rad/s²")
    print(f"Trajectory length: {np.sum(np.linalg.norm(np.diff(ee_pos_hist, axis=1), axis=0))*1000:.1f} mm")
    print("="*70 + "\n")
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 3D trajectory plot saved to: {save_path}")
    plt.show()


def list_robot_links(robot):
    """
    List all links in the robot for debugging.
    
    Args:
        robot: Robot instance
    
    Returns:
        link_names: List of (index, link_name) tuples
    """
    print("\n" + "="*70)
    print("ROBOT LINKS")
    print("="*70)
    
    link_names = []
    num_joints = p.getNumJoints(robot._robot)
    
    # Base link
    base_name = p.getBodyInfo(robot._robot)[0].decode('UTF-8')
    print(f"Base: {base_name}")
    
    # All other links
    print(f"\nJoints/Links ({num_joints} total):")
    for i in range(num_joints):
        joint_info = p.getJointInfo(robot._robot, i)
        joint_name = joint_info[1].decode('UTF-8')
        link_name = joint_info[12].decode('UTF-8')
        joint_type = joint_info[2]
        
        type_names = {
            p.JOINT_REVOLUTE: "REVOLUTE",
            p.JOINT_PRISMATIC: "PRISMATIC",
            p.JOINT_FIXED: "FIXED",
            p.JOINT_SPHERICAL: "SPHERICAL",
        }
        type_str = type_names.get(joint_type, f"TYPE_{joint_type}")
        
        print(f"  [{i:2d}] Joint: {joint_name:30s} → Link: {link_name:30s} ({type_str})")
        link_names.append((i, link_name))
    
    print("="*70 + "\n")
    return link_names

import numpy as np
import pybullet as p

def compute_ik_pybullet(robot, ee_target, ee_link_name=None, q_init=None, arm_joints=None):
    """
    Compute inverse kinematics - SIMPLE VERSION.
    
    Args:
        robot: robot object
        ee_target: [x, y, z] target position
        ee_link_name: name of end-effector link (if None, auto-detect)
        q_init: initial guess (7,) - optional
    
    Returns:
        q_solution: (7,) joint angles
        ee_link_name: name of end-effector used
    """
    robot_id = robot._robot
    
    # 1. Find end-effector link index
    if ee_link_name is None:
        print("⚠️  No ee_link_name provided, attempting auto-detection...")
        
        # Get all links
        link_names = []
        for i in range(p.getNumJoints(robot_id)):
            name = p.getJointInfo(robot_id, i)[12].decode("utf-8")
            link_names.append((i, name))
        
        # Search for common EE link names
        candidates = ['gripper', 'end_effector', 'ee_link', 'tool', 'tcp',
                      'gripper_link', 'hand', 'wrist', 'flange']
        
        ee_link_idx = None
        for idx, name in link_names:
            if any(c in name.lower() for c in candidates):
                ee_link_idx = idx
                ee_link_name = name
                print(f"✓ Auto-detected end-effector: {ee_link_name} (index {ee_link_idx})")
                break
        
        # Fallback to last link if nothing found
        if ee_link_idx is None:
            ee_link_idx, ee_link_name = link_names[-1]
            print(f"⚠️  Using last link as end-effector: {ee_link_name} (index {ee_link_idx})")
    else:
        # Find specific link
        ee_link_idx = None
        for i in range(p.getNumJoints(robot_id)):
            link_name = p.getJointInfo(robot_id, i)[12].decode("utf-8")
            if link_name == ee_link_name:
                ee_link_idx = i
                break
        
        if ee_link_idx is None:
            raise ValueError(f"Link '{ee_link_name}' not found")
    
    # 3. Get joint limits
    lower_limits = []
    upper_limits = []
    joint_ranges = []
    rest_poses = []
    
    for jid in arm_joints:
        info = p.getJointInfo(robot_id, jid)
        lo = info[8]
        hi = info[9]
        
        lower_limits.append(lo)
        upper_limits.append(hi)
        joint_ranges.append(hi - lo)
        
        # Rest pose: use q_init if provided, otherwise 0
        if q_init is not None:
            rest_poses.append(q_init[arm_joints.index(jid)])
        else:
            rest_poses.append(0.0)
    
    # 4. Compute IK
    q_full = p.calculateInverseKinematics(
        bodyUniqueId=robot_id,
        endEffectorLinkIndex=ee_link_idx,
        targetPosition=ee_target,
        lowerLimits=lower_limits,
        upperLimits=upper_limits,
        jointRanges=joint_ranges,
        restPoses=rest_poses,
        maxNumIterations=1000,
        residualThreshold=1e-4
    )
    
    # 5. Extract only the 7 arm joints from full solution
    # Find all non-fixed joints
    dof_joints = []
    for j in range(p.getNumJoints(robot_id)):
        if p.getJointInfo(robot_id, j)[2] != p.JOINT_FIXED:
            dof_joints.append(j)

    # Map: arm_joint_id -> position in q_full
    q_solution = []
    for arm_jid in arm_joints:
        idx_in_dof = dof_joints.index(arm_jid)
        q_solution.append(q_full[idx_in_dof])

    q_solution = np.array(q_solution)

    
    # 6. Apply solution to robot and verify result
    for i, jid in enumerate(arm_joints):
        p.resetJointState(robot_id, jid, q_solution[i])

    # NOW read the achieved position
    ee_achieved = p.getLinkState(robot_id, ee_link_idx)[0]
    error = np.linalg.norm(np.array(ee_achieved) - np.array(ee_target))

    print(f"IK: target={ee_target}, achieved={ee_achieved}, error={error*1000:.1f}mm")

    return q_solution, ee_link_name, ee_link_idx