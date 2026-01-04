import warnings
import gymnasium as gym
import numpy as np
import pybullet as p
import matplotlib.pyplot as plt
from urdfenvs.robots.generic_urdf.generic_diff_drive_robot import GenericDiffDriveRobot
from bar_env import BarEnvironment
import visualization
from models import DifferentialDriveDynamics, ManipulatorDynamics
from mpc_planning import BaseMPC, ArmMPC
from tqdm import tqdm

class AlbertSimulation:
    def __init__(self, robot, dt=0.01, Base_N=20, Arm_N=10,
                 T=50, x_init=np.array([0., 1., 0.]),
                 x_target=np.array([5., 0., 0.])):
        self.dt = dt  # Simulation timestep
        
        # MPC PARAMETERS
        self.Base_N = Base_N  # Base MPC time horizon
        self.Arm_N = Arm_N    # Arm MPC time horizon
        STATE_WEIGHT = 50.0
        INPUT_WEIGHT = 20
        SOLVER_MAX_ITER = 30
        DO_WARM_START = True  # Warm start flag
        
        # MPC ARM PARAMETERS - REAL-TIME SUITABLE
        self.arm_wq = 50.0       # Moderate tracking weight
        self.arm_wv = 5.0        # Smooth motion
        self.arm_wu = 0.5        # Smooth controls
        self.arm_max_iter = 50   # Limited iterations for real-time

        self.T = T  # Total simulation time steps
        self.x_init = x_init  # Initial state 
        self.x_target = x_target  # Target state
        self.env = None
        
        # Albert robot
        self.robots = robot

        # Vehicle dynamics model
        self.base_model = DifferentialDriveDynamics(dt)
        
        # Base MPC controller
        self.base_mpc = BaseMPC(self.base_model, Base_N, self.x_target,
                                STATE_WEIGHT, INPUT_WEIGHT, 
                                SOLVER_MAX_ITER, DO_WARM_START)
        self.arm_mpc = None

        # PyBullet robot ID (will be set in run_albert)
        self.robot_id = None
        self.base_joint_indices = None
    
    def run_albert(self, render=False, goal=True, obstacles=True):
        """
        Initialize and run the Albert robot simulation
        
        Args:
            render: Enable rendering
            goal: Include goal visualization
            obstacles: Include obstacles
            
        Returns:
            history: Simulation history
        """
        robots = self.robots
        env: BarEnvironment = BarEnvironment(
            dt=self.dt, robots=robots, render=render
        )
        
        # Reset environment with initial configuration
        ob = env.reset(
            pos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.0, 1.8, 0.5])
        )
        print(f"Initial observation: {ob}")
        
        self.env = env
        history = self.simulate(ob[0])
        
        env.close()
        return history
    
    def simulate(self, ob):
        """
        Run the MPC simulation loop
        
        Returns:
            tuple: (history, x_real, u_real, x_all) - observation history and state/control trajectories
        """
        # Initialize output arrays
        T = self.T
        x_real = np.zeros((3, T+1))  # [x, y, theta]
        x_all = np.zeros((3, self.Base_N+1, T+1))  # MPC predictions
        u_real = np.zeros((2, T))  # [v, omega]
        
        # Get initial state from environment using PyBullet API
        x_real[:,0]= ob['robot_0']["joint_state"]["position"][0:3]
        
        # IMPORTANT: Determine the total action dimension from environment
        # The environment expects action for base + arm + gripper
        print(f"\nEnvironment info:")
        print(f"  Action space dimension: {self.env.n()}")
        total_action_dim = self.env.n()
        
        print(f"\nStarting MPC simulation:")
        print(f"  Initial state: x={x_real[0,0]:.3f}, y={x_real[1,0]:.3f}, θ={x_real[2,0]:.3f}")
        print(f"  Target state:  x={self.x_target[0]:.3f}, y={self.x_target[1]:.3f}, θ={self.x_target[2]:.3f}")
        print(f"  Horizon: {self.Base_N}, Max iterations: {self.base_mpc.max_iter}\n")
        
        theta_all = np.zeros((T))
        history = []
        
        for t in tqdm(range(0, T), desc='Simulating'):
            # Current state
            x_current = x_real[:, t]
            
            # Solve MPC to get optimal control for BASE ONLY
            u_base, x_pred, x_all_out, theta_out = self.base_mpc.solve(x_current)
            
            # Create full action vector: base control + zero arm control
            # u_base is [v, omega] with shape (2,)
            # Full action is [v, omega, arm_joint1, arm_joint2, ..., gripper1, gripper2]
            action = np.zeros(total_action_dim)
            action[0] = u_base[0]  # Linear velocity
            action[1] = u_base[1]  # Angular velocity
            # action[2:] remain zero (arm and gripper don't move)
            
            # Apply control to REAL robot in PyBullet
            try:
                ob, reward, done, truncated, info = self.env.step(action)
            except ValueError:
                # If step() returns only 4 values instead of 5
                ob, reward, done, info = self.env.step(action)
                truncated = False
            
            # Extract REAL state using PyBullet API (not MPC prediction!)
            x_real[:, t+1] = ob['robot_0']["joint_state"]["position"][0:3]
            
            # Save for visualization (only base control)
            x_all[:, :, t] = x_all_out
            u_real[:, t] = u_base  # Save only base control
            theta_all[t] = theta_out
            history.append(ob)
            
            # Check convergence
            distance = np.linalg.norm(x_real[0:2, t+1] - self.x_target[0:2])
            if distance < 0.2:  # 20cm threshold
                print(f"\n✓ Goal reached at step {t}!")
                print(f"  Final position: x={x_real[0,t+1]:.3f}, y={x_real[1,t+1]:.3f}")
                print(f"  Final distance: {distance:.3f}m")
                # Truncate arrays
                x_real = x_real[:, :t+2]
                u_real = u_real[:, :t+1]
                x_all = x_all[:, :, :t+1]
                theta_all = theta_all[:t]
                break
            
            # Print progress every 10 steps
            if t % 10 == 0:
                print(f"\nStep {t}: pos=({x_real[0,t]:.2f}, {x_real[1,t]:.2f}), "
                      f"θ={x_real[2,t]:.2f}, dist={distance:.2f}m, "
                      f"u=({u_base[0]:.3f}, {u_base[1]:.3f})")
        
        print(f"\nSimulation complete!")
        print(f"  Total steps: {x_real.shape[1]-1}")
        print(f"  Final distance to goal: {np.linalg.norm(x_real[0:2,-1] - self.x_target[0:2]):.3f}m")
        
        return history, x_real, u_real, x_all

    def simulate_arm(self, ob, q_target, max_steps=200, tol=1e-3, verbose=True, arm_pb_idxs=None, ee_target=None):  
        """
        Run arm MPC with joint-space target.
        
        IMPORTANT: This MPC outputs ACCELERATIONS, so the robot must be in
        acceleration control mode!
        
        Args:
            ob: current observation from environment
            q_target: target joint configuration (7,) array
            max_steps: maximum simulation steps
            tol: convergence tolerance in radians
            verbose: print progress
        """
        if q_target is None:
            raise ValueError("q_target (joint configuration) must be provided for arm MPC")
        if self.env is None:
            raise RuntimeError("Environment not initialized. Call run_albert or create env first.")

        q_target = np.asarray(q_target).reshape(-1)
        total_action_dim = self.env.n()
        robot = self.env._robots[0]
        ee_link_name = "mmrobot_hand"  # End-effector link name
        
        arm_idxs = []
        for idx in range(2, robot.n() - 1):  # exclude base (0,1) and last gripper joint
            joint_name = robot._joint_names[idx]
            # Skip gripper/finger joints
            if 'finger' in joint_name.lower() or 'gripper' in joint_name.lower():
                print(f"Skipping gripper joint at index {idx}: {joint_name}")
                continue
            arm_idxs.append(idx)

        def _end_link_index():
            if ee_link_name:
                try:
                    for j in range(p.getNumJoints(robot._robot)):
                        link_name = p.getJointInfo(robot._robot, j)[12].decode("UTF-8")
                        if link_name == ee_link_name:
                            return j
                except Exception:
                    pass
            try:
                # Use last arm joint (non-gripper)
                return robot._robot_joints[arm_idxs[-1]]
            except Exception:
                return None

        end_link_index = _end_link_index()
        
        if verbose and end_link_index is not None:
            print(f"End-effector link index: {end_link_index}")
            link_info = p.getJointInfo(robot._robot, end_link_index)
            print(f"EE link name: {link_info[12].decode('UTF-8')}")

        # Read current full joint positions/velocities using PyBullet joint indices
        arm_states = p.getJointStates(robot._robot, arm_pb_idxs)
        q_arm_init = np.array([st[0] for st in arm_states])
        qd_arm_init = np.array([st[1] for st in arm_states])
        
        # Build arm dynamics model
        arm_model = ManipulatorDynamics(
            robot=robot,
            arm_indices=arm_idxs,
            dt=self.dt,
            urdf_path=getattr(robot, "_urdf_file", None)
        )
        
        # CRITICAL: Check robot control mode
        if verbose:
            robot_mode = getattr(robot, '_mode', None)
            if robot_mode:
                print(f"\n⚠️  CRITICAL: Robot control mode is: {robot_mode}")
                if 'acc' not in str(robot_mode).lower():
                    print(f"  MPC outputs ACCELERATIONS but robot expects {robot_mode}!")
                    print(f"  You need to create robot with mode='acc'")
                    print(f"  Example: GenericDiffDriveRobot(..., mode='acc')")
                else:
                    print(f"  ✓ Robot is in acceleration mode - correct!")

        if verbose:
            print(f"\n=== Arm MPC (Joint-Space Target) ===")
            print(f"  Action dim: {total_action_dim}")
            print(f"  Arm action indices: {arm_idxs}")
            print(f"  Target joint config: {q_target}")
            
            # CRITICAL: Validate target is within limits
            print(f"\n  Checking if target is within joint limits...")
            violations = []
            for i, (q_t, q_min, q_max) in enumerate(zip(q_target, arm_model.q_min, arm_model.q_max)):
                if q_t < q_min or q_t > q_max:
                    violations.append(f"    Joint {i}: target={q_t:.3f}, limits=[{q_min:.3f}, {q_max:.3f}]")
            
            if violations:
                print(f"  ⚠️  WARNING: Target violates joint limits!")
                for v in violations:
                    print(v)
                print(f"  This will cause large tracking errors. Consider adjusting target.")
                print("clipping target to joint limits with slack of 0.01 rad")
                q_target = np.clip(q_target, arm_model.q_min + 0.05, arm_model.q_max - 0.05)
            else:
                print(f"  ✓ Target is within all joint limits")


        
        if verbose:
            print(f"\n=== Dynamics Model Info ===")
            print(f"  Model dt: {arm_model.dt}")
            print(f"  Environment dt: {self.dt}")
            if abs(arm_model.dt - self.dt) > 1e-6:
                print(f"  ⚠️  WARNING: dt mismatch!")
            print(f"  Acceleration limits: [{arm_model.u_min[0]:.2f}, {arm_model.u_max[0]:.2f}] rad/s²")

        # Create arm MPC with joint-space target
        self.arm_mpc = ArmMPC(
            model=arm_model,
            N=20,  # VERY SHORT: 5 steps × 0.02s = 0.1s lookahead
            q_target=q_target,
            w_q=self.arm_wq,
            w_v=self.arm_wv,
            w_a=self.arm_wu,
            SOLVER_MAX_ITER=int(self.arm_max_iter),
            DO_WARM_START=True,
        )
        n_arm = len(arm_idxs)

        if verbose:
            print(f"  Initial joint pos: {q_arm_init}")
            print(f"  Initial joint vel: {qd_arm_init}")

        # History arrays
        q_arm_hist = np.zeros((n_arm, max_steps + 1))
        qd_arm_hist = np.zeros((n_arm, max_steps + 1))
        u_arm_hist = np.zeros((n_arm, max_steps))
        q_arm_hist[:, 0] = q_arm_init
        qd_arm_hist[:, 0] = qd_arm_init
        history = [ob]
        converged = False

        for t in tqdm(range(max_steps), desc="Arm MPC"):
            
            q_curr = q_arm_hist[:, t]
            qd_curr = qd_arm_hist[:, t]

            # Solve MPC for acceleration command
            u_qdd, q_next_pred, qd_next_pred, x_traj = self.arm_mpc.solve(q_curr, qd_curr)
            
            # Robot is in 'acc' mode, so it expects accelerations directly
            # NO manual integration needed!
            
            # Full action: base zero + arm accelerations
            action = np.zeros(total_action_dim)
            action[arm_idxs] = u_qdd  # Use integrated velocity!

            # Step environment
            try:
                ob, reward, done, truncated, info = self.env.step(action)
            except ValueError:
                ob, reward, done, info = self.env.step(action)
                truncated = False

            # Update state from observation
            arm_states = p.getJointStates(robot._robot, arm_pb_idxs)
            q_arm_hist[:, t + 1] =  np.array([st[0] for st in arm_states])
            qd_arm_hist[:, t + 1] = np.array([st[1] for st in arm_states])
            u_arm_hist[:, t] = u_qdd
            history.append(ob)

            # Check convergence
            q_error = np.linalg.norm(q_arm_hist[:, t + 1] - q_target)
            qd_norm = np.linalg.norm(qd_arm_hist[:, t + 1])

            # if q_error < tol and qd_norm < 0.05:
            #     converged = True
            #     if verbose:
            #         print(f"\n✓ Joint target reached at step {t + 1}!")
            #         print(f"  Final joint error: {q_error:.6f} rad")
            #         print(f"  Final joint velocity norm: {qd_norm:.6f} rad/s")
            #     q_arm_hist = q_arm_hist[:, :t + 2]
            #     qd_arm_hist = qd_arm_hist[:, :t + 2]
            #     u_arm_hist = u_arm_hist[:, :t + 1]
            #     break
            
            link_state_init = p.getLinkState(robot._robot, 15, computeForwardKinematics=True)
            ee_state = np.array(link_state_init[0])
            ee_error = np.linalg.norm(ee_state - ee_target)
            if ee_error < 0.01:
                converged = True
                if verbose:
                    print(f"\n✓ End-effector target reached at step {t + 1}!")
                    print(f"  Final EE position error: {ee_error:.6f} m")
                q_arm_hist = q_arm_hist[:, :t + 2]
                qd_arm_hist = qd_arm_hist[:, :t + 2]
                u_arm_hist = u_arm_hist[:, :t + 1]
                break

            if verbose and (t % 20 == 0 or t < 5):
                print(f"  Step {t}: q_err={q_error:.4f} rad, qd_norm={qd_norm:.4f} rad/s")

        if not converged and verbose:
            q_error = np.linalg.norm(q_arm_hist[:, -1] - q_target)
            ee_error = np.linalg.norm(ee_state - ee_target)
            print(f"\n⚠ Did not fully converge. Final joint error: {q_error:.4f} rad")
            print(f"  Final EE position: {ee_state}")
            print(f"  Final EE position error: {ee_error:.6f} m")

        # Get joint names for plotting
        joint_names = [robot._joint_names[idx] for idx in arm_idxs]

        return history, q_arm_hist, qd_arm_hist, u_arm_hist, joint_names, robot, arm_idxs

    def run_albert_arm(self, robots=None, env=None, ob=None, render=False, q_target=None, ee_target=None, max_steps=200, arm_pb_idxs=None):
        """
        Initialize environment and run the Arm MPC with joint-space target.

        Args:
            render: pybullet rendering
            q_target: desired joint configuration (7,) array
            max_steps: simulation steps for arm controller
        
        Returns:
            history, q_arm_hist, qd_arm_hist, u_arm_hist, joint_names
        """
        if q_target is None:
            raise ValueError("q_target (joint configuration) must be provided")
        print(f"Initial observation keys: {list(ob[0].keys())}")

        self.env = env
        
        # Run arm simulation
        result = self.simulate_arm(
            ob[0],
            q_target=q_target,
            max_steps=max_steps,
            arm_pb_idxs=arm_pb_idxs,
            ee_target=ee_target
        )
        
        history, q_arm_hist, qd_arm_hist, u_arm_hist, joint_names, robot_obj, arm_idx = result

        # Don't close env yet - needed for FK in plotting
        # env.close()  # Moved to after plotting
        
        return history, q_arm_hist, qd_arm_hist, u_arm_hist, joint_names


def plot_results(x_real, u_real, x_target, dt, save_path='albert_mpc_results.png'):
    """
    Plot comprehensive MPC results
    """
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3,
                         left=0.08, right=0.95, top=0.93, bottom=0.07)
    
    # 1. 2D Trajectory
    ax1 = fig.add_subplot(gs[:2, :2])
    ax1.plot(x_real[0, :], x_real[1, :], 'b-', linewidth=2.5, label='Actual trajectory')
    ax1.plot(x_real[0, 0], x_real[1, 0], 'go', markersize=15, label='Start', markeredgecolor='darkgreen', markeredgewidth=2)
    ax1.plot(x_real[0, -1], x_real[1, -1], 'bs', markersize=12, label='End')
    ax1.plot(x_target[0], x_target[1], 'r*', markersize=20, label='Goal', markeredgecolor='darkred', markeredgewidth=1.5)
    
    # Draw orientation arrows every N steps
    arrow_step = max(1, len(x_real[0]) // 15)
    for i in range(0, x_real.shape[1], arrow_step):
        dx = 0.15 * np.cos(x_real[2, i])
        dy = 0.15 * np.sin(x_real[2, i])
        ax1.arrow(x_real[0, i], x_real[1, i], dx, dy, 
                 head_width=0.1, head_length=0.08, fc='blue', ec='blue', alpha=0.6)
    
    # Draw goal circle
    circle = plt.Circle((x_target[0], x_target[1]), 0.2, color='red', fill=False, 
                        linestyle='--', linewidth=2, label='Goal region (20cm)')
    ax1.add_patch(circle)
    
    ax1.set_xlabel('x [m]', fontsize=12)
    ax1.set_ylabel('y [m]', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    ax1.set_title('Robot Trajectory in 2D Space', fontsize=14, fontweight='bold')
    
    # 2. States vs Time
    ax2 = fig.add_subplot(gs[0, 2])
    time = np.arange(x_real.shape[1]) * dt
    ax2.plot(time, x_real[0, :], 'b-', linewidth=2, label='x')
    ax2.plot(time, x_real[1, :], 'g-', linewidth=2, label='y')
    ax2.axhline(y=x_target[0], color='b', linestyle='--', alpha=0.5, linewidth=1.5)
    ax2.axhline(y=x_target[1], color='g', linestyle='--', alpha=0.5, linewidth=1.5)
    ax2.set_xlabel('Time [s]', fontsize=10)
    ax2.set_ylabel('Position [m]', fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Position vs Time', fontsize=12, fontweight='bold')
    
    # 3. Orientation vs Time
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.plot(time, np.rad2deg(x_real[2, :]), 'r-', linewidth=2)
    ax3.axhline(y=np.rad2deg(x_target[2]), color='r', linestyle='--', alpha=0.5, linewidth=1.5)
    ax3.set_xlabel('Time [s]', fontsize=10)
    ax3.set_ylabel('Orientation [deg]', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Orientation vs Time', fontsize=12, fontweight='bold')
    
    # 4. Control Inputs
    ax4 = fig.add_subplot(gs[2, 0])
    time_u = np.arange(u_real.shape[1]) * dt
    ax4.plot(time_u, u_real[0, :], 'b-', linewidth=2, label='v (linear vel)')
    ax4.axhline(y=1.0, color='r', linestyle='--', alpha=0.3, linewidth=1, label='v max')
    ax4.axhline(y=-1.0, color='r', linestyle='--', alpha=0.3, linewidth=1)
    ax4.set_xlabel('Time [s]', fontsize=10)
    ax4.set_ylabel('Linear velocity [m/s]', fontsize=10)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_title('Linear Velocity Control', fontsize=12, fontweight='bold')
    
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(time_u, u_real[1, :], 'g-', linewidth=2, label='ω (angular vel)')
    ax5.axhline(y=2.0, color='r', linestyle='--', alpha=0.3, linewidth=1, label='ω max')
    ax5.axhline(y=-2.0, color='r', linestyle='--', alpha=0.3, linewidth=1)
    ax5.set_xlabel('Time [s]', fontsize=10)
    ax5.set_ylabel('Angular velocity [rad/s]', fontsize=10)
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    ax5.set_title('Angular Velocity Control', fontsize=12, fontweight='bold')
    
    # 5. Distance to Goal
    ax6 = fig.add_subplot(gs[2, 2])
    distance = np.sqrt((x_real[0, :] - x_target[0])**2 + (x_real[1, :] - x_target[1])**2)
    ax6.plot(time, distance, 'purple', linewidth=2.5)
    ax6.axhline(y=0.2, color='red', linestyle='--', linewidth=2, label='Goal threshold (20cm)')
    ax6.fill_between(time, 0, 0.2, alpha=0.2, color='green', label='Goal region')
    ax6.set_xlabel('Time [s]', fontsize=10)
    ax6.set_ylabel('Distance [m]', fontsize=10)
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)
    ax6.set_title('Distance to Goal', fontsize=12, fontweight='bold')
    ax6.set_yscale('log')
    
    # Add overall title
    fig.suptitle('Albert Mobile Base - MPC Control Results', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Results plot saved to: {save_path}")
    plt.show()


def plot_arm_results(q_arm_hist, u_arm_hist, q_target=None, dt=0.05,
                     joint_names=None, save_path='arm_mpc_results.png',
                     robot=None, arm_indices=None):
    """
    Plot comprehensive arm MPC results including 3D end-effector trajectory.

    Args:
        q_arm_hist: (n_joints, T+1) joint position history
        u_arm_hist: (n_joints, T) commanded joint accelerations
        q_target: target joint configuration (n_joints,) to display (optional)
        dt: timestep used during simulation
        joint_names: optional list of joint names for legend/labels
        save_path: where to save the figure
        robot: robot object for forward kinematics (optional, for 3D plot)
        arm_indices: arm joint indices for FK (optional)
    """
    n_joints, steps = q_arm_hist.shape
    T = steps - 1
    time_q = np.arange(steps) * dt
    time_u = np.arange(u_arm_hist.shape[1]) * dt

    # Compute end-effector trajectory if robot available
    ee_trajectory = None
    ee_start = None
    ee_goal = None
    
    if robot is not None and arm_indices is not None:
        try:
            import pybullet as p
            ee_trajectory = np.zeros((3, steps))
            
            # Get end-effector link index
            ee_link_idx = None
            for i in range(p.getNumJoints(robot._robot)):
                info = p.getJointInfo(robot._robot, i)
                link_name = info[12].decode('utf-8')
                if 'gripper' in link_name.lower() or 'end' in link_name.lower():
                    ee_link_idx = i
                    break
            
            if ee_link_idx is None:
                # Use last arm joint as EE
                ee_link_idx = arm_indices[-1]
            
            # Compute FK for each timestep
            for t in range(steps):
                # Set joint positions
                for i, idx in enumerate(arm_indices):
                    p.resetJointState(robot._robot, idx, q_arm_hist[i, t])
                
                # Get end-effector position
                link_state = p.getLinkState(robot._robot, ee_link_idx)
                ee_trajectory[:, t] = link_state[0]  # Position
            
            # Compute goal EE position
            if q_target is not None:
                for i, idx in enumerate(arm_indices):
                    p.resetJointState(robot._robot, idx, q_target[i])
                link_state = p.getLinkState(robot._robot, ee_link_idx)
                ee_goal = np.array(link_state[0])
            
            ee_start = ee_trajectory[:, 0]
            
            print(f"\n3D Trajectory computed:")
            print(f"  Start: {ee_start}")
            print(f"  Goal:  {ee_goal}")
            print(f"  Final: {ee_trajectory[:, -1]}")
            print(f"  Error: {np.linalg.norm(ee_trajectory[:, -1] - ee_goal):.4f}m")
            
        except Exception as e:
            print(f"Warning: Could not compute EE trajectory: {e}")
            ee_trajectory = None

    # Create figure with more subplots
    if ee_trajectory is not None:
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.35)
    else:
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

    # === ROW 1: 3D Trajectory and Joint Positions ===
    
    if ee_trajectory is not None:
        # 3D End-Effector Trajectory
        ax_3d = fig.add_subplot(gs[0:2, 0], projection='3d')
        
        # Plot trajectory
        ax_3d.plot(ee_trajectory[0, :], ee_trajectory[1, :], ee_trajectory[2, :],
                  'b-', linewidth=2, label='EE Trajectory', alpha=0.8)
        
        # Start position (green sphere)
        ax_3d.scatter(ee_start[0], ee_start[1], ee_start[2],
                     c='green', s=200, marker='o', edgecolors='darkgreen',
                     linewidths=2, label='Start', alpha=0.9)
        
        # Goal position (red star)
        if ee_goal is not None:
            ax_3d.scatter(ee_goal[0], ee_goal[1], ee_goal[2],
                         c='red', s=400, marker='*', edgecolors='darkred',
                         linewidths=2, label='Goal', alpha=0.9)
        
        # Final position (blue square)
        ee_final = ee_trajectory[:, -1]
        ax_3d.scatter(ee_final[0], ee_final[1], ee_final[2],
                     c='blue', s=150, marker='s', edgecolors='darkblue',
                     linewidths=2, label='Final', alpha=0.9)
        
        # Orientation arrows at key points
        arrow_step = max(1, steps // 10)
        for t in range(0, steps, arrow_step):
            # Direction vector (simple tangent)
            if t < steps - 1:
                direction = ee_trajectory[:, t+1] - ee_trajectory[:, t]
                direction = direction / (np.linalg.norm(direction) + 1e-6) * 0.05
                ax_3d.quiver(ee_trajectory[0, t], ee_trajectory[1, t], ee_trajectory[2, t],
                           direction[0], direction[1], direction[2],
                           color='orange', alpha=0.6, arrow_length_ratio=0.3)
        
        ax_3d.set_xlabel('X [m]', fontsize=10)
        ax_3d.set_ylabel('Y [m]', fontsize=10)
        ax_3d.set_zlabel('Z [m]', fontsize=10)
        ax_3d.set_title('End-Effector 3D Trajectory', fontsize=12, fontweight='bold')
        ax_3d.legend(fontsize=9)
        ax_3d.grid(True, alpha=0.3)
        
        # Equal aspect ratio
        max_range = np.array([
            ee_trajectory[0].max()-ee_trajectory[0].min(),
            ee_trajectory[1].max()-ee_trajectory[1].min(),
            ee_trajectory[2].max()-ee_trajectory[2].min()
        ]).max() / 2.0
        mid_x = (ee_trajectory[0].max()+ee_trajectory[0].min()) * 0.5
        mid_y = (ee_trajectory[1].max()+ee_trajectory[1].min()) * 0.5
        mid_z = (ee_trajectory[2].max()+ee_trajectory[2].min()) * 0.5
        ax_3d.set_xlim(mid_x - max_range, mid_x + max_range)
        ax_3d.set_ylim(mid_y - max_range, mid_y + max_range)
        ax_3d.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Joint positions
        ax1 = fig.add_subplot(gs[0, 1:])
        col_offset = 1
    else:
        # Joint positions (original position)
        ax1 = fig.add_subplot(gs[0, 0])
        col_offset = 0
    
    for j in range(n_joints):
        label = joint_names[j] if joint_names and j < len(joint_names) else f"q{j}"
        ax1.plot(time_q, q_arm_hist[j, :], label=label, linewidth=1.5)
    if q_target is not None:
        for j in range(n_joints):
            ax1.axhline(y=q_target[j], color=f'C{j}', linestyle='--', alpha=0.5, linewidth=1)
    ax1.set_title("Joint Positions", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Time [s]", fontsize=10)
    ax1.set_ylabel("Position [rad]", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7, ncol=4, loc='upper right')

    # === ROW 2: Velocities and Accelerations ===
    
    # Joint velocities (computed)
    if ee_trajectory is not None:
        ax2 = fig.add_subplot(gs[1, 1:])
    else:
        ax2 = fig.add_subplot(gs[0, 1])
    
    qd_hist = np.diff(q_arm_hist, axis=1) / dt
    time_qd = time_q[:-1]
    for j in range(n_joints):
        label = joint_names[j] if joint_names and j < len(joint_names) else f"qd{j}"
        ax2.plot(time_qd, qd_hist[j, :], label=label, linewidth=1.5, alpha=0.8)
    ax2.set_title("Joint Velocities", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Time [s]", fontsize=10)
    ax2.set_ylabel("Velocity [rad/s]", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7, ncol=4, loc='upper right')

    # Joint acceleration commands
    if ee_trajectory is not None:
        ax3 = fig.add_subplot(gs[2, 0:2])
    else:
        ax3 = fig.add_subplot(gs[1, 0])
    
    for j in range(n_joints):
        label = joint_names[j] if joint_names and j < len(joint_names) else f"u{j}"
        ax3.plot(time_u, u_arm_hist[j, :], label=label, linewidth=1.5, alpha=0.8)
    ax3.set_title("Joint Acceleration Commands", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Time [s]", fontsize=10)
    ax3.set_ylabel("Acceleration [rad/s²]", fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7, ncol=4, loc='upper right')

    # === ROW 3: Error Analysis ===
    
    # Joint position errors
    if ee_trajectory is not None:
        ax4 = fig.add_subplot(gs[2, 2])
    else:
        ax4 = fig.add_subplot(gs[1, 1])
    
    if q_target is not None:
        q_tgt = np.asarray(q_target).reshape(-1, 1)
        err = q_arm_hist - q_tgt
        err_norm = np.linalg.norm(err, axis=0)
        ax4.semilogy(time_q, err_norm, 'b-', linewidth=2.5)
        ax4.axhline(y=0.01, color='green', linestyle='--', alpha=0.5, 
                   linewidth=1.5, label='1cm threshold')
        ax4.axhline(y=0.001, color='orange', linestyle='--', alpha=0.5,
                   linewidth=1.5, label='1mm threshold')
    else:
        q_tgt = q_arm_hist[:, -1].reshape(-1, 1)
        err = q_arm_hist - q_tgt
        err_norm = np.linalg.norm(err, axis=0)
        ax4.semilogy(time_q, err_norm, 'b-', linewidth=2.5)
    
    ax4.set_title("Joint Position Error Norm", fontsize=12, fontweight='bold')
    ax4.set_xlabel("Time [s]", fontsize=10)
    ax4.set_ylabel("||q - q*|| [rad]", fontsize=10)
    ax4.grid(True, alpha=0.3, which='both')
    ax4.legend(fontsize=8)

    # === ROW 4: Additional Analysis ===
    
    if ee_trajectory is not None:
        # End-Effector position error over time
        ax5 = fig.add_subplot(gs[3, 0])
        if ee_goal is not None:
            ee_error = np.linalg.norm(ee_trajectory - ee_goal.reshape(-1, 1), axis=0)
            ax5.semilogy(time_q, ee_error * 1000, 'purple', linewidth=2.5)  # Convert to mm
            ax5.axhline(y=1.0, color='green', linestyle='--', alpha=0.5,
                       linewidth=1.5, label='1mm threshold')
            ax5.axhline(y=10.0, color='orange', linestyle='--', alpha=0.5,
                       linewidth=1.5, label='1cm threshold')
            ax5.set_ylabel("EE Position Error [mm]", fontsize=10)
            ax5.set_title("End-Effector Position Error", fontsize=12, fontweight='bold')
        ax5.set_xlabel("Time [s]", fontsize=10)
        ax5.grid(True, alpha=0.3, which='both')
        ax5.legend(fontsize=8)
        
        # EE velocity
        ax6 = fig.add_subplot(gs[3, 1])
        ee_vel = np.diff(ee_trajectory, axis=1) / dt
        ee_speed = np.linalg.norm(ee_vel, axis=0)
        ax6.plot(time_qd, ee_speed * 1000, 'darkgreen', linewidth=2)  # Convert to mm/s
        ax6.set_title("End-Effector Speed", fontsize=12, fontweight='bold')
        ax6.set_xlabel("Time [s]", fontsize=10)
        ax6.set_ylabel("Speed [mm/s]", fontsize=10)
        ax6.grid(True, alpha=0.3)
        
        # Control effort (acceleration norm)
        ax7 = fig.add_subplot(gs[3, 2])
    else:
        # Control effort
        ax7 = fig.add_subplot(gs[2, 0])
    
    u_norm = np.linalg.norm(u_arm_hist, axis=0)
    ax7.plot(time_u, u_norm, 'r-', linewidth=2)
    ax7.fill_between(time_u, 0, u_norm, alpha=0.3, color='red')
    ax7.set_title("Control Effort (Acceleration)", fontsize=12, fontweight='bold')
    ax7.set_xlabel("Time [s]", fontsize=10)
    ax7.set_ylabel("||u|| [rad/s²]", fontsize=10)
    ax7.grid(True, alpha=0.3)

    # Per-joint error visualization
    if ee_trajectory is not None:
        # Skip - already have enough plots
        pass
    else:
        ax8 = fig.add_subplot(gs[2, 1])
        if q_target is not None:
            for j in range(n_joints):
                label = joint_names[j] if joint_names and j < len(joint_names) else f"q{j}"
                ax8.semilogy(time_q, np.abs(err[j, :]), label=label, linewidth=1.5, alpha=0.8)
        ax8.set_title("Per-Joint Position Errors", fontsize=12, fontweight='bold')
        ax8.set_xlabel("Time [s]", fontsize=10)
        ax8.set_ylabel("Abs Error [rad]", fontsize=10)
        ax8.grid(True, alpha=0.3, which='both')
        ax8.legend(fontsize=7, ncol=2)

    # Overall title
    fig.suptitle("Arm MPC Results - Joint & Task Space Analysis", 
                fontsize=16, fontweight="bold")
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Arm results plot saved to: {save_path}")
    plt.show()