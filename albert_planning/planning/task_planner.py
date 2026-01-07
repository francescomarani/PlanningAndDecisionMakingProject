"""
High-level task planner for mobile manipulation.
Sequential base → arm motion with smooth transitions.
"""
import numpy as np
import pybullet as p
from typing import Optional, Tuple, Dict, List
from tqdm import tqdm


class MobileManipulationTask:
    """Coordinates base and arm motion for pick-and-place."""
    
    def __init__(self, env, robot, dt, config: Dict):
        self.env = env
        self.robot = robot
        self.dt = dt
        self.config = config
        
        # Robot info
        self.total_action_dim = env.n()
        self.arm_indices = self._get_arm_indices()
        self.arm_pb_idxs = [robot._robot_joints[i] for i in self.arm_indices]
        self.ee_link_idx = self._get_ee_link_idx()
        
        # Controllers
        self.base_controller = None
        self.arm_controller = None
        
        # Planners (for path processing collision checking)
        self.base_planner = None
        self.arm_planner = None
        
        # State
        self.phase = "idle"  # idle, base_moving, arm_moving, done
        self.history = []
    
    def _get_arm_indices(self):
        """Get arm joint indices (exclude base, gripper)."""
        arm_idxs = []
        for idx in range(2, self.robot.n() - 1):
            joint_name = self.robot._joint_names[idx]
            if 'finger' not in joint_name.lower() and 'gripper' not in joint_name.lower():
                arm_idxs.append(idx)
        return arm_idxs
    
    def _get_ee_link_idx(self):
        """Find end-effector link index."""
        ee_name = "mmrobot_hand"
        for j in range(p.getNumJoints(self.robot._robot)):
            link_name = p.getJointInfo(self.robot._robot, j)[12].decode("UTF-8")
            if link_name == ee_name:
                return j
        return self.arm_pb_idxs[-1]
    
    def get_base_position(self) -> np.ndarray:
        """Get [x, y, theta] from PyBullet."""
        pos, quat = p.getBasePositionAndOrientation(self.robot._robot)
        pos = pos[:2]
        euler = p.getEulerFromQuaternion(quat)
        theta = euler[2]
        # print(f"Base position: {pos}, theta: {theta}")
        # print("ALTERNATIVE METHOD:")
        x_current = self.robot.state["joint_state"]["position"][:3].copy()
        #print(f" BASE POSE::  x: {x_current[0]}, y: {x_current[1]}, theta: {x_current[2]}")
        # Apply theta offset for Albert's -y facing direction
        #theta_offset = np.pi / 2
        #theta = (euler[2] + theta_offset + np.pi) % (2 * np.pi) - np.pi
        #return np.array([x_current[0], x_current[1], x_current[2]])
        # print(f" BASE POSE::  x: {pos[0]}, y: {pos[1]}, theta: {theta}")
        return np.array([pos[0], pos[1], theta])
    
        def get_base_position(self) -> np.ndarray:
            return self.robot.state["joint_state"]["position"][:3].copy()
        
    def get_arm_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get arm joint positions and velocities."""
        states = p.getJointStates(self.robot._robot, self.arm_pb_idxs)
        q = np.array([s[0] for s in states])
        qd = np.array([s[1] for s in states])
        return q, qd
    
    def get_ee_pose(self) -> np.ndarray:
        """Get end-effector position [x, y, z]."""
        state = p.getLinkState(self.robot._robot, self.ee_link_idx)
        return np.array(state[0])
    
    def _set_control_mode(self, mode: str):
        """Switch control mode for robot joints."""
        if mode == 'velocity':
            # Base motion: all joints in velocity control
            for idx in range(self.robot.n()):
                joint_id = self.robot._robot_joints[idx]
                p.setJointMotorControl2(
                    bodyUniqueId=self.robot._robot,
                    jointIndex=joint_id,
                    controlMode=p.VELOCITY_CONTROL,
                    force=0
                )
        
        elif mode == 'acceleration':
            # Lock base (velocity=0 with high force)
            for idx in [0, 1]:  # Base joints
                p.setJointMotorControl2(
                    bodyUniqueId=self.robot._robot,
                    jointIndex=idx,
                    controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=0.0,
                    force=1000.0  # Lock position
                )
            
            # Arm joints: acceleration control)
            for idx in self.arm_indices:
                joint_id = self.robot._robot_joints[idx]
                p.setJointMotorControl2(
                    bodyUniqueId=self.robot._robot,
                    jointIndex=joint_id,
                    controlMode=p.ACCELERATION_CONTROL,
                    force=0
                )
                
    def compute_base_goal_from_target(self, target_pos: np.ndarray, 
                                     approach_dist: float = 0.6) -> np.ndarray:
        """
        Compute base goal position to reach target with arm.
        
        Args:
            target_pos: [x, y, z] target position
            approach_dist: distance from target for base
        
        Returns:
            [x, y, theta] base goal
        """
        # Simple approach: position base at approach_dist from target
        direction = np.array([target_pos[0], target_pos[1]])
        direction_norm = np.linalg.norm(direction)
        
        if direction_norm > 0:
            direction = direction / direction_norm
        else:
            direction = np.array([1.0, 0.0])
        
        base_pos = np.array([target_pos[0], target_pos[1]]) - direction * approach_dist
        theta = np.arctan2(target_pos[1] - base_pos[1], target_pos[0] - base_pos[0])
        
        return np.array([base_pos[0], base_pos[1], theta])
    
    def execute_base_motion(self, goal_pos: np.ndarray, max_steps: int = 700,
                           tolerance: float = 1.0, path: Optional[List] = None) -> bool:
        """
        Execute base motion to goal.
        
        Args:
            goal_pos: [x, y, theta] goal position
            max_steps: maximum steps
            tolerance: position tolerance [m]
            path: optional global path for MPC tracking
        
        Returns:
            success: True if goal reached
        """
        print(f"\n=== BASE MOTION ===")
        print(f"Goal: {goal_pos}")
        
        # self._set_control_mode(mode='velocity')
        self.robot.mode = 'vel'
        
        if path is not None:
            print(f"Raw path: {len(path)} waypoints")
            
            # Process path: shortcut + smooth
            if self.base_planner is not None:
                from global_planners import shortcut_path, smooth_path
                
                print("Processing path...")
                smooth_points = self.config.get('smooth_points', 100)
                
                # Shortcut
                path = shortcut_path(path, self.base_planner, max_iterations=50)
                
                # Smooth
                path = smooth_path(path, num_points=smooth_points)
                
                print(f"Tracking processed path: {len(path)} waypoints")
            else:
                print(f"Tracking path without processing: {len(path)} waypoints")
            
            mode = "tracking"
            path_idx = 0
        else:
            print(f"Direct MPC to goal")
            mode = "direct"
        
        self.phase = "base_moving"
        print("BASE STARTING POSITION:", self.get_base_position())
        
        for t in tqdm(range(max_steps), desc="Base motion"):
            x_current = self.get_base_position()
            
            if mode == "tracking" and path is not None:
                # Waypoint tracking logic
                if path_idx < len(path):
                    target_pt = path[path_idx]
                    dist_to_waypoint = np.linalg.norm(x_current[:2] - np.array(target_pt))
                    
                    # Switch to next waypoint if close enough
                    if dist_to_waypoint < 0.4 and path_idx < len(path) - 1:
                        path_idx += 1
                        print(f"  Reached waypoint {path_idx}/{len(path)}")
                    
                    # Extract reference window for MPC horizon
                    ref_window = self._get_base_reference_window(path, path_idx, x_current)
                    self.base_controller.set_reference_trajectory(ref_window)
                
                # Solve MPC with trajectory tracking
                u_base, _, _ = self.base_controller.solve(x_current)
            else:
                # Direct MPC (no trajectory, just goal in cost function)
                self.base_controller.x_ref_traj = None  # Clear any previous trajectory
                u_base, _, _ = self.base_controller.solve(x_current)
            
            # Apply control
            action = np.zeros(self.total_action_dim)
            action[0] = u_base[0]
            action[1] = u_base[1]
            
            ob, _, _, _, _ = self.env.step(action)
            self.history.append(ob)
            
            # Check convergence
            distance = np.linalg.norm(x_current[:2] - goal_pos[:2])
            print("end effector position:", self.get_ee_pose())
            if distance < tolerance:
                print(f"✓ Base goal reached at step {t}")
                print(f"  Final position: ({x_current[0]:.3f}, {x_current[1]:.3f})")
                print(f"  Distance to goal: {distance:.3f}m")
                return True
            
            if t % 50 == 0:
                print(f"  Step {t}: distance = {distance:.3f}m")
        
        print(f"⚠ Base motion timeout (distance = {distance:.3f}m)")
        return False
    
    def _get_base_reference_window(self, path: List, current_idx: int, 
                                   x_current: np.ndarray) -> np.ndarray:
        """
        Extract reference window from path for MPC horizon.
        
        Args:
            path: list of (x, y) waypoints
            current_idx: current waypoint index
            x_current: current state [x, y, theta]
        
        Returns:
            ref_window: (3, N+1) reference [x, y, theta] for MPC
        """
        N = self.base_controller.N
        ref_window = np.zeros((3, N + 1))
        
        # Fill reference from path
        for k in range(N + 1):
            path_idx = min(current_idx + k, len(path) - 1)
            ref_window[0, k] = path[path_idx][0]  # x
            ref_window[1, k] = path[path_idx][1]  # y
            
            # Compute orientation toward next waypoint
            if path_idx < len(path) - 1:
                dx = path[path_idx + 1][0] - path[path_idx][0]
                dy = path[path_idx + 1][1] - path[path_idx][1]
                ref_window[2, k] = np.arctan2(dy, dx)
            else:
                # At goal, use final orientation
                ref_window[2, k] = x_current[2]
        
        return ref_window
    
    def execute_arm_motion(self, target_ee_pos: np.ndarray, max_steps: int = 300,
                          tolerance: float = 0.01, q_path: Optional[np.ndarray] = None) -> bool:
        """
        Execute arm motion to reach target end-effector position.
        
        Args:
            target_ee_pos: [x, y, z] target EE position
            max_steps: maximum steps
            tolerance: position tolerance [m]
            q_path: optional pre-computed joint trajectory (T, n_joints)
        
        Returns:
            success: True if target reached
        """
        print(f"\n=== ARM MOTION ===")
        print(f"Target EE: {target_ee_pos}")
        
        #self._set_control_mode('acceleration')
        self.robot.mode = 'acc'
        self.phase = "arm_moving"
        
        # Compute target joint configuration via IK
        q_target = self._ik_target(target_ee_pos)
        if q_target is None:
            print("⚠ IK failed")
            return False
        
        print(f"Target joints: {q_target}")
        
        # Build roadmap and find path NOW (after base has moved)
        if q_path is None and self.arm_planner is not None:
            print("\n🗺️  Planning arm path...")
            
            # Get current arm configuration (AFTER base moved!)
            q_current, _ = self.get_arm_state()
            
            # Build roadmap (if not already built or if PRM)
            if hasattr(self.arm_planner, 'build_roadmap'):
                n_samples = self.config.get('arm_prm_samples', 500)
                k_neighbors = self.config.get('arm_prm_k_neighbors', 10)
                self.arm_planner.build_roadmap(n_samples=n_samples, k_neighbors=k_neighbors)
            
            # Find path from current to target
            q_path = self.arm_planner.find_path(q_current, q_target)
            
            if q_path is None:
                print("⚠️  Arm path not found, falling back to direct MPC")
        
        # Process path if available
        if q_path is not None:
            print(f"Raw joint-space path: {q_path.shape[0]} waypoints")
            
            # Process path: shortcut + smooth
            if self.arm_planner is not None:
                from arm_global_planners import shortcut_arm_path, smooth_arm_path
                
                print("Processing arm path...")
                smooth_points = self.config.get('smooth_points', 100)
                
                # Shortcut
                q_path = shortcut_arm_path(q_path, self.arm_planner, max_iterations=50)
                
                # Smooth
                q_path = smooth_arm_path(q_path, num_points=smooth_points)
                
                print(f"✓ Tracking processed path: {q_path.shape[0]} waypoints\n")
            else:
                print(f"Tracking path without processing: {q_path.shape[0]} waypoints\n")
            
            mode = "tracking"
            path_idx = 0
        else:
            print(f"Direct MPC planning to IK target\n")
            mode = "planning"
        
        for t in tqdm(range(max_steps), desc="Arm motion"):
            q_current, qd_current = self.get_arm_state()
            print("joint config:", q_current)
            ee_current = self.get_ee_pose()
            print(f"  Step {t}: EE position = {ee_current}, target = {target_ee_pos}")
            
            if mode == "tracking" and q_path is not None:
                # Extract reference window for MPC
                ref_window = self._get_arm_reference_window(q_path, path_idx)
                self.arm_controller.set_reference_trajectory(ref_window)
                
                # Advance waypoint if close enough
                if path_idx < len(q_path) - 1:
                    dist_to_waypoint = np.linalg.norm(q_current - q_path[path_idx])
                    if dist_to_waypoint < 0.1:  # 0.1 rad threshold
                        path_idx += 1
                        if t % 20 == 0:
                            print(f"  Reached waypoint {path_idx}/{len(q_path)}")
            else:
                # Direct planning mode - clear reference
                self.arm_controller.q_ref_traj = None
                self.arm_controller.q_target = q_target
            
            # Solve MPC
            u_arm, q_next, qd_next, _ = self.arm_controller.solve(q_current, qd_current)
            
            # Apply control (only arm moves)
            action = np.zeros(self.total_action_dim)
            action[self.arm_indices] = u_arm
            
            ob, _, _, _, _ = self.env.step(action)
            self.history.append(ob)
            
            # Check convergence
            ee_current = self.get_ee_pose()
            print(f"  Step {t}: EE position = {ee_current}, target = {target_ee_pos}")
            ee_error = np.linalg.norm(ee_current - target_ee_pos)
            
            if ee_error < tolerance:
                print(f"✓ Arm target reached at step {t}")
                print(f"  Final EE position: {ee_current}")
                print(f"  Error: {ee_error*1000:.2f}mm")
                return True
            
            if t % 20 == 0:
                print(f"  Step {t}: EE error = {ee_error*1000:.2f}mm")
        
        print(f"⚠ Arm motion timeout (error = {ee_error*1000:.2f}mm)")
        return False
    
    def _get_arm_reference_window(self, q_path: np.ndarray, current_idx: int) -> np.ndarray:
        """
        Extract reference window from joint-space path for MPC horizon.
        
        Args:
            q_path: (T, n_joints) joint trajectory
            current_idx: current waypoint index
        
        Returns:
            ref_window: (n_joints, N+1) reference for MPC
        """
        N = self.arm_controller.N
        n_joints = q_path.shape[1]
        ref_window = np.zeros((n_joints, N + 1))
        
        for k in range(N + 1):
            path_idx = min(current_idx + k, len(q_path) - 1)
            ref_window[:, k] = q_path[path_idx]
        
        return ref_window
    
    def _ik_target(self, target_ee_pos: np.ndarray) -> Optional[np.ndarray]:
        """
        IK using PyBullet with proper limits and rest poses.
        
        Args:
            target_ee_pos: [x, y, z] target position
        
        Returns:
            q_target: (n_joints,) joint configuration or None
        """
        try:
            robot_id = self.robot._robot
            arm_joints = self.arm_pb_idxs  # PyBullet joint IDs
            ee_link_idx = self.ee_link_idx
            
            # 1. Get joint limits and ranges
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
                # Rest pose: current position
                rest_poses.append(p.getJointState(robot_id, jid)[0])
            
            # 2. Call IK with limits
            q_full = p.calculateInverseKinematics(
                bodyUniqueId=robot_id,
                endEffectorLinkIndex=ee_link_idx,
                targetPosition=target_ee_pos,
                lowerLimits=lower_limits,
                upperLimits=upper_limits,
                jointRanges=joint_ranges,
                restPoses=rest_poses,
                maxNumIterations=1000,
                residualThreshold=1e-4
            )
            
            # 3. Extract only the arm joints from full solution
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
            
            # 4. Verify solution
            for i, (jid, q) in enumerate(zip(arm_joints, q_solution)):
                p.resetJointState(robot_id, jid, q)
            
            link_state = p.getLinkState(robot_id, ee_link_idx)
            ee_achieved = np.array(link_state[0])
            error = np.linalg.norm(ee_achieved - target_ee_pos)
            
            if error > 0.05:  # 5cm tolerance
                print(f"⚠ IK solution inaccurate (error: {error*1000:.1f}mm)")
            
            return q_solution
            
        except Exception as e:
            print(f"⚠ IK failed: {e}")
            return None
    
    def execute_smooth_transition(self, delay_steps: int = 10) -> None:
        """
        Smooth transition between base and arm motion.
        Gradually brings base to stop before arm starts.
        
        Args:
            delay_steps: steps to decelerate base
        """
        print(f"\n=== SMOOTH TRANSITION (delay={delay_steps}) ===")
        
        for t in range(delay_steps):
            # Zero control to let base settle
            action = np.zeros(self.total_action_dim)
            ob, _, _, _, _ = self.env.step(action)
            self.history.append(ob)
        
        print("✓ Transition complete")
    
    def execute_task(self, target_pos: np.ndarray, 
                    approach_dist: float = 0.6,
                    smooth_transition: bool = True,
                    global_path: Optional[List] = None,
                    arm_path: Optional[np.ndarray] = None) -> bool:
        """
        Execute full pick-and-place task.
        
        Args:
            target_pos: [x, y, z] target position (e.g., table)
            approach_dist: base distance from target
            smooth_transition: enable smooth transition
            global_path: optional pre-computed path for base
            arm_path: optional pre-computed joint trajectory for arm
        
        Returns:
            success: True if task completed
        """
        print("\n" + "="*70)
        print("MOBILE MANIPULATION TASK")
        print("="*70)
        
        # Phase 1: Base motion
        base_goal = self.compute_base_goal_from_target(target_pos, approach_dist)
        success = self.execute_base_motion(base_goal, path=global_path)
        
        if not success:
            print("❌ Task failed: base motion unsuccessful")
            return False
        
        # Smooth transition
        if smooth_transition:
            self.execute_smooth_transition(delay_steps=20)
        
        # Phase 2: Arm motion
        success = self.execute_arm_motion(target_pos, q_path=arm_path)
        
        if not success:
            print("❌ Task failed: arm motion unsuccessful")
            return False
        
        self.phase = "done"
        print("\n" + "="*70)
        print("✓ TASK COMPLETED")
        print("="*70)
        
        return True