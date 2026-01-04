import numpy as np
import casadi as cs
import pybullet as p
from adam.casadi.computations import KinDynComputations

class DifferentialDriveDynamics:
    def __init__(self, dt, facing_direction='-y'):
        """
        Differential drive dynamics model
        
        Args:
            dt: Time discretization step
            facing_direction: Direction robot faces in its local frame
                'x': robot front points in +x direction
                'y': robot front points in +y direction
                '-x': robot front points in -x direction  
                '-y': robot front points in -y direction (Albert default)
        """
        self.dt = dt
        self.facing_direction = facing_direction
        self.state_dim = 3  # [x, y, theta]
        self.input_dim = 2  # [v, omega]
        
        # Limits on state [x, y, theta]
        self.x_min = np.array([-10., -10., -2*np.pi])
        self.x_max = np.array([100., 100., 2*np.pi])
        
        # Limits on input [v, omega]
        self.u_min = np.array([-1.0, -2.0])
        self.u_max = np.array([1.0, 2.0])
    
    def continuous_dynamics(self, x, u):
        """
        Continuous-time dynamics: ẋ = f(x, u)
        
        Args:
            x: [x, y, theta] (CasADi symbolic)
            u: [v, omega] where v is forward velocity, omega is angular velocity
        
        Returns: 
            [ẋ, ẏ, θ̇]
        """
        # IMPORTANT: Match the robot's facing_direction!
        if self.facing_direction == 'x':
            x_dot = u[0] * cs.cos(x[2])
            y_dot = u[0] * cs.sin(x[2])
        elif self.facing_direction == '-x':
            x_dot = -u[0] * cs.cos(x[2])
            y_dot = -u[0] * cs.sin(x[2])
        elif self.facing_direction == 'y':
            # Robot facing +y: forward motion increases y, not x
            x_dot = -u[0] * cs.sin(x[2])
            y_dot = u[0] * cs.cos(x[2])
        elif self.facing_direction == '-y':
            # Robot facing -y: forward motion decreases y
            x_dot = u[0] * cs.sin(x[2])
            y_dot = -u[0] * cs.cos(x[2])
        else:
            raise ValueError(f"Invalid facing_direction: {self.facing_direction}")
        
        theta_dot = u[1]
        
        return cs.vertcat(x_dot, y_dot, theta_dot)
    
    def discrete_dynamics(self, x, u):
        """
        Discrete-time dynamics using Euler integration
        x[k+1] = x[k] + dt * f(x[k], u[k])
        """
        return x + self.dt * self.continuous_dynamics(x, u)
    
    def simulate_step(self, x, u):
        """
        Simulate one step (for numpy arrays, not CasADi)
        Used in simulation loop
        """
        x_next = np.zeros(3)
        
        if self.facing_direction == 'x':
            x_next[0] = x[0] + self.dt * u[0] * np.cos(x[2])
            x_next[1] = x[1] + self.dt * u[0] * np.sin(x[2])
        elif self.facing_direction == '-x':
            x_next[0] = x[0] - self.dt * u[0] * np.cos(x[2])
            x_next[1] = x[1] - self.dt * u[0] * np.sin(x[2])
        elif self.facing_direction == 'y':
            x_next[0] = x[0] - self.dt * u[0] * np.sin(x[2])
            x_next[1] = x[1] + self.dt * u[0] * np.cos(x[2])
        elif self.facing_direction == '-y':
            x_next[0] = x[0] + self.dt * u[0] * np.sin(x[2])
            x_next[1] = x[1] - self.dt * u[0] * np.cos(x[2])
        
        x_next[2] = x[2] + self.dt * u[1]
        
        return x_next
    

class ManipulatorDynamics:
    """
    Simplified arm dynamics for double-integrator with inverse dynamics from Adam.
    
    - State: x = [q, qdot] (joint positions/velocities)
    - Input: u = qddot (joint accelerations)
    - Discrete dynamics: q_{k+1} = q_k + dt*qdot_k, qdot_{k+1} = qdot_k + dt*qddot_k
    - Inverse dynamics: tau = M(q)*qddot + h(q, qdot) via Adam/CasADi
    """

    def __init__(self, robot, arm_indices, dt, urdf_path=None):
        """
        Args:
            robot: Robot instance with PyBullet loaded
            arm_indices: list of action-space indices for arm joints (e.g. [2,3,4,5,6,7,8])
            dt: timestep
            urdf_path: path to URDF file (uses robot._urdf_file if None)
        """
        self.robot = robot
        self.arm_indices = list(arm_indices)
        self.dt = float(dt)
        self.n = len(self.arm_indices)
        
        # Extract joint limits
        self.q_min, self.q_max = self._extract_limits("_limit_pos_j", offset=1, default=3.0)
        self.qd_min, self.qd_max = self._extract_limits("_limit_vel_j", offset=1, default=2.0)
        self.tau_min, self.tau_max = self._extract_limits("_limit_tor_j", offset=0, default=50.0)
        
        # Acceleration limits - try robot limits, otherwise use generous defaults
        try:
            acc = robot._limit_acc_j
            self.u_min = np.array([acc[0, idx] for idx in arm_indices])
            self.u_max = np.array([acc[1, idx] for idx in arm_indices])
        except Exception:
            # Use generous defaults to avoid infeasibility
            self.u_min = -np.ones(self.n) * 10.0
            self.u_max = np.ones(self.n) * 10.0
        
        
        # CasADi symbols for dynamics
        q = cs.SX.sym("q", self.n)
        qd = cs.SX.sym("qd", self.n)
        qdd = cs.SX.sym("qdd", self.n)
        state = cs.vertcat(q, qd)
        rhs = cs.vertcat(qd, qdd)
        self.f = cs.Function("f", [state, qdd], [rhs])
        
        # Double integrator discrete dynamics (simple Euler)
        #q_next = q + self.dt * qd
        #qd_next = qd + self.dt * qdd
        #self.discrete_f = cs.Function("discrete_f", [state, qdd], [cs.vertcat(q_next, qd_next)])
        
        # Build inverse dynamics with Adam
        self.inv_dyn = self._build_inverse_dynamics(urdf_path)

    def _extract_limits(self, attr, offset, default):
        """Extract joint limits from robot."""
        try:
            limits = getattr(self.robot, attr)
            lo = np.array([limits[0, idx + offset] for idx in self.arm_indices])
            hi = np.array([limits[1, idx + offset] for idx in self.arm_indices])
        except Exception:
            lo = -np.ones(self.n) * float(default)
            hi = np.ones(self.n) * float(default)
        return lo, hi

    import casadi as cs

    def _build_inverse_dynamics(self, urdf_path):
        """Build inverse dynamics con Pinocchio - approssimazione lineare."""
        import pinocchio as pin
        import numpy as np
        
        print("\n=== Building Inverse Dynamics (Linear Approximation) ===")
        
        if urdf_path is None:
            urdf_path = getattr(self.robot, "_urdf_file", None)
        if urdf_path is None:
            raise RuntimeError("URDF path not provided")
        
        # Load and reduce model
        model = pin.buildModelFromUrdf(urdf_path)
        arm_joints = ["mmrobot_joint1", "mmrobot_joint2", "mmrobot_joint3",
                    "mmrobot_joint4", "mmrobot_joint5", "mmrobot_joint6", 
                    "mmrobot_joint7"]
        
        arm_joint_ids = [model.getJointId(jn) for jn in arm_joints 
                        if model.existJointName(jn)]
        joints_to_lock = [i for i in range(1, model.njoints) 
                        if i not in arm_joint_ids]
        
        model_red = pin.buildReducedModel(model, joints_to_lock, pin.neutral(model))
        data_red = model_red.createData()
        
        if model_red.nv != 7:
            raise RuntimeError(f"Expected 7 DOF, got {model_red.nv}")
        
        self._pin_model = model_red
        self._pin_data = data_red
        
        print(f"✓ Pinocchio model ready: {model_red.nv} DOF")
        
        # Funzione per calcolare M e h
        def compute_M_h(q, qd):
            """
            Compute mass matrix M(q) and bias forces h(q,qd).
            Used for linear approximation: tau ≈ M*qdd + h
            """
            q_np = np.array(q).flatten()
            qd_np = np.array(qd).flatten()
            
            # Compute M(q) usando CRBA
            M = pin.crba(self._pin_model, self._pin_data, q_np)
            
            # Compute h(q,qd) = C(q,qd)*qd + g(q) usando RNEA con qdd=0
            h = pin.rnea(self._pin_model, self._pin_data, q_np, qd_np, np.zeros(7))
            
            return M, h
        
        self.compute_M_h = compute_M_h
        
        print("✓ Linear torque approximation ready\n")
        
        return None