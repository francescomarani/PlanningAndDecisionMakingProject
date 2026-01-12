# Albert Mobile Manipulator - Motion Planning

Complete Python codebase for mobile manipulation with **explicit mode selection** for MPC controllers and **sequential base + arm planning**.

## 🏗️ Architecture

```
dynamics.py              # Robot dynamics models (base + arm)
global_planners.py       # PRM, RRT, RRT* planners
mpc_controllers.py       # MPC with trajectory tracking & collision avoidance
task_planner.py          # High-level task coordinator (base → arm)
configs.py               # Pre-configured scenarios
main.py                  # CLI entry point
```

## ✨ Key Features

### 🎯 **Explicit Mode Selection**

Both **Base MPC** and **Arm MPC** have **two distinct modes**:

| Mode | Description | Use Case |
|------|-------------|----------|
| **PLANNER** | Goal in cost function → generates trajectory | Simple scenarios, open spaces |
| **TRACKER** | Reference trajectory → follows pre-computed path | Complex obstacles, optimal paths |

```bash
# Explicit mode selection
--base_mode planner|tracker
--arm_mode planner|tracker

# Global planner (when mode=tracker)
--base_global_planner prm|rrt|rrt*
--arm_global_planner prm|rrt|rrt*  # rrt* falls back to rrt for the arm
```

### 🚗 Base MPC Features
- ✅ **Dual mode**: PLANNER (goal) or TRACKER (path)
- ✅ **Collision avoidance** via barrier functions
- ✅ **Waypoint progression** logic
- ✅ **Auto mode detection** in solve()

### 🦾 Arm MPC Features
- ✅ **Dual mode**: PLANNER (IK goal) or TRACKER (joint trajectory)
- ✅ **Torque constraints** via Pinocchio
- ✅ **Smooth motion** with configurable weights
- ⚠️ TRACKER mode stub (joint-space planning TODO)

### 🗺️ Global Planners
- **PRM**: Fast, good for known environments
- **RRT**: Quick, suboptimal paths
- **RRT***: Slower but optimal

## 📦 Installation

```bash
cd albert_planning
python3 -m venv venv
source venv/bin/activate
pip install -e .
cd planning
# NOTE: main.py run commands are untested; please validate in your environment.
python main.py --config default --render --approach_dist 0.5 --initial_x 4.0  --initial_y 2.0 --bottle_pose 0 --bottle_final_pose 1

```

## 🎮 Preset Configurations

### List Available Presets
```bash
python main.py --list_configs
```

### Use a Preset
```bash
# Default planner (base + arm)
python main.py --config default --render --target_x -1.55 --target_y 1.0 --target_z 1.5

# Base tracker with PRM
python main.py --config tracker_prm --render --target_x 3.0 --target_y 2.0

# Arm tracker with PRM
python main.py --config arm_tracker_prm --render --target_x 2.0 --target_y 1.0 --target_z 0.8
```

Available presets: `default`, `tracker_prm`, `tracker_rrt`, `tracker_rrt_star`, `arm_tracker_prm`, `arm_tracker_rrt`, `both_tracker_prm`, `both_tracker_mixed`, `compare_prm_vs_rrt`, `compare_planner_vs_tracker`

## 🚀 Usage Examples
Note: The `main.py` run commands in this section are untested; please validate in your environment.

### 1️⃣ Base Example: Base & Arm PLANNER mode

**Reach the bottle with base + arm using the default planner preset**

```bash
python main.py --config tracker_rrt_star  --render --approach_dist 0.6 --target_x -1.55 --target_y 1.0 --target_z 0.75 --initial_x 4.0  --initial_y 2.0
```

**How it works:**
- ✅ Base MPC: Goal `(-1.55, 1.0)` in cost → generates path on-the-fly
- ✅ Arm MPC: IK target `q*` in cost → reaches joint configuration

---

### 2️⃣ Base: TRACKER mode, Arm: PLANNER mode

**Base tracks PRM path, Arm plans directly**

```bash
python main.py \
  --render \
  --base_mode tracker \
  --base_global_planner prm \
  --prm_samples 1000 \
  --arm_mode planner \
  --target_x 3.0 --target_y 2.0 --target_z 0.8
```

**How it works:**
1. ✅ **PRM** plans path: `[(x0,y0), ..., (xN,yN)]`
2. ✅ **Base MPC** tracks reference:
   ```python
   ref = extract_window(path, idx, N)
   mpc.set_reference_trajectory(ref)
   mpc.solve()  # Tracks reference
   ```
3. ✅ **Arm MPC** plans to IK goal directly

---

### 3️⃣ Base: TRACKER with RRT*, Arm: PLANNER

**Use RRT* for complex obstacle scenarios**

```bash
python main.py \
  --render \
  --base_mode tracker \
  --base_global_planner rrt* \
  --rrt_max_iter 5000 \
  --arm_mode planner \
  --target_x 4.0 --target_y 1.5 --target_z 0.8 \
  --base_horizon 30
```

**Features:**
- ✅ RRT* finds optimal collision-free path
- ✅ Base MPC tracks path with runtime obstacle avoidance
- ✅ Arm MPC plans directly to target
- ✅ **Obstacles automatically detected from environment**

---

### 4️⃣ Both: TRACKER mode

**Full joint-space and cartesian planning**

```bash
python main.py \
  --render \
  --base_mode tracker \
  --base_global_planner prm \
  --arm_mode tracker \
  --arm_global_planner prm \
  --target_x 2.0 --target_y 1.0 --target_z 0.8
```

Or use preset:
```bash
python main.py --config both_tracker_prm --render
```

**How it works:**
- ✅ Base PRM plans in (x, y) avoiding obstacles
- ✅ Base MPC tracks cartesian path
- ✅ Arm PRM plans in joint space avoiding self-collision
- ✅ Arm MPC tracks joint trajectory

---

### 4️⃣ Tuning MPC Weights

```bash
python main.py \
  --render \
  --base_wx 100.0    # ↑ Aggressive tracking
  --base_wu 5.0      # ↓ Allow large inputs
  --arm_wq 80.0      # ↑ Accurate positioning
  --arm_wv 2.0       # ↓ Fast motion
  --arm_wa 0.1       # ↓ Smooth acceleration
  --base_horizon 40  # Longer lookahead
  --target_x 2.0 --target_y 1.0 --target_z 0.8
```

**Weight guidelines:**
- `wx/wq` (tracking): Higher → more accurate, slower
- `wu/wa` (input): Lower → aggressive, Higher → smooth
- `wv` (velocity): Dampens motion, prevents oscillations
- `horizon`: Longer → better planning, slower solve

---

### 5️⃣ Arm-Only Test (Skip Base Motion)

```bash
# Start robot near target, test arm MPC only
python main.py \
  --render \
  --target_x 0.5 --target_y 0.0 --target_z 0.8 \
  --approach_dist 0.5 \
  --base_max_steps 10 \
  --arm_horizon 25 \
  --arm_wq 100.0
```

---

## 🎛️ Parameter Reference

### Task Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--target_x/y/z` | 0, 0, 0.8 | Target position [m] |
| `--approach_dist` | 0.6 | Base distance from target [m] |
| `--dt` | 0.05 | Timestep [s] |
| `--render` | False | Enable PyBullet GUI |

### Planning Mode
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--base_mode` | planner | **planner** (goal in cost) or **tracker** (follow path) |
| `--base_global_planner` | prm | Global planner when base_mode=tracker: **prm**, **rrt**, **rrt*** |
| `--arm_mode` | planner | **planner** (goal in cost) or **tracker** (follow trajectory) |
| `--arm_global_planner` | prm | Global planner when arm_mode=tracker (prm/rrt; rrt* falls back to rrt) |
| `--prm_samples` | 1000 | PRM roadmap samples |
| `--prm_k_neighbors` | 10 | PRM nearest neighbors |
| `--rrt_max_iter` | 5000 | RRT/RRT* max iterations |

### Base MPC
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--base_horizon` | 20 | MPC prediction horizon |
| `--base_max_iter` | 30 | IPOPT max iterations |
| `--base_wx` | 50.0 | State tracking weight |
| `--base_wu` | 20.0 | Input penalty weight |
| `--base_max_steps` | 800 | Max simulation steps |

### Arm MPC
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--arm_horizon` | 20 | MPC prediction horizon |
| `--arm_max_iter` | 50 | IPOPT max iterations |
| `--arm_wq` | 50.0 | Position tracking weight |
| `--arm_wv` | 5.0 | Velocity penalty weight |
| `--arm_wa` | 0.5 | Acceleration penalty weight |
| `--arm_max_steps` | 300 | Max simulation steps |
| `--no_torque_constraints` | flag | Disable torque limits |

### Arm Global Planner
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--arm_prm_samples` | 500 | Arm PRM samples in joint space |
| `--arm_prm_k_neighbors` | 10 | Arm PRM nearest neighbors |
| `--arm_rrt_max_iter` | 2000 | Arm RRT max iterations |

### Obstacles
**Automatically detected from BarEnvironment** via `env.get_obstacles()`
- No manual specification needed
- Obstacles are part of environment setup

---

## 🔬 Implementation Details

### Explicit Mode Selection

```bash
# PLANNER mode (default): MPC generates trajectory to goal
python main.py --base_mode planner --arm_mode planner

# TRACKER mode: MPC tracks pre-computed path
python main.py --base_mode tracker --base_global_planner prm

# Mixed: Base tracks, Arm plans
python main.py --base_mode tracker --arm_mode planner
```

### Base MPC: Trajectory Planning vs Tracking

```python
# In mpc_controllers.py

class BaseMPC:
    def solve(self, x_init):
        # Check mode
        if self.x_ref_traj is not None:
            # TRACKING MODE: use reference trajectory
            for k in range(N + 1):
                self.opti.set_value(self.p_x_ref[k], self.x_ref_traj[:, k])
        else:
            # PLANNING MODE: use fixed target
            for k in range(N + 1):
                self.opti.set_value(self.p_x_ref[k], self.x_target)
        
        sol = self.opti.solve()
        return u_opt, x_next, x_traj
```

### Reference Window Extraction

```python
# In task_planner.py

def _get_base_reference_window(self, path, current_idx, x_current):
    """Extract N+1 waypoints ahead from path."""
    ref_window = np.zeros((3, N + 1))
    
    for k in range(N + 1):
        path_idx = min(current_idx + k, len(path) - 1)
        ref_window[0:2, k] = path[path_idx]  # x, y
        
        # Compute heading toward next point
        if path_idx < len(path) - 1:
            dx = path[path_idx+1][0] - path[path_idx][0]
            dy = path[path_idx+1][1] - path[path_idx][1]
            ref_window[2, k] = atan2(dy, dx)
    
    return ref_window
```

### Waypoint Progression

```python
# In task_planner.py

if dist_to_waypoint < 0.4 and path_idx < len(path) - 1:
    path_idx += 1  # Advance to next waypoint
    print(f"Reached waypoint {path_idx}/{len(path)}")

ref_window = self._get_base_reference_window(path, path_idx, x_current)
self.base_controller.set_reference_trajectory(ref_window)
```

---

## 🧪 Testing Different Scenarios

### Scenario 1: Cluttered Environment (TRACKER)
```bash
python main.py --render \
  --base_mode tracker \
  --base_global_planner rrt* \
  --target_x 4.0 --target_y 2.0 --target_z 0.8 \
  --base_horizon 35
```
*Obstacles automatically detected from environment*

### Scenario 2: Fast Aggressive Motion (PLANNER)
```bash
python main.py --render \
  --base_mode planner \
  --arm_mode planner \
  --base_wx 30.0 --base_wu 5.0 \
  --arm_wv 2.0 --arm_wa 0.1 \
  --target_x 2.5 --target_y 1.5 --target_z 0.8
```

### Scenario 3: Precise Slow Motion (PLANNER)
```bash
python main.py --render \
  --base_mode planner \
  --base_wx 100.0 --base_wu 50.0 \
  --arm_wq 100.0 --arm_wv 10.0 --arm_wa 2.0 \
  --base_horizon 30 --arm_horizon 30 \
  --target_x 1.0 --target_y 0.5 --target_z 0.85
```

### Scenario 4: Compare PRM vs RRT vs RRT*
```bash
# PRM (fast build, good for known environments)
python main.py --render --base_mode tracker --base_global_planner prm \
  --prm_samples 1000 --target_x 3.0 --target_y 2.0 --target_z 0.8

# RRT (fast planning, suboptimal)
python main.py --render --base_mode tracker --base_global_planner rrt \
  --rrt_max_iter 3000 --target_x 3.0 --target_y 2.0 --target_z 0.8

# RRT* (slower, optimal)
python main.py --render --base_mode tracker --base_global_planner rrt* \
  --rrt_max_iter 5000 --target_x 3.0 --target_y 2.0 --target_z 0.8
```

### Scenario 5: Arm Joint-Space Planning
```bash
# Arm uses PRM in joint space
python main.py --render \
  --arm_mode tracker \
  --arm_global_planner prm \
  --arm_prm_samples 500 \
  --target_x 2.0 --target_y 1.0 --target_z 0.8

# Both base and arm use global planners
python main.py --config both_tracker_prm --render \
  --target_x 3.0 --target_y 2.0 --target_z 0.8
```

---

## 🐛 Troubleshooting

### "MPC solver failed"
- **Cause**: Infeasible problem (obstacles, limits, bad reference)
- **Fix**: 
  - Increase horizon: `--base_horizon 40`
  - Relax weights: `--base_wu 5.0`
  - Check obstacle positions

### "Global planner failed to find path"
- **Cause**: No collision-free path exists
- **Fix**:
  - Increase samples: `--prm_samples 2000`
  - Check start/goal validity
  - Remove/move obstacles

### "Arm motion timeout"
- **Cause**: IK target unreachable or MPC can't track
- **Fix**:
  - Adjust `--approach_dist 0.7` (closer to target)
  - Increase `--arm_max_steps 500`
  - Disable torque constraints: `--no_torque_constraints`

### Base oscillates near goal
- **Cause**: Aggressive tracking, short horizon
- **Fix**:
  - Increase velocity damping: `--base_wu 30.0`
  - Longer horizon: `--base_horizon 30`

---

## 📊 Performance Tips

1. **Horizon length**: 
   - Short (10-15): Fast solve, reactive
   - Long (30-50): Smooth, anticipatory

2. **Global planner samples**:
   - Few (500): Fast build, sparse roadmap
   - Many (2000+): Slower build, better paths

3. **MPC iterations**:
   - `--base_max_iter 20`: Real-time (50Hz)
   - `--base_max_iter 50`: Accurate but slower

4. **Warm start**: Always enabled by default for speed

---

## 📝 Code Structure Summary

```
BaseMPC / ArmMPC:
├── __init__: Setup dynamics, weights, obstacles
├── set_reference_trajectory(): Enable tracking mode
├── _create_optimization(): Build CasADi problem
└── solve(): Auto-detect mode, solve, return control

MobileManipulationTask:
├── execute_base_motion(goal, path): Base → goal
├── execute_arm_motion(target_ee): Arm → target
└── execute_task(): Sequential base → arm

main.py:
├── parse_args(): CLI parsing
├── setup_base_controller(): MPC + optional global planner
├── setup_arm_controller(): Arm MPC
└── task.execute_task(): Run full mission
```

**Clean, modular, extensible!** 🎯
