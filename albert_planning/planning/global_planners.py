"""
Global motion planners: PRM, RRT, RRT*, RRT-Connect.
"""
import numpy as np
import pybullet as p
from scipy.spatial import KDTree
import heapq
import random
from typing import List, Optional, Tuple


class BasePlanner:
    """Base class for sampling-based planners."""
    
    def __init__(self, bounds, robot_radius=0.35, step_size=0.1, robot_id=None):
        self.x_min, self.x_max, self.y_min, self.y_max = bounds
        self.robot_radius = robot_radius
        self.step_size = step_size
        self.robot_id = robot_id
    
    def is_free(self, pos: Tuple[float, float]) -> bool:
        """Check if position is collision-free using AABB."""
        x, y = pos
        r = self.robot_radius
        
        # Define a Box around the robot position
        # Z: Start at 0.1 (above floor) and go up to 1.5 (head height)
        aabb_min = [x - r, y - r, 0.1]
        aabb_max = [x + r, y + r, 1.5]
        
        # Ask PyBullet: "What objects are inside this box?"
        overlaps = p.getOverlappingObjects(aabb_min, aabb_max)
        if overlaps:
            for body_id, _ in overlaps:
                # Skip robot itself!
                if body_id == self.robot_id:
                    print(" Skipping robot itself in collision check")
                    continue
                
                body_name = p.getBodyInfo(body_id)[1].decode('utf-8')
                if "floor" not in body_name.lower() and "plane" not in body_name.lower():
                    return False  # Found a valid obstacle
        return True  # Box is empty
    
    def check_edge(self, p1: Tuple, p2: Tuple) -> bool:
        """Check if straight line is collision-free."""
        dist = np.linalg.norm(np.array(p2) - np.array(p1))
        steps = max(1, int(dist / self.step_size))
        
        for i in range(steps + 1):
            alpha = i / steps
            pt = (1 - alpha) * np.array(p1) + alpha * np.array(p2)
            if not self.is_free(tuple(pt)):
                return False
        return True
    
    def sample_free(self) -> Tuple[float, float]:
        """Sample random free configuration."""
        max_attempts = 1000
        for _ in range(max_attempts):
            x = random.uniform(self.x_min, self.x_max)
            y = random.uniform(self.y_min, self.y_max)
            if self.is_free((x, y)):
                return (x, y)
        raise RuntimeError("Could not sample free configuration")


class PRMPlanner(BasePlanner):
    """Probabilistic Roadmap planner."""
    
    def __init__(self, bounds, robot_radius=0.35, step_size=0.1, robot_id=None):
        super().__init__(bounds, robot_radius, step_size, robot_id)
        self.graph = {}
        self.samples = []
        self.kdtree = None
    
    def build_roadmap(self, n_samples=1000, k_neighbors=10):
        """Build PRM roadmap."""
        print(f"PRM: Sampling {n_samples} nodes...")
        self.samples = []
        self.graph = {}
        
        # 1. Random Sampling
        attempts = 0
        while len(self.samples) < n_samples and attempts < n_samples * 5:
            attempts += 1
            rand_x = random.uniform(self.x_min, self.x_max)
            rand_y = random.uniform(self.y_min, self.y_max)
            if self.is_free((rand_x, rand_y)):
                self.samples.append((rand_x, rand_y))
                self.graph[len(self.samples)-1] = []
        
        if len(self.samples) < 2:
            raise RuntimeError("Failed to sample enough nodes")
        
        print(f"PRM: Connecting {len(self.samples)} nodes (k={k_neighbors})...")
        # 2. Vectorized KNN Connections
        sample_array = np.array(self.samples)
        for i, point in enumerate(sample_array):
            dists = np.linalg.norm(sample_array - point, axis=1)
            closest_indices = np.argsort(dists)[1:k_neighbors + 1]
            
            for j in closest_indices:
                if j <= i:
                    continue
                if self.check_edge(self.samples[i], self.samples[j]):
                    self.graph[i].append(j)
                    self.graph[j].append(i)
        
        self.kdtree = KDTree(sample_array)
        print(f"PRM: Roadmap ready")
    
    def find_path(self, start: Tuple, goal: Tuple) -> List[Tuple]:
        """A* search on roadmap."""
        # Check Validity
        if not self.is_free(start):
            print("Start is obstructed!")
            return []
        if not self.is_free(goal):
            print("Goal is obstructed!")
            return []
        
        # Add start/goal to graph
        start_idx = len(self.samples)
        self.samples.append(start)
        self.graph[start_idx] = []
        
        goal_idx = len(self.samples)
        self.samples.append(goal)
        self.graph[goal_idx] = []
        
        # Connect to nearest neighbors
        for pt, idx in [(start, start_idx), (goal, goal_idx)]:
            dists, indices = self.kdtree.query(pt, k=15)
            for j, d in zip(indices, dists):
                if d < 5.0 and self.check_edge(pt, self.samples[j]):
                    self.graph[idx].append(j)
                    self.graph[j].append(idx)
        
        # A* search
        # Queue: (f_score, node, path, g_score)
        queue = [(0, start_idx, [], 0)]
        visited = set()
        
        while queue:
            # Extract f_score and g_score
            f_score, curr, path, g_score = heapq.heappop(queue)
            if curr in visited:
                continue
            visited.add(curr)
            
            path = path + [self.samples[curr]]
            if curr == goal_idx:
                return path
            
            for neighbor in self.graph.get(curr, []):
                if neighbor not in visited:
                    edge_cost = np.linalg.norm(np.array(self.samples[curr]) - np.array(self.samples[neighbor]))
                    # A*: g_score = actual cost from start
                    new_g_score = g_score + edge_cost
                    heuristic = np.linalg.norm(np.array(self.samples[neighbor]) - np.array(goal))
                    new_f_score = new_g_score + heuristic
                    # Push (f_score, node, path, g_score)
                    heapq.heappush(queue, (new_f_score, neighbor, path, new_g_score))
        
        return []

    def draw_roadmap(self):
        print(f"Drawing full roadmap with {len(self.samples)} nodes...")
        for i, neighbors in self.graph.items():
            p1 = self.samples[i]
            for j in neighbors:
                # Only draw if i < j to avoid drawing every line twice
                if i < j:
                    p2 = self.samples[j]
                    # Blue lines, thin
                    p.addUserDebugLine([p1[0], p1[1], 0.1], 
                                       [p2[0], p2[1], 0.1], 
                                       [0, 0, 1], lineWidth=1, lifeTime=0)
                    
    def draw_path(self, path):
        p.removeAllUserDebugItems()
        for i in range(len(path) - 1):
            p.addUserDebugLine([path[i][0], path[i][1], 0.1], 
                               [path[i+1][0], path[i+1][1], 0.1], 
                               [0, 1, 0], lineWidth=3)



def get_planner(planner_type: str, bounds, robot_radius=0.35, robot_id=None) -> BasePlanner:
    """Factory function for planners."""
    if planner_type.lower() == 'prm':
        return PRMPlanner(bounds, robot_radius, robot_id=robot_id)
    elif planner_type.lower() == 'rrt':
        return RRTPlanner(bounds, robot_radius, robot_id=robot_id)
    elif planner_type.lower() == 'rrt*':
        return RRTStarPlanner(bounds, robot_radius, robot_id=robot_id)
    else:
        raise ValueError(f"Unknown planner: {planner_type}")


# ============================================================================
# PATH PROCESSING FUNCTIONS
# ============================================================================

def shortcut_path(path: List[Tuple], planner, max_iterations: int = 50) -> List[Tuple]:
    """
    Remove unnecessary intermediate waypoints via random shortcutting.
    
    Args:
        path: List of (x, y) waypoints
        planner: Planner with check_edge() method
        max_iterations: Number of shortcut attempts
    
    Returns:
        Shortened path (typically 50-80% fewer waypoints)
    """
    if len(path) < 3:
        return path
    
    shortened = list(path)
    
    for _ in range(max_iterations):
        if len(shortened) < 3:
            break
        
        # Pick two random waypoints
        i = random.randint(0, len(shortened) - 3)
        j = random.randint(i + 2, len(shortened) - 1)
        
        # Can we connect them directly?
        if planner.check_edge(shortened[i], shortened[j]):
            # Remove all intermediate waypoints
            shortened = shortened[:i+1] + shortened[j:]
    
    reduction = (1 - len(shortened) / len(path)) * 100
    print(f"  Path shortcut: {len(path)} → {len(shortened)} waypoints ({reduction:.1f}% reduction)")
    
    return shortened


def smooth_path(path: List[Tuple], num_points: int = 100) -> List[Tuple]:
    """
    Smooth 2D path using cubic spline interpolation.
    
    Converts sharp corners into smooth curves.
    
    Args:
        path: List of (x, y) waypoints
        num_points: Number of points in smooth path
    
    Returns:
        Smooth path as list of (x, y) tuples
    """
    from scipy.interpolate import CubicSpline
    
    if len(path) < 4:
        print(f"  Path too short for smoothing ({len(path)} points), using as-is")
        return path
    
    path_array = np.array(path)
    
    # Parameterize by cumulative distance
    distances = np.cumsum([0] + [
        np.linalg.norm(path_array[i+1] - path_array[i])
        for i in range(len(path_array) - 1)
    ])
    
    # Create cubic splines for x and y
    cs_x = CubicSpline(distances, path_array[:, 0])
    cs_y = CubicSpline(distances, path_array[:, 1])
    
    # Interpolate at uniform spacing
    s_smooth = np.linspace(0, distances[-1], num_points)
    x_smooth = cs_x(s_smooth)
    y_smooth = cs_y(s_smooth)
    
    smooth_path_array = np.column_stack([x_smooth, y_smooth])
    
    # Convert back to list of tuples
    smooth_path_list = [(x, y) for x, y in smooth_path_array]
    
    print(f"  Path smoothed: {len(path)} → {num_points} interpolated points")
    
    return smooth_path_list