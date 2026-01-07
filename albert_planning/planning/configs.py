"""
Pre-configured scenarios for common use cases.
Load with: python main.py --config fast_test
"""

CONFIGS = {
    # Basic configurations
    'default': {
        'description': 'Default settings - PLANNER mode for both base and arm',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'base_horizon': 80,
        'arm_horizon': 20,
        'base_wx': 50.0,
        'base_wu': 2.0,
        'arm_wq': 50.0,
        'arm_wv': 5.0,
        'arm_wa': 0.5,
    },
    
    'fast_test': {
        'description': 'Quick testing - reduced horizons and steps',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'base_horizon': 15,
        'arm_horizon': 15,
        'base_max_steps': 400,
        'arm_max_steps': 150,
        'base_wx': 40.0,
        'base_wu': 15.0,
        'arm_wq': 40.0,
        'arm_wv': 4.0,
        'arm_wa': 0.3,
    },
    
    # Base TRACKER configurations
    'tracker_prm': {
        'description': 'Base uses PRM + MPC tracking, Arm uses direct planning',
        'base_mode': 'tracker',
        'base_global_planner': 'prm',
        'prm_samples': 1000,
        'prm_k_neighbors': 10,
        'arm_mode': 'planner',
        'base_horizon': 25,
        'arm_horizon': 20,
        'base_wx': 70.0,
        'base_wu': 25.0,
    },
    
    'tracker_rrt': {
        'description': 'Base uses RRT + MPC tracking',
        'base_mode': 'tracker',
        'base_global_planner': 'rrt',
        'rrt_max_iter': 3000,
        'arm_mode': 'planner',
        'base_horizon': 25,
        'arm_horizon': 20,
        'base_wx': 60.0,
        'base_wu': 20.0,
    },
    
    'tracker_rrt_star': {
        'description': 'Base uses RRT* + MPC tracking (optimal)',
        'base_mode': 'tracker',
        'base_global_planner': 'rrt*',
        'rrt_max_iter': 5000,
        'arm_mode': 'planner',
        'base_horizon': 30,
        'arm_horizon': 25,
        'base_wx': 80.0,
        'base_wu': 30.0,
    },
    
    # Arm TRACKER configurations
    'arm_tracker_prm': {
        'description': 'Arm uses PRM + MPC tracking in joint space',
        'base_mode': 'planner',
        'arm_mode': 'tracker',
        'arm_global_planner': 'prm',
        'arm_prm_samples': 500,
        'arm_prm_k_neighbors': 10,
        'base_horizon': 20,
        'arm_horizon': 25,
        'arm_wq': 70.0,
        'arm_wv': 8.0,
        'arm_wa': 0.8,
    },
    
    'arm_tracker_rrt': {
        'description': 'Arm uses RRT + MPC tracking in joint space',
        'base_mode': 'planner',
        'arm_mode': 'tracker',
        'arm_global_planner': 'rrt',
        'arm_rrt_max_iter': 2000,
        'base_horizon': 20,
        'arm_horizon': 25,
        'arm_wq': 60.0,
        'arm_wv': 7.0,
        'arm_wa': 0.7,
    },
    
    # Both TRACKER configurations
    'both_tracker_prm': {
        'description': 'Both base and arm use PRM + MPC tracking',
        'base_mode': 'tracker',
        'base_global_planner': 'prm',
        'prm_samples': 100,
        'prm_k_neighbors': 10,
        'arm_mode': 'tracker',
        'arm_global_planner': 'prm',
        'arm_prm_samples': 500,
        'arm_prm_k_neighbors': 10,
        'base_horizon': 25,
        'arm_horizon': 25,
        'base_wx': 70.0,
        'base_wu': 5.0,
        'arm_wq': 70.0,
        'arm_wv': 8.0,
        'arm_wa': 0.8,
    },
    
    'both_tracker_mixed': {
        'description': 'Base uses RRT*, Arm uses PRM (mixed planners)',
        'base_mode': 'tracker',
        'base_global_planner': 'rrt*',
        'rrt_max_iter': 5000,
        'arm_mode': 'tracker',
        'arm_global_planner': 'prm',
        'arm_prm_samples': 600,
        'arm_prm_k_neighbors': 12,
        'base_horizon': 30,
        'arm_horizon': 28,
        'base_wx': 80.0,
        'base_wu': 30.0,
        'arm_wq': 80.0,
        'arm_wv': 9.0,
        'arm_wa': 0.9,
    },
    
    # Motion style configurations
    'aggressive': {
        'description': 'Fast, aggressive motion - low input weights',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'base_horizon': 15,
        'arm_horizon': 15,
        'base_wx': 30.0,
        'base_wu': 5.0,
        'arm_wq': 30.0,
        'arm_wv': 2.0,
        'arm_wa': 0.1,
        'base_max_iter': 20,
        'arm_max_iter': 30,
    },
    
    'precise': {
        'description': 'Slow, precise motion - high tracking weights',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'base_horizon': 30,
        'arm_horizon': 30,
        'base_wx': 100.0,
        'base_wu': 50.0,
        'arm_wq': 100.0,
        'arm_wv': 10.0,
        'arm_wa': 2.0,
        'base_max_iter': 50,
        'arm_max_iter': 70,
    },
    
    'smooth': {
        'description': 'Very smooth motion - high regularization',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'base_horizon': 25,
        'arm_horizon': 25,
        'base_wx': 60.0,
        'base_wu': 40.0,
        'arm_wq': 60.0,
        'arm_wv': 8.0,
        'arm_wa': 1.5,
    },
    
    # Obstacle scenarios
    'obstacles_simple': {
        'description': 'Simple obstacle avoidance with PLANNER',
        'base_mode': 'planner',
        'arm_mode': 'planner',
        'obstacles': '1.5,1.0',
        'base_horizon': 25,
        'base_wx': 60.0,
        'base_wu': 20.0,
    },
    
    'obstacles_complex': {
        'description': 'Complex obstacles with RRT* tracking',
        'base_mode': 'tracker',
        'base_global_planner': 'rrt*',
        'rrt_max_iter': 5000,
        'obstacles': '1.0,0.5;2.0,1.0;-0.5,1.5;3.0,0.0',
        'base_horizon': 35,
        'arm_mode': 'planner',
        'base_wx': 90.0,
        'base_wu': 35.0,
    },
    
    # Research/production configurations
    'production': {
        'description': 'Production quality - balanced performance',
        'base_mode': 'tracker',
        'base_global_planner': 'prm',
        'prm_samples': 1500,
        'prm_k_neighbors': 12,
        'arm_mode': 'planner',
        'base_horizon': 30,
        'arm_horizon': 25,
        'base_wx': 70.0,
        'base_wu': 25.0,
        'arm_wq': 80.0,
        'arm_wv': 8.0,
        'arm_wa': 0.8,
        'base_max_iter': 40,
        'arm_max_iter': 60,
    },
    
    'research_optimal': {
        'description': 'Research quality - optimal paths, high fidelity',
        'base_mode': 'tracker',
        'base_global_planner': 'rrt*',
        'rrt_max_iter': 7000,
        'arm_mode': 'planner',
        'base_horizon': 40,
        'arm_horizon': 35,
        'base_wx': 100.0,
        'base_wu': 40.0,
        'arm_wq': 100.0,
        'arm_wv': 10.0,
        'arm_wa': 1.0,
        'base_max_iter': 60,
        'arm_max_iter': 80,
    },
    
    # Comparison presets (for benchmarking)
    'compare_prm_vs_rrt': {
        'description': 'Benchmark PRM vs RRT (use with different --base_global_planner)',
        'base_mode': 'tracker',
        'base_global_planner': 'prm',  # Change to 'rrt' or 'rrt*' for comparison
        'prm_samples': 1000,
        'rrt_max_iter': 3000,
        'base_horizon': 25,
        'arm_mode': 'planner',
    },
    
    'compare_planner_vs_tracker': {
        'description': 'Benchmark PLANNER vs TRACKER modes',
        'base_mode': 'planner',  # Change to 'tracker' for comparison
        'base_global_planner': 'prm',
        'prm_samples': 1000,
        'base_horizon': 25,
        'arm_mode': 'planner',
    },
}


def get_config(name):
    """
    Get configuration by name.
    
    Args:
        name: Configuration name (e.g., 'fast_test', 'production')
    
    Returns:
        dict: Configuration parameters
    
    Raises:
        KeyError: If configuration not found
    """
    if name not in CONFIGS:
        available = ', '.join(CONFIGS.keys())
        raise KeyError(f"Unknown config '{name}'. Available: {available}")
    
    return CONFIGS[name].copy()


def list_configs():
    """Print all available configurations."""
    print("\n" + "="*70)
    print("AVAILABLE CONFIGURATIONS")
    print("="*70)
    
    for name, config in CONFIGS.items():
        print(f"\n{name}:")
        print(f"  {config['description']}")
        print(f"  Mode: base={config.get('base_mode', 'N/A')}, arm={config.get('arm_mode', 'N/A')}")
        if config.get('base_mode') == 'tracker':
            print(f"  Global planner: {config.get('base_global_planner', 'N/A')}")
    
    print("\n" + "="*70)
    print("Usage: python main.py --config <name> [additional args]")
    print("Example: python main.py --config production --target_x 3.0")
    print("="*70 + "\n")


# Export for easy import
__all__ = ['CONFIGS', 'get_config', 'list_configs']
