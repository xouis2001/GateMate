import os
import copy
import platform
import yaml
import matplotlib.pyplot as plt

DEFAULT_CONFIG = {
    'core_settings': {
        'sample_size': 10000,
        'n_trials': 50,
        'mahal_confidence': 0.99,
        'random_seed': 42,
        'imbalance_ratio_threshold': 0.003,
        'imbalance_bic_penalty': 5000,
        'silhouette_sample_cap': 5000,
        'failed_trial_bic': 1e10,
    },
    'singlet_gate': {'enabled': True, 'cofactor': 150, 'n_mad': 3.0},
    'channel_patterns': {
        # ★ 新增 CytoFLEX 兼容: FSC-Width, FSC-H 在 FSC-A 前面等
        'fsc': ['FSC-A', 'FSC-H', 'FSC-W', 'fsc-a', 'FS-A', 'FS-H', 'FSC-Area', 'FS0-A'],
        'ssc': ['SSC-A', 'SSC-H', 'SSC-W', 'ssc-a', 'SS-A', 'SS-H', 'SSC-Area', 'SS0-A'],
        'fsc_h': ['FSC-H', 'FSC-HLin', 'FSC-Hlog', 'fsc-h', 'FS-H', 'FSC-Height', 'FS0-H'],
        'fsc_w': ['FSC-W', 'FSC-WLin', 'FSC-Wlog', 'fsc-w', 'FS-W', 'FSC-Width', 'FS0-W']  # ★ CytoFLEX 用 FSC-Width
    },
    'optuna_ranges': {
        'cofactor_min': 5.0,
        'cofactor_max': 150.0,
        'n_components_min': 2,
        'n_components_max': 4,
        'covariance_types': ['full', 'tied']
    },
    'logging': {'level': 'INFO', 'save_to_file': True, 'log_filename': 'gating_run.log'},
    'fluorescence': {
        'enabled': True,
        'cofactor': 150,
        'channel_suffix': '-A',
        'min_events': 100,
        'separation_threshold': 1.0,
        'marker_map': {}
    },
    'channel_pairs': {'pairs': []},
    'control': {
        'enabled': False,
        'threshold_method': 'fpr',
        'fpr': 0.01,
        'percentile_value': 99,
        'n_sd': 2.576,
        'compute_all_methods': True,
        'sensitivity_scan': True,
        'sensitivity_range': [95, 99.9],
        'sensitivity_steps': 50,
        'priority': ['fmo', 'single_stained', 'unstained', 'isotype'],
        'groups': []
    },
    'gmm': {
        'n_init': 3,
        'max_iter': 200,
        'tol': 1e-3,
    },
    'decision_boundary': {
        'grid_points': 2000,
        'tolerance': 0.1,
    },
    'si_calculation': {
        'min_events': 10,
        'grid_size': 500,
    },
}

CHANNEL_NAME_MAP = {
    'FSC-A': 'Forward Scatter (FSC-A)',
    'FSC-H': 'Forward Scatter Height (FSC-H)',
    'FSC-W': 'Forward Scatter Width (FSC-W)',
    'FSC-Width': 'Forward Scatter Width (FSC-Width)',
    'SSC-A': 'Side Scatter (SSC-A)',
    'SSC-H': 'Side Scatter Height (SSC-H)',
    'SSC-W': 'Side Scatter Width (SSC-W)',
}

def deep_update(default_dict, user_dict):
    result = copy.deepcopy(default_dict)
    for key, value in user_dict.items():
        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result

def load_config(yaml_path=None):
    config = DEFAULT_CONFIG
    if yaml_path and os.path.exists(yaml_path):
        with open(yaml_path, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f)
        if user_config:
            config = deep_update(DEFAULT_CONFIG, user_config)
    else:
        config = copy.deepcopy(DEFAULT_CONFIG)
    return config

def get_channel_patterns(cfg):
    cp = cfg['channel_patterns']
    return cp.get('fsc', []), cp.get('ssc', []), cp.get('fsc_h', []), cp.get('fsc_w', [])

def init_matplotlib_style():
    system = platform.system()
    if system == 'Windows':
        font = 'Segoe UI'
    elif system == 'Darwin':
        font = 'PingFang SC'
    else:
        font = 'DejaVu Sans'
    plt.rcParams['font.family'] = font
    plt.rcParams['font.sans-serif'] = [font]
    plt.rcParams['axes.unicode_minus'] = False
