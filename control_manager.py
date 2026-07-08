import os
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONTROL_TYPE_LABELS = {
    'unstained': '双阴 (Unstained)',
    'single_stained': '单阳 (Single-Stained)',
    'fmo': 'FMO',
    'isotype': '同型 (Isotype)',
}

CONTROL_TYPE_DESCRIPTIONS = {
    'unstained': '未染色对照，适用于所有通道的基线阈值',
    'single_stained': '单色阳性对照，为特定通道提供最准确的阈值',
    'fmo': '荧光减一对照，为特定通道提供最精确的画门参考',
    'isotype': '同型对照，评估非特异性结合',
}


def resolve_channel_controls(fluor_channels, cfg):
    control_cfg = cfg.get('control', {})
    groups = control_cfg.get('groups', [])
    priority = control_cfg.get('priority', ['fmo', 'single_stained', 'unstained', 'isotype'])

    channel_control_map = {}
    for channel in fluor_channels:
        channel_control_map[channel] = None

    for ctrl_type in priority:
        for group in groups:
            group_type = group.get('type', '')
            if group_type != ctrl_type:
                continue

            group_channels = group.get('channels', [])
            applies_to_all = group.get('applies_to_all', False)

            for channel in fluor_channels:
                if channel_control_map[channel] is not None:
                    continue

                if applies_to_all or channel in group_channels:
                    channel_control_map[channel] = {
                        'type': group_type,
                        'path': group.get('path', group.get('folder', '')),
                        'name': group.get('name', CONTROL_TYPE_LABELS.get(group_type, group_type)),
                        'group_index': groups.index(group),
                    }

    unresolved = [ch for ch, v in channel_control_map.items() if v is None]
    if unresolved:
        marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
        unresolved_names = [marker_map.get(ch, ch) for ch in unresolved]
        logger.warning(f"⚠️ 以下通道未匹配到对照组，将回退到 GMM 自动阈值: {unresolved_names}")

    resolved = {ch: v for ch, v in channel_control_map.items() if v is not None}
    if resolved:
        logger.info(f"📋 对照解析完成: {len(resolved)}/{len(fluor_channels)} 个通道已匹配对照组")
        for ch, info in resolved.items():
            marker = cfg.get('fluorescence', {}).get('marker_map', {}).get(ch, ch)
            logger.info(f"  ✅ {marker} → {info['name']} ({info['type']})")

    return channel_control_map


def load_control_data(ctrl_info, best_params, channels, cfg, fsc_w_col=None):
    from data_io import load_fcs
    from core import _gate_live_cells
    from config import get_channel_patterns

    path = ctrl_info['path']
    if not path or not os.path.exists(path):
        logger.warning(f"⚠️ 对照路径不存在: {path}")
        return None

    fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)

    if os.path.isfile(path) and path.lower().endswith('.fcs'):
        fcs_files = [path]
    elif os.path.isdir(path):
        fcs_files = sorted([
            os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith('.fcs')
        ])
    else:
        logger.warning(f"⚠️ 对照路径无效: {path}")
        return None

    if not fcs_files:
        logger.warning(f"⚠️ 对照路径中未找到 FCS 文件: {path}")
        return None

    dfs = []
    for fcs_path in fcs_files:
        try:
            df_ctrl, ch_ctrl, fsc_h_col, fsc_w_col_ctrl, _ = load_fcs(
                fcs_path, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
            if ch_ctrl == channels:
                dfs.append(df_ctrl)
                logger.info(f"  ✅ 对照文件 [{os.path.basename(fcs_path)}]: {len(df_ctrl)} 事件")
            else:
                logger.warning(f"  ⚠️ 对照文件 [{os.path.basename(fcs_path)}] 通道不匹配，跳过")
        except Exception as e:
            logger.warning(f"  ⚠️ 对照文件 [{os.path.basename(fcs_path)}] 读取失败: {e}")

    if not dfs:
        return None

    df_all = pd.concat(dfs, ignore_index=True)
    w_col = fsc_w_col
    df_live, _, _ = _gate_live_cells(df_all, best_params, channels, cfg, fsc_w_col=w_col)
    logger.info(f"  🧪 对照活细胞: {len(df_live)} 事件 (来自 {len(dfs)} 个文件)")
    return df_live


def compute_per_channel_thresholds(channel_control_map, fluor_channels, cfg,
                                   best_params, channels, fsc_w_col=None):
    from core import compute_control_thresholds, compute_group_comparison

    control_cfg = cfg.get('control', {})
    marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
    cofactor = cfg.get('fluorescence', {}).get('cofactor', 150)

    control_data_cache = {}
    all_thresholds = {}
    all_stats = []
    all_comparisons = []
    all_sensitivity = {}

    for channel in fluor_channels:
        ctrl_info = channel_control_map.get(channel)

        if ctrl_info is None:
            continue

        cache_key = ctrl_info['group_index']
        if cache_key not in control_data_cache:
            df_live = load_control_data(ctrl_info, best_params, channels, cfg, fsc_w_col)
            control_data_cache[cache_key] = df_live

        df_ctrl_live = control_data_cache[cache_key]
        if df_ctrl_live is None:
            continue

        if channel not in df_ctrl_live.columns:
            logger.warning(f"  ⚠️ 对照数据中缺少通道 {channel}")
            continue

        ch_thresholds, ch_stats = compute_control_thresholds(df_ctrl_live, [channel], cfg)
        all_thresholds.update(ch_thresholds)
        for stat in ch_stats:
            stat['Control_Type'] = ctrl_info['type']
            stat['Control_Name'] = ctrl_info['name']
        all_stats.extend(ch_stats)

    return all_thresholds, all_stats, control_data_cache


def compute_per_channel_comparisons(channel_control_map, df_exp_live, fluor_channels,
                                    cfg, control_data_cache):
    from core import compute_group_comparison

    marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
    cofactor = cfg.get('fluorescence', {}).get('cofactor', 150)

    all_comparisons = []
    all_sensitivity = {}

    for channel in fluor_channels:
        ctrl_info = channel_control_map.get(channel)
        if ctrl_info is None:
            continue

        cache_key = ctrl_info['group_index']
        df_ctrl_live = control_data_cache.get(cache_key)
        if df_ctrl_live is None or channel not in df_ctrl_live.columns:
            continue

        marker = marker_map.get(channel, channel)

        ctrl_raw = df_ctrl_live[channel].replace([np.inf, -np.inf], np.nan).dropna()
        exp_raw = df_exp_live[channel].replace([np.inf, -np.inf], np.nan).dropna()

        if len(ctrl_raw) < 10 or len(exp_raw) < 10:
            continue

        ctrl_vals = np.arcsinh(ctrl_raw / cofactor).values
        exp_vals = np.arcsinh(exp_raw / cofactor).values

        comparison, thresholds, sensitivity = compute_group_comparison(
            ctrl_vals, exp_vals, cfg, channel, marker)

        comparison['Control_Type'] = ctrl_info['type']
        comparison['Control_Name'] = ctrl_info['name']
        all_comparisons.append(comparison)

        if sensitivity:
            all_sensitivity[channel] = sensitivity

    return all_comparisons, all_sensitivity
