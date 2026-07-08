import os
import time
import logging
import numpy as np
import pandas as pd

from data_io import load_fcs, save_results, save_fluorescence_results, discover_fluorescence_channels
from core import (run_optuna_search, identify_live_cluster, apply_singlet_gate, analyze_all_fluorescence, analyze_channel_pairs, compute_control_thresholds, compute_group_comparison, _gate_live_cells)
from config import get_channel_patterns
from visualization import (plot_optuna_diagnostics, plot_gating_result, plot_singlet_gate, plot_fluorescence_panel, plot_fluorescence_heatmap, plot_quadrant_gate, plot_control_thresholds, plot_control_overlay, plot_threshold_sensitivity, plot_group_comparison)
from control_manager import (resolve_channel_controls, compute_per_channel_thresholds, compute_per_channel_comparisons)

logger = logging.getLogger('FACS.pipeline')

def _match_paired_files(exp_files, ctrl_files):
    ctrl_map = {}
    for cf in ctrl_files:
        base = os.path.splitext(cf)[0]
        ctrl_map[base] = cf

    pairs = []
    for ef in exp_files:
        base = os.path.splitext(ef)[0]
        if base in ctrl_map:
            pairs.append((ef, ctrl_map[base]))
        else:
            pairs.append((ef, None))
    return pairs

def _load_and_gate_control(ctrl_path, best_params, channels, cfg, fsc_w_col=None):
    fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)
    try:
        df_ctrl, ch_ctrl, _, fsc_w_col_ctrl, _ = load_fcs(ctrl_path, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
        if ch_ctrl != channels:
            return None
        w_col = fsc_w_col or fsc_w_col_ctrl
        df_live, _, _ = _gate_live_cells(df_ctrl, best_params, channels, cfg, fsc_w_col=w_col)
        return df_live
    except Exception as e:
        logger.warning(f" ⚠️ 对照文件读取失败: {e}")
        return None

def process_single_file(filepath, best_params, channels, output_dir, cfg, fsc_h_col_from_ref=None, fluor_channels=None, control_thresholds=None, df_control_live=None):
    """处理单个 FCS 文件"""
    filename = os.path.basename(filepath)
    try:
        fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)
        # ★ 接收新增的 channel_meta
        df, ch, fsc_h_col, fsc_w_col, channel_meta = load_fcs(filepath, fsc_p, ssc_p, fsc_h_p, fsc_w_p)

        if ch != channels:
            logger.warning(f"[{filename}] 通道不一致，跳过")
            return None

        if fsc_h_col_from_ref and not fsc_h_col:
            fsc_h_col = fsc_h_col_from_ref

        base_name = os.path.splitext(filename)[0]
        total_events = len(df)
        singlet_events = total_events
        singlet_pct = 100.0

        # ====== Step A: 单细胞门 ======
        if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df.columns:
            (df_singlet, is_singlet, ratio, median_ratio, lower, upper, sg_cofactor,
             is_singlet_aw, w_median_ratio, w_lower_bound, w_upper_bound) = \
                apply_singlet_gate(df, ch[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)
            singlet_events = len(df_singlet)
            singlet_pct = singlet_events / total_events * 100
            sg_img_path = os.path.join(output_dir, f"singlet_gate_{base_name}.png")
            plot_singlet_gate(df, ch[0], fsc_h_col, is_singlet, ratio, median_ratio,
                              lower, upper, sg_cofactor, sg_img_path,
                              fsc_w_col=fsc_w_col, is_singlet_aw=is_singlet_aw,
                              w_median_ratio=w_median_ratio, w_lower_bound=w_lower_bound,
                              w_upper_bound=w_upper_bound)
            df_for_gating = df_singlet
        else:
            if cfg['singlet_gate']['enabled'] and not fsc_h_col:
                logger.warning(f"[{filename}] 未检测到 FSC-H 通道，跳过单细胞门")
            df_for_gating = df

        # ====== Step B: 活细胞门 ======
        df_result, live_id, _ = identify_live_cluster(df_for_gating, best_params, ch, cfg)
        live_pct = df_result['Is_Live'].mean() * 100
        live_count = int(df_result['Is_Live'].sum())
        gate_img_path = os.path.join(output_dir, f"gating_result_{base_name}.png")
        plot_gating_result(df_for_gating, df_result, best_params, ch, live_id, gate_img_path)

        live_of_total_pct = live_count / total_events * 100

        # ====== Step C: 1D 荧光通道分析 ======
        fluor_detail_rows = []
        fluor_matrix_row = None
        fluor_results_1d = {}

        if cfg.get('fluorescence', {}).get('enabled', False) and fluor_channels:
            df_live = df_result[df_result['Is_Live']].copy()
            logger.info(f"🔬 [{filename}] 1D荧光分析 ({len(fluor_channels)} 通道, {len(df_live)} 活细胞)...")

            # ★ 传入对照阈值 (如果有)
            fluor_results_1d, detail_rows = analyze_all_fluorescence(
                df_live, fluor_channels, cfg, control_thresholds=control_thresholds)

            for row in detail_rows:
                row['File'] = filename
            fluor_detail_rows = detail_rows

            panel_path = os.path.join(output_dir, f"fluorescence_panel_{base_name}.png")
            plot_fluorescence_panel(df_live, fluor_channels, fluor_results_1d, cfg, panel_path)

            # ★ 对照叠加图 (Step 8 新增)
            if df_control_live is not None and control_thresholds:
                overlay_path = os.path.join(output_dir, f"control_overlay_{base_name}.png")
                plot_control_overlay(df_control_live, df_live, fluor_channels, control_thresholds, cfg, overlay_path)

            marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
            row_data = {'File': filename}
            for channel in fluor_channels:
                display_name = marker_map.get(channel, channel)
                pct = fluor_results_1d[channel].get('pct_positive', np.nan)
                row_data[display_name] = pct
            fluor_matrix_row = row_data

        # ====== Step D: 2D 象限门 ======
        pair_detail_rows = []
        channel_pairs_cfg = cfg.get('channel_pairs', {})

        if channel_pairs_cfg.get('pairs') and fluor_results_1d:
            df_live = df_result[df_result['Is_Live']].copy()
            logger.info(f"🔲 [{filename}] 2D象限门分析 ({len(channel_pairs_cfg['pairs'])} 个配对)...")

            pair_results = analyze_channel_pairs(df_live, channel_pairs_cfg, fluor_results_1d, cfg)
            for pair_res in pair_results:
                pair_res_with_file = {'File': filename}
                pair_res_with_file.update(pair_res)
                pair_detail_rows.append(pair_res_with_file)

                ch1, ch2 = pair_res['Channel_1'], pair_res['Channel_2']
                m1, m2 = pair_res['Marker_1'], pair_res['Marker_2']
                quad_img_path = os.path.join(output_dir, f"quadrant_{m1}_vs_{m2}_{base_name}.png")
                plot_quadrant_gate(df_live, ch1, ch2, pair_res, cfg, quad_img_path)

        # ====== Step E: 组间比较分析 ======
        comparison_rows = []
        sensitivity_data_all = {}

        if df_control_live is not None and fluor_channels:
            df_live = df_result[df_result['Is_Live']].copy()
            fluor_cfg = cfg.get('fluorescence', {})
            cofactor = fluor_cfg.get('cofactor', 150)
            marker_map = fluor_cfg.get('marker_map', {})

            logger.info(f"📊 [{filename}] 组间比较分析...")

            for channel in fluor_channels:
                marker = marker_map.get(channel, channel)

                ctrl_raw = df_control_live[channel].replace([np.inf, -np.inf], np.nan).dropna()
                exp_raw = df_live[channel].replace([np.inf, -np.inf], np.nan).dropna()

                if len(ctrl_raw) < 10 or len(exp_raw) < 10:
                    continue

                ctrl_vals = np.arcsinh(ctrl_raw / cofactor).values
                exp_vals = np.arcsinh(exp_raw / cofactor).values

                comparison, thresholds, sensitivity = compute_group_comparison(
                    ctrl_vals, exp_vals, cfg, channel, marker)

                comparison['File'] = filename
                comparison_rows.append(comparison)

                if sensitivity:
                    sensitivity_data_all[channel] = sensitivity

            if comparison_rows:
                comp_img_path = os.path.join(output_dir, f"group_comparison_{base_name}.png")
                plot_group_comparison(df_control_live, df_live, fluor_channels, comparison_rows, cfg, comp_img_path)

            if sensitivity_data_all:
                sens_img_path = os.path.join(output_dir, f"threshold_sensitivity_{base_name}.png")
                plot_threshold_sensitivity(sensitivity_data_all, cfg, sens_img_path)

        return {
            'gating_row': {
                'File': filename,
                'Total_Events': total_events,
                'Singlet_Events': singlet_events,
                'Singlet_Pct': round(singlet_pct, 2),
                'Live_Events': live_count,
                'Live_Pct_of_Singlets': round(live_pct, 2),
                'Live_Pct_of_Total': round(live_of_total_pct, 2)
            },
            'fluor_detail_rows': fluor_detail_rows,
            'fluor_matrix_row': fluor_matrix_row,
            'pair_detail_rows': pair_detail_rows,
            'comparison_rows': comparison_rows,
            'sensitivity_data': sensitivity_data_all,
        }

    except Exception as e:
        logger.error(f"❌ [{filename}] 处理失败: {e}", exc_info=True)
        return {
            'gating_row': {
                'File': filename,
                'Total_Events': '-',
                'Singlet_Events': '-',
                'Singlet_Pct': '-',
                'Live_Events': '-',
                'Live_Pct_of_Singlets': '-',
                'Live_Pct_of_Total': '-',
                'Error': str(e)
            },
            'fluor_detail_rows': [],
            'fluor_matrix_row': None,
            'pair_detail_rows': [],
            'comparison_rows': [],
            'sensitivity_data': {},
        }

def run_batch(fcs_dir, output_dir, cfg):
    os.makedirs(output_dir, exist_ok=True)
    fcs_files = sorted([f for f in os.listdir(fcs_dir) if f.lower().endswith('.fcs')])

    if not fcs_files:
        logger.warning(f"⚠️ 文件夹 {fcs_dir} 中未找到 .fcs 文件！")
        return

    logger.info(f"📂 找到 {len(fcs_files)} 个 FCS 文件")

    # 1. 读取参考文件寻优
    first_path = os.path.join(fcs_dir, fcs_files[0])
    logger.info(f"🔬 使用 [{fcs_files[0]}] 进行参数寻优...")
    fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)
    try:
        df_first, channels, fsc_h_col, fsc_w_col, channel_meta = load_fcs(first_path, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
    except Exception as e:
        logger.error(f"❌ 参考文件读取失败: {e}")
        return

    # 发现荧光通道
    fluor_channels = []
    if cfg.get('fluorescence', {}).get('enabled', False):
        fluor_channels = discover_fluorescence_channels(df_first, channels, fsc_h_col, fsc_w_col, channel_meta, cfg)
        logger.info(f"🌈 发现 {len(fluor_channels)} 个荧光通道")

    # 寻优
    if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df_first.columns:
        df_first_singlet = apply_singlet_gate(df_first, channels[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)[0]
    else:
        df_first_singlet = df_first

    study = run_optuna_search(df_first_singlet, channels, cfg)
    best_params = study.best_params

    logger.info("=" * 50)
    logger.info("🎯 寻优完成！最佳参数：")
    for k, v in best_params.items():
        logger.info(f" ➡️ {k}: {v:.4f}" if isinstance(v, float) else f" ➡️ {k}: {v}")
    logger.info("=" * 50)

    plot_optuna_diagnostics(study, os.path.join(output_dir, "optuna_diagnostics.png"))

    # ★★★ 对照样本处理（多对照组 + 按通道解析）★★★
    control_thresholds = None
    channel_control_map = {}
    control_data_cache = {}

    control_cfg = cfg.get('control', {})
    if control_cfg.get('enabled', False) and fluor_channels:
        groups = control_cfg.get('groups', [])
        if groups:
            logger.info("=" * 50)
            logger.info(f"🧪 开始处理对照样本 ({len(groups)} 个对照组)...")
            logger.info("=" * 50)

            for gi, g in enumerate(groups):
                gtype = g.get('type', 'unstained')
                gname = g.get('name', gtype)
                gpath = g.get('path', g.get('folder', ''))
                gchannels = g.get('channels', [])
                applies_all = g.get('applies_to_all', False)
                ch_desc = "所有通道" if applies_all else f"{len(gchannels)} 个通道"
                logger.info(f" 📋 对照组 [{gi+1}]: {gname} ({gtype}) → {ch_desc} | 路径: {gpath}")

            channel_control_map = resolve_channel_controls(fluor_channels, cfg)

            control_thresholds, control_stats, control_data_cache = \
                compute_per_channel_thresholds(
                    channel_control_map, fluor_channels, cfg,
                    best_params, channels, fsc_w_col)

            if control_stats:
                ctrl_csv_path = os.path.join(output_dir, "control_thresholds.csv")
                pd.DataFrame(control_stats).to_csv(ctrl_csv_path, index=False, encoding='utf-8-sig')
                logger.info(f"💾 对照阈值表已保存: {ctrl_csv_path}")

                ctrl_img_path = os.path.join(output_dir, "control_thresholds_table.png")
                plot_control_thresholds(control_stats, ctrl_img_path)

                n_thresh = len(control_thresholds)
                logger.info(f"📏 共计算 {n_thresh} 个通道的对照阈值")
            else:
                logger.warning("⚠️ 未能计算任何对照阈值，回退到 GMM 自动阈值")
        else:
            logger.warning("⚠️ 已启用对照但未配置对照组 (groups 为空)，回退到 GMM 自动阈值")

    # 批量应用
    logger.info("=" * 60)
    logger.info(f"📋 将最优参数应用到 {len(fcs_files)} 个文件...")
    if control_thresholds:
        logger.info(f"📏 阈值策略: 对照驱动 ({len(control_thresholds)} 通道, 方法: {control_cfg.get('threshold_method', 'fpr')})")
    else:
        logger.info(f"📏 阈值策略: GMM 自动")
    logger.info("=" * 60)

    all_gating_rows = []
    all_fluor_detail = []
    all_fluor_matrix_rows = []
    all_pair_detail = []
    all_comparison_rows = []
    all_sensitivity_data = {}
    success_count = 0

    for i, fcs_file in enumerate(fcs_files, 1):
        filepath = os.path.join(fcs_dir, fcs_file)
        logger.info(f"[{i}/{len(fcs_files)}] 处理: {fcs_file}")

        result = process_single_file(
            filepath, best_params, channels, output_dir, cfg,
            fsc_h_col, fluor_channels,
            control_thresholds=control_thresholds,
            df_control_live=None)

        if result is None:
            continue

        all_gating_rows.append(result['gating_row'])
        all_fluor_detail.extend(result['fluor_detail_rows'])
        if result['fluor_matrix_row']:
            all_fluor_matrix_rows.append(result['fluor_matrix_row'])
        all_pair_detail.extend(result['pair_detail_rows'])

        if channel_control_map and control_data_cache and fluor_channels:
            df_live = None
            try:
                df_tmp, ch_tmp, _, _, _ = load_fcs(filepath, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
                if ch_tmp == channels:
                    if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df_tmp.columns:
                        df_tmp_s = apply_singlet_gate(df_tmp, channels[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)[0]
                    else:
                        df_tmp_s = df_tmp
                    df_result_tmp, _, _ = identify_live_cluster(df_tmp_s, best_params, channels, cfg)
                    df_live = df_result_tmp[df_result_tmp['Is_Live']].copy()
            except Exception:
                pass

            if df_live is not None:
                comp_rows, sens_data = compute_per_channel_comparisons(
                    channel_control_map, df_live, fluor_channels, cfg, control_data_cache)

                for comp in comp_rows:
                    comp['File'] = fcs_file
                all_comparison_rows.extend(comp_rows)

                for ch_key, sd in sens_data.items():
                    if ch_key not in all_sensitivity_data:
                        all_sensitivity_data[ch_key] = []
                    all_sensitivity_data[ch_key].extend(sd)

                if comp_rows:
                    base_name = os.path.splitext(fcs_file)[0]
                    comp_img = os.path.join(output_dir, f"group_comparison_{base_name}.png")
                    plot_group_comparison(None, df_live, fluor_channels, comp_rows, cfg, comp_img,
                                          channel_control_map=channel_control_map,
                                          control_data_cache=control_data_cache)

                if sens_data:
                    base_name = os.path.splitext(fcs_file)[0]
                    sens_img = os.path.join(output_dir, f"threshold_sensitivity_{base_name}.png")
                    plot_threshold_sensitivity(sens_data, cfg, sens_img)

        if not result['gating_row'].get('Error'):
            success_count += 1

    # 保存结果
    df_summary = pd.DataFrame(all_gating_rows)
    save_results(output_dir, df_summary, best_params, study)

    if all_fluor_detail:
        df_fluor_detail = pd.DataFrame(all_fluor_detail)
        df_fluor_matrix = pd.DataFrame(all_fluor_matrix_rows)
        save_fluorescence_results(output_dir, df_fluor_detail, df_fluor_matrix)
        if len(all_fluor_matrix_rows) > 1:
            heatmap_path = os.path.join(output_dir, "fluorescence_heatmap_pct_positive.png")
            plot_fluorescence_heatmap(pd.DataFrame(all_fluor_matrix_rows), heatmap_path)

    if all_pair_detail:
        pair_csv_path = os.path.join(output_dir, "quadrant_gating_summary.csv")
        pd.DataFrame(all_pair_detail).to_csv(pair_csv_path, index=False, encoding='utf-8-sig')
        logger.info(f"💾 象限门汇总表已保存: {pair_csv_path}")

    if all_comparison_rows:
        comp_csv_path = os.path.join(output_dir, "group_comparison.csv")
        df_comparison = pd.DataFrame(all_comparison_rows)
        df_comparison.to_csv(comp_csv_path, index=False, encoding='utf-8-sig')
        logger.info(f"💾 组间比较表已保存: {comp_csv_path}")

    if all_sensitivity_data:
        sens_csv_path = os.path.join(output_dir, "threshold_sensitivity.csv")
        sens_rows = []
        for ch, data_list in all_sensitivity_data.items():
            for row in data_list:
                row_with_ch = {'Channel': ch}
                row_with_ch.update(row)
                sens_rows.append(row_with_ch)
        pd.DataFrame(sens_rows).to_csv(sens_csv_path, index=False, encoding='utf-8-sig')
        logger.info(f"💾 阈值敏感性数据已保存: {sens_csv_path}")

    logger.info("=" * 60)
    logger.info(f"📊 批量处理完成: 成功 {success_count}/{len(fcs_files)}")
    logger.info("=" * 60)
