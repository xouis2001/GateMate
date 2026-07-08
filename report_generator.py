import os
import datetime
import numpy as np
import pandas as pd


def generate_report(results, cfg, output_dir):
    report_path = os.path.join(output_dir, "analysis_report.txt")
    lines = []

    lines.append("=" * 70)
    lines.append("  GateMate 分析报告")
    lines.append("=" * 70)
    lines.append(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    best_params = results.get('best_params', {})
    gating_rows = results.get('gating_rows', [])
    fluor_detail = results.get('fluor_detail', [])
    fluor_matrix = results.get('fluor_matrix', [])
    comparison_rows = results.get('comparison_rows', [])
    sensitivity_data = results.get('sensitivity_data', {})
    fluor_channels = results.get('fluor_channels', [])

    lines.append("-" * 70)
    lines.append("一、分析概要")
    lines.append("-" * 70)
    n_success = len([r for r in gating_rows if 'Error' not in r])
    n_total = len(gating_rows)
    lines.append(f"样本总数: {n_total}")
    lines.append(f"成功处理: {n_success}")
    lines.append(f"分析通道数: {len(fluor_channels)}")
    if fluor_channels:
        lines.append(f"分析通道: {', '.join(fluor_channels)}")
    lines.append(f"Cofactor: {best_params.get('cofactor', 'N/A')}")
    lines.append(f"GMM 分量数: {best_params.get('n_components', 'N/A')}")
    lines.append(f"协方差类型: {best_params.get('covariance_type', 'N/A')}")
    gating_strat = results.get('gating_strategy', 'standard')
    strat_desc = "标准门控 (GMM + 马氏距离)" if gating_strat == 'standard' else "宽松门控 (仅去碎片)"
    lines.append(f"门控策略: {strat_desc}")
    lines.append("")

    lines.append("-" * 70)
    lines.append("二、画门汇总")
    lines.append("-" * 70)
    if gating_rows:
        df_gate = pd.DataFrame(gating_rows)
        lines.append(f"{'样本':<30} {'总事件':>10} {'单细胞':>10} {'活细胞':>10} {'活细胞%':>10}")
        lines.append("-" * 70)
        for _, row in df_gate.iterrows():
            fname = str(row.get('File', ''))[:28]
            total = row.get('Total_Events', 'N/A')
            singlet = row.get('Singlet_Events', 'N/A')
            live = row.get('Live_Events', 'N/A')
            live_pct = row.get('Live_Pct_of_Total', 'N/A')
            if isinstance(live_pct, float):
                live_pct = f"{live_pct:.1f}%"
            lines.append(f"{fname:<30} {str(total):>10} {str(singlet):>10} {str(live):>10} {str(live_pct):>10}")

        if 'Live_Pct_of_Total' in df_gate.columns:
            numeric_cols = df_gate.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                lines.append("")
                lines.append("统计摘要:")
                desc = df_gate[numeric_cols].describe().round(2)
                lines.append(desc.to_string())
    else:
        lines.append("无画门数据")
    lines.append("")

    lines.append("-" * 70)
    lines.append("三、荧光分析结果")
    lines.append("-" * 70)
    if fluor_detail:
        df_fluor = pd.DataFrame(fluor_detail)
        key_cols = [c for c in ['File', 'Channel', 'Marker', 'Gating_Status',
                                 'Pct_Positive', 'Threshold', 'N_Events'] if c in df_fluor.columns]
        if key_cols:
            for _, row in df_fluor[key_cols].iterrows():
                ch = row.get('Channel', '')
                marker = row.get('Marker', ch)
                status = row.get('Gating_Status', '')
                pct = row.get('Pct_Positive', np.nan)
                thresh = row.get('Threshold', np.nan)
                fname = str(row.get('File', ''))[:20]
                pct_str = f"{pct:.1f}%" if isinstance(pct, (int, float)) and not np.isnan(pct) else "N/A"
                thresh_str = f"{thresh:.3f}" if isinstance(thresh, (int, float)) and not np.isnan(thresh) else "N/A"
                lines.append(f"  [{fname}] {marker}: 阳性率={pct_str}, 阈值={thresh_str}, 状态={status}")
    else:
        lines.append("无荧光分析数据")
    lines.append("")

    if fluor_matrix and len(fluor_matrix) > 1:
        lines.append("阳性率矩阵:")
        df_matrix = pd.DataFrame(fluor_matrix)
        lines.append(df_matrix.to_string(index=False))
        lines.append("")

    lines.append("-" * 70)
    lines.append("四、阈值对照比较")
    lines.append("-" * 70)
    if comparison_rows:
        df_comp = pd.DataFrame(comparison_rows)
        for _, row in df_comp.iterrows():
            marker = row.get('Marker', row.get('Channel', ''))
            ctrl_type = row.get('Control_Type', '')
            method = row.get('Primary_Method', '')
            delta = row.get('Delta_Pct_Positive', np.nan)
            mfi_ratio = row.get('MFI_Ratio', np.nan)
            si = row.get('Staining_Index', np.nan)
            cohens_d = row.get('Cohens_d', np.nan)
            ks_p = row.get('KS_pValue', np.nan)

            delta_str = f"{delta:.1f}%" if isinstance(delta, float) and not np.isnan(delta) else "N/A"
            mfi_str = f"{mfi_ratio:.2f}x" if isinstance(mfi_ratio, float) and not np.isnan(mfi_ratio) else "N/A"
            si_str = f"{si:.2f}" if isinstance(si, float) and not np.isnan(si) else "N/A"
            d_str = f"{cohens_d:.2f}" if isinstance(cohens_d, float) and not np.isnan(cohens_d) else "N/A"
            ks_str = f"p<0.001" if isinstance(ks_p, float) and ks_p < 0.001 else (
                f"p={ks_p:.3f}" if isinstance(ks_p, float) and not np.isnan(ks_p) else "N/A")

            lines.append(f"  {marker} (对照: {ctrl_type}, 方法: {method})")
            lines.append(f"    阳性率差: {delta_str} | MFI倍数: {mfi_str} | 染色指数: {si_str}")
            lines.append(f"    Cohen's d: {d_str} | KS检验: {ks_str}")

            if isinstance(delta, float) and not np.isnan(delta):
                if delta > 10:
                    lines.append(f"    → 结论: 实验组阳性率显著高于对照组")
                elif delta > 0:
                    lines.append(f"    → 结论: 实验组阳性率略高于对照组，建议结合其他指标判断")
                else:
                    lines.append(f"    → 结论: 实验组与对照组阳性率无显著差异")
    else:
        lines.append("未启用阈值对照或无比较结果")
    lines.append("")

    treatment_comparison_rows = results.get('treatment_comparison_rows', [])
    comparison_mode = results.get('comparison_mode', 'none')
    block_assignments = results.get('block_assignments', {})

    lines.append("-" * 70)
    lines.append("五、区块内组间比较")
    lines.append("-" * 70)
    mode_labels = {
        'qc_gating': '基于质控对照画门',
        'bio_only': '仅区块内组间比较',
        'both': '两者都做',
    }
    lines.append(f"比较方式: {mode_labels.get(comparison_mode, comparison_mode)}")
    if block_assignments:
        for bn, files in block_assignments.items():
            lines.append(f"区块 [{bn}]: {', '.join(files)}")
    lines.append("")

    if treatment_comparison_rows:
        current_block = None
        for row in treatment_comparison_rows:
            block_name = row.get('Block', '')
            ga = row.get('Group_A', '')
            gb = row.get('Group_B', '')
            marker = row.get('Marker', row.get('Channel', ''))
            delta = row.get('Delta_Pct_Positive', np.nan)
            mfi_a = row.get('MFI_A', np.nan)
            mfi_b = row.get('MFI_B', np.nan)
            mfi_ratio = row.get('MFI_Ratio', np.nan)
            si = row.get('Staining_Index', np.nan)
            cohens_d = row.get('Cohens_d', np.nan)
            ks_p = row.get('KS_pValue', np.nan)

            if block_name != current_block:
                current_block = block_name
                lines.append(f"  ── 区块: {block_name} ──")

            mfi_a_str = f"{mfi_a:.3f}" if isinstance(mfi_a, float) and not np.isnan(mfi_a) else "N/A"
            mfi_b_str = f"{mfi_b:.3f}" if isinstance(mfi_b, float) and not np.isnan(mfi_b) else "N/A"
            mfi_str = f"{mfi_ratio:.2f}x" if isinstance(mfi_ratio, float) and not np.isnan(mfi_ratio) else "N/A"
            si_str = f"{si:.2f}" if isinstance(si, float) and not np.isnan(si) else "N/A"
            d_str = f"{cohens_d:.2f}" if isinstance(cohens_d, float) and not np.isnan(cohens_d) else "N/A"
            ks_str = f"p<0.001" if isinstance(ks_p, float) and ks_p < 0.001 else (
                f"p={ks_p:.3f}" if isinstance(ks_p, float) and not np.isnan(ks_p) else "N/A")

            lines.append(f"    {marker} ({ga} vs {gb})")
            if isinstance(delta, float) and not np.isnan(delta):
                delta_str = f"{delta:.1f}%"
                pct_a = row.get('Pct_Positive_A', np.nan)
                pct_b = row.get('Pct_Positive_B', np.nan)
                pct_a_str = f"{pct_a:.1f}%" if isinstance(pct_a, float) and not np.isnan(pct_a) else "N/A"
                pct_b_str = f"{pct_b:.1f}%" if isinstance(pct_b, float) and not np.isnan(pct_b) else "N/A"
                lines.append(f"      阳性率: {ga}={pct_a_str}, {gb}={pct_b_str} (Δ={delta_str})")
            lines.append(f"      MFI: {ga}={mfi_a_str}, {gb}={mfi_b_str} (倍数={mfi_str})")
            lines.append(f"      染色指数: {si_str} | Cohen's d: {d_str} | KS检验: {ks_str}")

            if isinstance(delta, float) and not np.isnan(delta):
                if delta > 10:
                    lines.append(f"      → 结论: {gb}阳性率显著高于{ga}")
                elif delta > 0:
                    lines.append(f"      → 结论: {gb}阳性率略高于{ga}，建议结合其他指标判断")
                elif delta < -10:
                    lines.append(f"      → 结论: {gb}阳性率显著低于{ga}")
                elif delta < 0:
                    lines.append(f"      → 结论: {gb}阳性率略低于{ga}，建议结合其他指标判断")
                else:
                    lines.append(f"      → 结论: {ga}与{gb}阳性率无差异")
            elif isinstance(mfi_ratio, float) and not np.isnan(mfi_ratio):
                if mfi_ratio > 2:
                    lines.append(f"      → 结论: {gb} MFI显著高于{ga}")
                elif mfi_ratio > 1:
                    lines.append(f"      → 结论: {gb} MFI略高于{ga}")
                else:
                    lines.append(f"      → 结论: {ga}与{gb} MFI无显著差异")
    else:
        if comparison_mode == 'none':
            lines.append("未配置组间比较")
        else:
            lines.append("区块内组间比较无结果（可能区块内不足 2 个样品或数据不足）")
    lines.append("")

    lines.append("-" * 70)
    lines.append("六、阈值敏感性分析")
    lines.append("-" * 70)
    if sensitivity_data:
        for ch, data_list in sensitivity_data.items():
            lines.append(f"  通道: {ch}")
            if data_list:
                pct_values = [d.get('Pct_Positive', np.nan) for d in data_list]
                valid_pcts = [p for p in pct_values if isinstance(p, (int, float)) and not np.isnan(p)]
                if valid_pcts:
                    lines.append(f"    阳性率范围: {min(valid_pcts):.1f}% ~ {max(valid_pcts):.1f}%")
                    lines.append(f"    阳性率波动: {max(valid_pcts) - min(valid_pcts):.1f}%")
                    if max(valid_pcts) - min(valid_pcts) > 20:
                        lines.append(f"    → 阈值选择对结果影响较大，建议谨慎选择阈值方法")
                    else:
                        lines.append(f"    → 阈值选择对结果影响较小，结果较为稳健")
    else:
        lines.append("未启用敏感性扫描或无数据")
    lines.append("")

    lines.append("=" * 70)
    lines.append("报告结束")
    lines.append("=" * 70)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return report_path
