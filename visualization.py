import math
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
import optuna
import pandas as pd
from core import arcsinh_transform
from config import CHANNEL_NAME_MAP


def _make_original_formatter(cofactor):
    """创建 arcsinh→原始值 的坐标轴 formatter"""
    def formatter(x, pos):
        original = np.sinh(x) * cofactor
        if original >= 10000:
            return f"{original/1000:.0f}K"
        elif original >= 1000:
            return f"{original/1000:.1f}K"
        elif original >= 100:
            return f"{original:.0f}"
        elif original >= 1:
            return f"{original:.1f}"
        else:
            return f"{original:.2f}"
    return formatter


def _arcsinh_to_original(val, cofactor):
    return np.sinh(val) * cofactor


logger = logging.getLogger('FACS.viz')

def plot_optuna_diagnostics(study, save_path):
    try:
        trials = study.trials
        trial_numbers = [t.number for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
        trial_values = [t.value for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not trial_numbers: return

        best_so_far = np.minimum.accumulate(trial_values)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(trial_numbers, trial_values, 'o', alpha=0.3, color='steelblue', label='Each Trial')
        axes[0].plot(trial_numbers, best_so_far, '-', color='red', linewidth=2, label='Best So Far')
        axes[0].set_xlabel('Trial Number'); axes[0].set_ylabel('BIC (lower is better)')
        axes[0].set_title('BIC Optimization History'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

        if len(trial_numbers) > 3:
            importance = optuna.importance.get_param_importances(study)
            axes[1].barh(list(importance.keys()), list(importance.values()), color='coral')
            axes[1].set_xlabel('Importance (F-score)'); axes[1].set_title('Parameter Importance')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"📊 诊断图已保存: {save_path}")
    except Exception as e:
        logger.warning(f"诊断图绘制失败: {e}")

def plot_singlet_gate(df_raw, fsc_col, fsc_h_col, is_singlet, ratio, median_ratio,
                      lower_bound, upper_bound, cofactor, save_path,
                      fsc_w_col=None, is_singlet_aw=None, w_median_ratio=None,
                      w_lower_bound=None, w_upper_bound=None):
    fsc_label = CHANNEL_NAME_MAP.get(fsc_col, fsc_col)
    fsc_h_label = CHANNEL_NAME_MAP.get(fsc_h_col, fsc_h_col)

    has_fsc_w = (fsc_w_col and fsc_w_col in df_raw.columns and is_singlet_aw is not None)

    if has_fsc_w:
        n_plots = 4
        fig, axes = plt.subplots(2, 2, figsize=(16, 13))
        axes = axes.flatten()
    else:
        n_plots = 2
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
        axes = np.array(axes).flatten()

    df_raw_clean = df_raw[[fsc_col, fsc_h_col]].replace([np.inf, -np.inf], np.nan).dropna()
    frac = min(0.5, 8000 / len(df_raw_clean))
    sample_idx = df_raw_clean.sample(frac=frac, random_state=42).index
    sample_raw_ah = df_raw_clean.loc[sample_idx]
    sample_singlet_ah = is_singlet.loc[sample_idx]

    sns.scatterplot(data=sample_raw_ah[~sample_singlet_ah], x=fsc_col, y=fsc_h_col,
                    color='#d62728', alpha=0.2, s=6, ax=axes[0], label='Doublets')
    sns.scatterplot(data=sample_raw_ah[sample_singlet_ah], x=fsc_col, y=fsc_h_col,
                    color='#2ca02c', alpha=0.25, s=6, ax=axes[0], label='Singlets')

    x_line = np.linspace(sample_raw_ah[fsc_col].min(), sample_raw_ah[fsc_col].max(), 100)
    y_line = x_line / median_ratio
    axes[0].plot(x_line, y_line, '--', color='black', linewidth=1.5, alpha=0.7, label=f'Ratio={median_ratio:.2f}')
    axes[0].set_title("FSC-A vs FSC-H", fontsize=13, fontweight='bold')
    axes[0].set_xlabel(fsc_label, fontsize=11)
    axes[0].set_ylabel(fsc_h_label, fontsize=11)
    axes[0].legend(frameon=True, fancybox=True, fontsize=9)

    axes[1].hist(ratio[is_singlet], bins=150, color='#2ca02c', alpha=0.7, label='Singlets', density=True)
    axes[1].hist(ratio[~is_singlet], bins=150, color='#d62728', alpha=0.5, label='Doublets', density=True)
    axes[1].axvline(lower_bound, color='black', linestyle='--', linewidth=1.5)
    axes[1].axvline(upper_bound, color='black', linestyle='--', linewidth=1.5)
    axes[1].axvline(median_ratio, color='blue', linestyle='-', linewidth=1.5, alpha=0.7)
    axes[1].set_title("FSC-A/FSC-H Ratio", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("FSC-A / FSC-H Ratio", fontsize=11)
    axes[1].legend(frameon=True, fancybox=True, fontsize=9)

    if has_fsc_w:
        fsc_w_label = CHANNEL_NAME_MAP.get(fsc_w_col, fsc_w_col)
        df_raw_aw = df_raw[[fsc_col, fsc_w_col]].replace([np.inf, -np.inf], np.nan).dropna()
        sample_raw_aw = df_raw_aw.loc[sample_idx]
        sample_singlet_aw = is_singlet_aw.loc[sample_idx]

        sns.scatterplot(data=sample_raw_aw[~sample_singlet_aw], x=fsc_col, y=fsc_w_col,
                        color='#d62728', alpha=0.2, s=6, ax=axes[2], label='Doublets')
        sns.scatterplot(data=sample_raw_aw[sample_singlet_aw], x=fsc_col, y=fsc_w_col,
                        color='#2ca02c', alpha=0.25, s=6, ax=axes[2], label='Singlets')

        x_line_w = np.linspace(sample_raw_aw[fsc_col].min(), sample_raw_aw[fsc_col].max(), 100)
        y_line_w = x_line_w / w_median_ratio
        axes[2].plot(x_line_w, y_line_w, '--', color='black', linewidth=1.5, alpha=0.7,
                     label=f'Ratio={w_median_ratio:.2f}')
        axes[2].set_title("FSC-A vs FSC-W", fontsize=13, fontweight='bold')
        axes[2].set_xlabel(fsc_label, fontsize=11)
        axes[2].set_ylabel(fsc_w_label, fontsize=11)
        axes[2].legend(frameon=True, fancybox=True, fontsize=9)

        ratio_w = df_raw_aw[fsc_col] / df_raw_aw[fsc_w_col]
        axes[3].hist(ratio_w[is_singlet_aw], bins=150, color='#2ca02c', alpha=0.7, label='Singlets', density=True)
        axes[3].hist(ratio_w[~is_singlet_aw], bins=150, color='#d62728', alpha=0.5, label='Doublets', density=True)
        axes[3].axvline(w_lower_bound, color='black', linestyle='--', linewidth=1.5)
        axes[3].axvline(w_upper_bound, color='black', linestyle='--', linewidth=1.5)
        axes[3].axvline(w_median_ratio, color='blue', linestyle='-', linewidth=1.5, alpha=0.7)
        axes[3].set_title("FSC-A/FSC-W Ratio", fontsize=13, fontweight='bold')
        axes[3].set_xlabel("FSC-A / FSC-W Ratio", fontsize=11)
        axes[3].legend(frameon=True, fancybox=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.debug(f"单细胞门图已保存: {save_path}")

def plot_gating_result(df_raw, df_result, best_params, channels, live_cluster_id, save_path):
    cofactor = best_params['cofactor']
    fsc_col, ssc_col = channels[0], channels[1]
    fsc_label = CHANNEL_NAME_MAP.get(fsc_col, fsc_col)
    ssc_label = CHANNEL_NAME_MAP.get(ssc_col, ssc_col)

    df_plot = df_raw[channels].replace([np.inf, -np.inf], np.nan).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    sns.kdeplot(x=df_plot[fsc_col], y=df_plot[ssc_col], cmap="Blues", fill=True, ax=axes[0], levels=10, thresh=0.05)
    axes[0].set_title("Cell Density (Singlets)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel(fsc_label, fontsize=11)
    axes[0].set_ylabel(ssc_label, fontsize=11)

    frac = min(0.5, 5000 / len(df_plot))
    sample_draw = df_plot.sample(frac=frac, random_state=42)
    sample_draw['Is_Live'] = df_result.loc[sample_draw.index, 'Is_Live']

    sns.scatterplot(data=sample_draw[sample_draw['Is_Live'] == False], x=fsc_col, y=ssc_col,
                    color='#d62728', alpha=0.15, s=8, ax=axes[1], label='Debris/Dead')
    sns.scatterplot(data=sample_draw[sample_draw['Is_Live'] == True], x=fsc_col, y=ssc_col,
                    color='#2ca02c', alpha=0.25, s=8, ax=axes[1], label='Live Cells')

    live_pct = df_result['Is_Live'].mean() * 100
    axes[1].set_title(f"Live Cell Gate ({live_pct:.2f}%)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel(fsc_label, fontsize=11)
    axes[1].set_ylabel(ssc_label, fontsize=11)
    axes[1].legend(frameon=True, fancybox=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.debug(f"画门图已保存: {save_path}")

# ============================================================
# 荧光通道可视化 (Step 6 新增)
# ============================================================

def plot_fluorescence_panel(df_live, fluor_channels, fluor_results, cfg, save_path):
    from scipy.stats import norm

    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})

    n_channels = len(fluor_channels)
    if n_channels == 0:
        return

    n_cols = min(4, n_channels)
    n_rows = math.ceil(n_channels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

    if n_channels == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    orig_fmt = _make_original_formatter(cofactor)

    for i, channel in enumerate(fluor_channels):
        ax = axes[i]
        result = fluor_results.get(channel)
        marker = marker_map.get(channel, channel)

        raw = df_live[channel].replace([np.inf, -np.inf], np.nan).dropna()
        if len(raw) < 10:
            ax.text(0.5, 0.5, f"{marker}\n(Insufficient Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        vals = np.arcsinh(raw / cofactor)

        ax.hist(vals, bins=120, alpha=0.5, color='steelblue', edgecolor='none', label='Events')
        ax.xaxis.set_major_formatter(FuncFormatter(orig_fmt))

        if result and result['n_components'] == 2 and result['gmm'] is not None:
            gmm = result['gmm']
            x_range = np.linspace(vals.min(), vals.max(), 300)

            for comp_idx in range(2):
                mu = gmm.means_[comp_idx, 0]
                sigma = np.sqrt(gmm.covariances_[comp_idx, 0, 0])
                weight = gmm.weights_[comp_idx]
                y = weight * norm.pdf(x_range, mu, sigma)
                bin_width = (vals.max() - vals.min()) / 120
                y_scaled = y * len(vals) * bin_width
                color = '#2ca02c' if comp_idx == 1 else '#1f77b4'
                label = 'Positive' if comp_idx == 1 else 'Negative'
                ax.plot(x_range, y_scaled, '-', color=color, linewidth=1.8, label=label)

            if result['threshold'] is not None:
                ax.axvline(result['threshold'], color='#d62728', linestyle='--', linewidth=1.5,
                           label=f"Threshold")

            pct = result['pct_positive']
            if not np.isnan(pct):
                ax.text(0.95, 0.92, f"%Pos: {pct:.1f}%", transform=ax.transAxes,
                        ha='right', va='top', fontsize=9, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
            ax.legend(fontsize=7, loc='upper left', framealpha=0.7)

        elif result and result['n_components'] == 1:
            status = result.get('gating_status', 'Unimodal')
            ax.text(0.95, 0.92, status, transform=ax.transAxes,
                    ha='right', va='top', fontsize=9, fontstyle='italic',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', alpha=0.8))

        title = f"{marker}" if marker != channel else channel
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel("Intensity", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7)

    for j in range(n_channels, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Fluorescence Channel Analysis (Live Cells)", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.debug(f"荧光面板图已保存: {save_path}")

def plot_fluorescence_heatmap(fluor_matrix_df, save_path):
    if fluor_matrix_df.empty:
        return

    df_plot = fluor_matrix_df.set_index('File')
    n_samples, n_channels = df_plot.shape

    fig_width = max(10, n_channels * 1.5)
    fig_height = max(5, n_samples * 0.8)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    df_display = df_plot.fillna(-1)

    sns.heatmap(df_display, annot=True, fmt='.1f', cmap='RdYlGn_r',
                vmin=0, vmax=100, center=50,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': '% Positive'},
                ax=ax)

    for i in range(n_samples):
        for j in range(n_channels):
            if pd.isna(df_plot.iloc[i, j]):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=True, color='#cccccc', alpha=0.8))

    ax.set_title("Fluorescence %Positive Across Samples", fontsize=14, fontweight='bold')
    ax.set_xlabel("Channel", fontsize=11)
    ax.set_ylabel("Sample", fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 荧光热力图已保存: {save_path}")


def plot_quadrant_gate(df_live, ch1, ch2, pair_result, cfg, save_path):
    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})

    marker1 = pair_result.get('Marker_1', ch1)
    marker2 = pair_result.get('Marker_2', ch2)
    thresh1_arcsinh = pair_result.get('Threshold_1')
    thresh2_arcsinh = pair_result.get('Threshold_2')

    common_idx = df_live[[ch1, ch2]].replace([np.inf, -np.inf], np.nan).dropna().index
    raw1 = df_live.loc[common_idx, ch1].values
    raw2 = df_live.loc[common_idx, ch2].values
    v1 = np.arcsinh(raw1 / cofactor)
    v2 = np.arcsinh(raw2 / cofactor)

    fig, ax = plt.subplots(figsize=(8, 7))

    max_plot = 8000
    if len(common_idx) > max_plot:
        sample_idx = np.random.choice(len(common_idx), max_plot, replace=False)
    else:
        sample_idx = np.arange(len(common_idx))

    try:
        sns.kdeplot(x=v1, y=v2, cmap="Blues", fill=True, alpha=0.4,
                    levels=8, thresh=0.05, ax=ax)
    except Exception as e:
        logger.debug(f"KDE等高线绘制失败（样本可能过少）: {e}")

    ax.scatter(v1[sample_idx], v2[sample_idx], c='steelblue', alpha=0.15, s=4, edgecolors='none')

    orig_fmt = _make_original_formatter(cofactor)
    ax.xaxis.set_major_formatter(FuncFormatter(orig_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(orig_fmt))

    if thresh1_arcsinh is not None:
        ax.axvline(thresh1_arcsinh, color='#d62728', linestyle='--', linewidth=1.5, alpha=0.8)
    if thresh2_arcsinh is not None:
        ax.axhline(thresh2_arcsinh, color='#d62728', linestyle='--', linewidth=1.5, alpha=0.8)

    x_range = v1.max() - v1.min()
    y_range = v2.max() - v2.min()

    if thresh1_arcsinh is not None and thresh2_arcsinh is not None:
        ax.text(thresh1_arcsinh - x_range * 0.02, thresh2_arcsinh - y_range * 0.02,
                f"{pair_result['Pct_Double_Negative']:.1f}%",
                ha='right', va='top', fontsize=11, color='#666666', fontweight='bold')
        ax.text(thresh1_arcsinh + x_range * 0.02, thresh2_arcsinh + y_range * 0.02,
                f"{pair_result['Pct_Double_Positive']:.1f}%",
                ha='left', va='bottom', fontsize=11, color='#d62728', fontweight='bold')
        ax.text(thresh1_arcsinh + x_range * 0.02, thresh2_arcsinh - y_range * 0.02,
                f"{pair_result['Pct_Ch1_Pos_Ch2_Neg']:.1f}%",
                ha='left', va='top', fontsize=10, color='#666666')
        ax.text(thresh1_arcsinh - x_range * 0.02, thresh2_arcsinh + y_range * 0.02,
                f"{pair_result['Pct_Ch1_Neg_Ch2_Pos']:.1f}%",
                ha='right', va='bottom', fontsize=10, color='#666666')

    ax.set_xlabel(f"{marker1} Intensity", fontsize=12)
    ax.set_ylabel(f"{marker2} Intensity", fontsize=12)
    ax.set_title(f"{marker1} vs {marker2}", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# 对照样本可视化 (Step 8 新增)
# ============================================================

def plot_control_thresholds(control_stats, save_path):
    import pandas as pd

    if not control_stats:
        return

    df = pd.DataFrame(control_stats)
    df_valid = df[df['Status'] == 'OK'].copy()

    if df_valid.empty:
        return

    n_channels = len(df_valid)
    fig_height = max(4, n_channels * 0.45 + 1.5)

    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis('off')

    col_labels = ['Channel', 'Marker', 'Method', 'Threshold', 'Mean', 'Std', 'P95', 'P99']
    table_data = []
    for _, row in df_valid.iterrows():
        table_data.append([
            row['Channel'],
            row['Marker'],
            row['Method'],
            f"{row['Threshold']:.3f}",
            f"{row['Mean']:.3f}",
            f"{row['Std']:.3f}",
            f"{row['P95']:.3f}",
            f"{row['P99']:.3f}"
        ])

    table = ax.table(cellText=table_data, colLabels=col_labels,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')

    for i in range(1, len(table_data) + 1):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[i, j].set_facecolor('#D6E4F0')

    ax.set_title("Control-Derived Thresholds", fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 对照阈值表已保存: {save_path}")


def plot_control_overlay(df_control, df_sample, fluor_channels, control_thresholds, cfg, save_path):
    import math
    from scipy.stats import norm

    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})

    if not fluor_channels:
        return

    n_channels = len(fluor_channels)
    n_cols = min(4, n_channels)
    n_rows = math.ceil(n_channels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

    if n_channels == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    orig_fmt = _make_original_formatter(cofactor)

    for i, channel in enumerate(fluor_channels):
        ax = axes[i]
        marker = marker_map.get(channel, channel)

        ctrl_raw = df_control[channel].replace([np.inf, -np.inf], np.nan).dropna()
        samp_raw = df_sample[channel].replace([np.inf, -np.inf], np.nan).dropna()

        if len(ctrl_raw) < 10 or len(samp_raw) < 10:
            ax.text(0.5, 0.5, f"{marker}\n(Insufficient Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        ctrl_vals = np.arcsinh(ctrl_raw / cofactor)
        samp_vals = np.arcsinh(samp_raw / cofactor)

        ax.hist(ctrl_vals, bins=100, alpha=0.5, color='gray',
                edgecolor='none', label='Control (Unstained)')
        ax.hist(samp_vals, bins=100, alpha=0.4, color='steelblue',
                edgecolor='none', label='Sample')
        ax.xaxis.set_major_formatter(FuncFormatter(orig_fmt))

        if channel in control_thresholds:
            ax.axvline(control_thresholds[channel], color='#d62728', linestyle='--', linewidth=2,
                       label='Threshold')

            pct_pos = (samp_vals >= control_thresholds[channel]).mean() * 100
            ax.text(0.95, 0.92, f"%Pos: {pct_pos:.1f}%", transform=ax.transAxes,
                    ha='right', va='top', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

        ax.set_title(marker if marker != channel else channel, fontsize=11, fontweight='bold')
        ax.set_xlabel("Intensity", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.legend(fontsize=7, loc='upper left', framealpha=0.7)
        ax.tick_params(labelsize=7)

    for j in range(n_channels, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Control vs Sample Overlay", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 对照叠加图已保存: {save_path}")


def plot_threshold_sensitivity(sensitivity_data_all, cfg, save_path):
    if not sensitivity_data_all:
        return

    fluor_cfg = cfg.get('fluorescence', {})
    marker_map = fluor_cfg.get('marker_map', {})
    control_cfg = cfg.get('control', {})

    channels = list(sensitivity_data_all.keys())
    n_channels = len(channels)
    if n_channels == 0:
        return

    n_cols = min(3, n_channels)
    n_rows = math.ceil(n_channels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 5 * n_rows))

    if n_channels == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    for i, channel in enumerate(channels):
        ax = axes[i]
        marker = marker_map.get(channel, channel)
        data = sensitivity_data_all[channel]

        if not data:
            ax.text(0.5, 0.5, f"{marker}\n(No Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        pcts = [d['percentile'] for d in data]
        pct_ctrl = [d['pct_positive_control'] for d in data]
        pct_exp = [d['pct_positive_experimental'] for d in data]
        delta = [d['delta_pct_positive'] for d in data]

        ax.plot(pcts, pct_exp, '-', color='#2ca02c', linewidth=2, label='Experimental %Pos')
        ax.plot(pcts, pct_ctrl, '-', color='#1f77b4', linewidth=2, label='Control %Pos')
        ax.fill_between(pcts, pct_ctrl, pct_exp, alpha=0.15, color='#2ca02c')

        ax2 = ax.twinx()
        ax2.plot(pcts, delta, '--', color='#d62728', linewidth=1.5, alpha=0.7, label='Δ%Pos')
        ax2.set_ylabel('Δ%Positive', fontsize=9, color='#d62728')
        ax2.tick_params(axis='y', labelcolor='#d62728', labelsize=7)

        primary_method = control_cfg.get('threshold_method', 'percentile')
        if primary_method == 'fpr':
            fpr = control_cfg.get('fpr', 0.01)
            target_pct = (1 - fpr) * 100
        elif primary_method == 'percentile':
            target_pct = control_cfg.get('percentile_value', 99)
        else:
            target_pct = 99

        ax.axvline(target_pct, color='black', linestyle=':', linewidth=1, alpha=0.5)

        ax.set_title(marker if marker != channel else channel, fontsize=11, fontweight='bold')
        ax.set_xlabel('Control Percentile (%)', fontsize=9)
        ax.set_ylabel('%Positive', fontsize=9)
        ax.tick_params(labelsize=7)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc='upper right', framealpha=0.7)

    for j in range(n_channels, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Threshold Sensitivity Analysis", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 阈值敏感性图已保存: {save_path}")


def plot_group_comparison(df_control, df_sample, fluor_channels, comparison_rows, cfg, save_path,
                          channel_control_map=None, control_data_cache=None):
    if not comparison_rows:
        return

    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})
    control_cfg = cfg.get('control', {})

    n_channels = len(fluor_channels)
    if n_channels == 0:
        return

    n_cols = min(4, n_channels)
    n_rows = math.ceil(n_channels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.5 * n_rows))

    if n_channels == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    orig_fmt = _make_original_formatter(cofactor)

    comparison_by_channel = {}
    for row in comparison_rows:
        comparison_by_channel[row.get('Channel', '')] = row

    for i, channel in enumerate(fluor_channels):
        ax = axes[i]
        marker = marker_map.get(channel, channel)

        ctrl_df = None
        if channel_control_map and control_data_cache:
            ctrl_info = channel_control_map.get(channel)
            if ctrl_info:
                cache_key = ctrl_info['group_index']
                ctrl_df = control_data_cache.get(cache_key)
        if ctrl_df is None and df_control is not None:
            ctrl_df = df_control

        if ctrl_df is None or channel not in ctrl_df.columns:
            ax.text(0.5, 0.5, f"{marker}\n(No Control Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        ctrl_raw = ctrl_df[channel].replace([np.inf, -np.inf], np.nan).dropna()
        samp_raw = df_sample[channel].replace([np.inf, -np.inf], np.nan).dropna()

        if len(ctrl_raw) < 10 or len(samp_raw) < 10:
            ax.text(0.5, 0.5, f"{marker}\n(Insufficient Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        ctrl_vals = np.arcsinh(ctrl_raw / cofactor)
        samp_vals = np.arcsinh(samp_raw / cofactor)

        ctrl_label = 'Control'
        if channel_control_map and channel in channel_control_map:
            ctrl_label = channel_control_map[channel].get('name', 'Control')

        ax.hist(ctrl_vals, bins=100, alpha=0.5, color='gray',
                edgecolor='none', label=ctrl_label)
        ax.hist(samp_vals, bins=100, alpha=0.4, color='steelblue',
                edgecolor='none', label='Experimental')
        ax.xaxis.set_major_formatter(FuncFormatter(orig_fmt))

        comp = comparison_by_channel.get(channel, {})

        method_colors = {
            'fpr': '#d62728',
            'percentile': '#ff7f0e',
            'mean_sd': '#9467bd',
            'si_optimal': '#2ca02c',
        }

        for method_name, color in method_colors.items():
            thresh_key = f'Threshold_{method_name}'
            if thresh_key in comp and not np.isnan(comp.get(thresh_key, np.nan)):
                linestyle = '-' if method_name == comp.get('Primary_Method', '') else '--'
                linewidth = 2 if method_name == comp.get('Primary_Method', '') else 1.2
                ax.axvline(comp[thresh_key], color=color, linestyle=linestyle, linewidth=linewidth,
                           label=f'{method_name}')

        stats_text_parts = []
        if 'MFI_Ratio' in comp and not np.isnan(comp.get('MFI_Ratio', np.nan)):
            stats_text_parts.append(f"MFI Ratio: {comp['MFI_Ratio']:.2f}")
        if 'Staining_Index' in comp and not np.isnan(comp.get('Staining_Index', np.nan)):
            stats_text_parts.append(f"SI: {comp['Staining_Index']:.2f}")
        if 'Cohens_d' in comp and not np.isnan(comp.get('Cohens_d', np.nan)):
            stats_text_parts.append(f"Cohen's d: {comp['Cohens_d']:.2f}")
        if 'Delta_Pct_Positive' in comp and not np.isnan(comp.get('Delta_Pct_Positive', np.nan)):
            stats_text_parts.append(f"Δ%Pos: {comp['Delta_Pct_Positive']:.1f}%")
        if 'KS_pValue' in comp:
            pval = comp['KS_pValue']
            if pval < 0.001:
                stats_text_parts.append(f"KS p<0.001")
            else:
                stats_text_parts.append(f"KS p={pval:.3f}")

        if stats_text_parts:
            stats_text = '\n'.join(stats_text_parts)
            ax.text(0.95, 0.92, stats_text, transform=ax.transAxes,
                    ha='right', va='top', fontsize=7, fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.85))

        ax.set_title(marker if marker != channel else channel, fontsize=11, fontweight='bold')
        ax.set_xlabel("Intensity", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.legend(fontsize=6, loc='upper left', framealpha=0.7)
        ax.tick_params(labelsize=7)

    for j in range(n_channels, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Group Comparison: Control vs Experimental", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 组间比较图已保存: {save_path}")


def plot_mfi_bar_chart(treatment_comparison_rows, fluor_channels, marker_map, save_path, cofactor=150):
    if not treatment_comparison_rows:
        return

    df = pd.DataFrame(treatment_comparison_rows)
    all_samples = sorted(set(
        list(df['Group_A'].unique()) + list(df['Group_B'].unique())
    ))

    if not all_samples:
        return

    channels_in_data = df['Channel'].unique()
    n_channels = len(channels_in_data)
    if n_channels == 0:
        return

    n_cols = min(3, n_channels)
    n_rows = math.ceil(n_channels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))

    if n_channels == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, len(all_samples)))
    sample_colors = {s: colors[i] for i, s in enumerate(all_samples)}

    def _fmt_mfi(val):
        if val >= 10000:
            return f"{val/1000:.1f}K"
        elif val >= 1000:
            return f"{val/1000:.2f}K"
        elif val >= 100:
            return f"{val:.0f}"
        elif val >= 1:
            return f"{val:.1f}"
        else:
            return f"{val:.2f}"

    for i, channel in enumerate(channels_in_data):
        ax = axes[i]
        ch_data = df[df['Channel'] == channel]
        marker = marker_map.get(channel, channel)

        mfi_dict_arcsinh = {}
        for _, row in ch_data.iterrows():
            ga, gb = row['Group_A'], row['Group_B']
            mfi_a = row.get('MFI_A', np.nan)
            mfi_b = row.get('MFI_B', np.nan)
            try:
                if not np.isnan(mfi_a):
                    mfi_dict_arcsinh[ga] = float(mfi_a)
            except (TypeError, ValueError):
                mfi_dict_arcsinh[ga] = float(mfi_a)
            try:
                if not np.isnan(mfi_b):
                    mfi_dict_arcsinh[gb] = float(mfi_b)
            except (TypeError, ValueError):
                mfi_dict_arcsinh[gb] = float(mfi_b)

        if not mfi_dict_arcsinh:
            ax.text(0.5, 0.5, f"{marker}\n(No MFI Data)", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(marker, fontsize=11, fontweight='bold')
            continue

        sorted_samples = sorted(mfi_dict_arcsinh.keys(), key=lambda x: all_samples.index(x) if x in all_samples else 999)
        x_pos = np.arange(len(sorted_samples))
        bar_colors = [sample_colors.get(s, 'steelblue') for s in sorted_samples]
        mfi_vals_original = [np.sinh(mfi_dict_arcsinh[s]) * cofactor for s in sorted_samples]

        bars = ax.bar(x_pos, mfi_vals_original, color=bar_colors, edgecolor='white', linewidth=0.5, width=0.6)

        for bar, val in zip(bars, mfi_vals_original):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    _fmt_mfi(val), ha='center', va='bottom', fontsize=7, fontweight='bold')

        short_labels = []
        for s in sorted_samples:
            if len(s) > 15:
                short_labels.append(s[:12] + '...')
            else:
                short_labels.append(s)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_labels, rotation=30, ha='right', fontsize=7)
        ax.set_title(marker, fontsize=11, fontweight='bold')
        ax.set_ylabel("MFI (Original)", fontsize=9)
        ax.tick_params(labelsize=7)

        if 'Block' in ch_data.columns:
            block_name = ch_data['Block'].iloc[0]
            ax.set_xlabel(f"Block: {block_name}", fontsize=8, color='#666666')

    for j in range(n_channels, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("MFI Comparison Across Samples", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"📊 MFI柱状图已保存: {save_path}")
