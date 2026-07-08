import os
import sys
import io
import glob
import logging
import tempfile
import zipfile
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

logger = logging.getLogger('FACS.app')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['BLIS_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['THREADPOOLCTL_WARN_VERSION'] = '0'

from config import load_config, CHANNEL_NAME_MAP, init_matplotlib_style
from data_io import load_fcs, discover_fluorescence_channels, save_fluorescence_results, save_results, \
    extract_spillover_matrix, load_compensation_csv, apply_compensation
from core import (run_optuna_search, identify_live_cluster, remove_debris, apply_singlet_gate,
                  analyze_all_fluorescence, analyze_channel_pairs,
                  compute_control_thresholds, compute_group_comparison,
                  compare_groups, arcsinh_transform,
                  fit_unified_gmm_gate, apply_unified_gmm_gate,
                  fit_unified_debris_gate, apply_unified_debris_gate,
                  compute_unified_fluor_thresholds)
from visualization import (plot_optuna_diagnostics, plot_gating_result, plot_singlet_gate,
                           plot_fluorescence_panel, plot_fluorescence_heatmap,
                           plot_quadrant_gate, plot_control_thresholds,
                           plot_control_overlay, plot_threshold_sensitivity,
                           plot_group_comparison)
from core import _gate_live_cells
from config import get_channel_patterns
from control_manager import (resolve_channel_controls, compute_per_channel_thresholds,
                             compute_per_channel_comparisons)
from report_generator import generate_report

VERSION = "1.0.0"

init_matplotlib_style()

STEPS = ["📂 上传数据", "🔍 解析通道", "🧪 实验配置", "🔀 分析模式", "⚙️ 分析配置", "📊 查看结果"]

st.set_page_config(
    page_title="GateMate",
    page_icon="🚪",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp { background: #fafbfc; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1100px; }
    h1 { color: #1a1a2e !important; font-weight: 700 !important; }
    h2 { color: #16213e !important; }
    h3 { color: #0f3460 !important; }
    .stApp > div:nth-child(1) > div > div p,
    .stApp > div:nth-child(1) > div > div span,
    .stApp > div:nth-child(1) > div > div label,
    .stApp > div:nth-child(1) > div > div li,
    .stApp > div:nth-child(1) > div > div th,
    .stApp > div:nth-child(1) > div > div td { color: #333 !important; }
    .stMarkdown { color: #333 !important; }
    .stTextInput > div > div > input { color: #1a1a2e !important; }
    .stSelectbox > div > div > select { color: #1a1a2e !important; }
    .stNumberInput > div > div > input { color: #1a1a2e !important; }
    .stRadio p, .stRadio label { color: #333 !important; }
    .stCheckbox p, .stCheckbox label { color: #333 !important; }
    .stExpander p { color: #333 !important; }
    .stAlert p, .stAlert span { color: #333 !important; }
    .stSuccess p, .stWarning p, .stError p, .stInfo p { color: #333 !important; }
    div[data-testid="stFileUploader"] { border: 2px dashed #ccc; border-radius: 12px; padding: 20px; }
    div[data-testid="stFileUploader"]:hover { border-color: #e94560; }
    div[data-testid="stFileUploader"] p,
    div[data-testid="stFileUploader"] span,
    div[data-testid="stFileUploader"] label { color: #333 !important; }
    .step-active { background: #e94560; color: white !important; border-radius: 20px; padding: 8px 20px; font-weight: 600; }
    .step-done { background: #28a745; color: white !important; border-radius: 20px; padding: 8px 20px; font-weight: 600; }
    .step-pending { background: #e9ecef; color: #6c757d !important; border-radius: 20px; padding: 8px 20px; }
    .stat-card { background: white; border-radius: 10px; padding: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); text-align: center; }
    .stat-card .label { font-size: 0.8rem; color: #666 !important; text-transform: uppercase; letter-spacing: 0.5px; }
    .stat-card .value { font-size: 1.8rem; font-weight: 700; color: #1a1a2e !important; }
    .stat-card .sub { font-size: 0.75rem; color: #999 !important; }
    .channel-card { background: white; border: 2px solid #e9ecef; border-radius: 10px; padding: 12px; transition: all 0.2s; }
    .channel-card:hover { border-color: #e94560; box-shadow: 0 2px 8px rgba(233,69,96,0.15); }
    .channel-card.selected { border-color: #28a745; background: #f0fff4; }
    .stButton > button { background: #e94560 !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
    .stButton > button:hover { background: #c81e45 !important; }
    section[data-testid="stSidebar"] { background: #1a1a2e; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] li { color: #e0e0e0 !important; }
    section[data-testid="stSidebar"] .stTextInput > div > div > input { color: #1a1a2e !important; background: #f0f0f0 !important; }
    section[data-testid="stSidebar"] .stSelectbox > div > div > select { color: #1a1a2e !important; background: #f0f0f0 !important; }
    section[data-testid="stSidebar"] .stNumberInput > div > div > input { color: #1a1a2e !important; background: #f0f0f0 !important; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    defaults = {
        'step': 0,
        'input_dir': '',
        'fcs_files': [],
        'parsed_channels': [],
        'parsed_fluor_channels': [],
        'parsed_channel_meta': {},
        'selected_channels': [],
        'channels': [],
        'fsc_h_col': None,
        'fsc_w_col': None,
        'experiment_purpose': '',
        'sample_groups': {},
        'control_groups': [],
        'compensation_mode': 'none',
        'compensation_matrix': None,
        'comparison_mode': 'none',
        'comparison_pairs': [],
        'reference_group': '',
        'gating_strategy': 'standard',
        'analysis_mode': '',
        'results': None,
        'cfg': None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_step_bar():
    cols = st.columns(len(STEPS))
    for i, (col, label) in enumerate(zip(cols, STEPS)):
        with col:
            if i < st.session_state.step:
                css = "step-done"
                icon = "✓ "
            elif i == st.session_state.step:
                css = "step-active"
                icon = ""
            else:
                css = "step-pending"
                icon = ""
            st.markdown(f'<div class="{css}" style="text-align:center;">{icon}{label}</div>',
                        unsafe_allow_html=True)


def _render_stat_card(label, value, sub=None, value_style=""):
    style = f' style="{value_style}"' if value_style else ""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="stat-card"><div class="label">{label}</div>'
        f'<div class="value"{style}>{value}</div>{sub_html}</div>',
        unsafe_allow_html=True)


def _back_button(label, target_step, key=None):
    if st.button(label, key=key):
        st.session_state.step = target_step
        st.rerun()


def _apply_unified_gate(df_singlet, channels, unified_gate):
    strategy = st.session_state.get('gating_strategy', 'standard')
    if strategy == 'debris_only':
        return apply_unified_debris_gate(df_singlet, channels, unified_gate)
    return apply_unified_gmm_gate(df_singlet, channels, unified_gate)


def _safe_nan_check(val):
    return isinstance(val, (int, float)) and not np.isnan(val)


def _delta_color(delta, pos_threshold=10, neg_threshold=-10):
    if delta > pos_threshold:
        return "#28a745"
    if delta > 0:
        return "#ffc107"
    if delta > neg_threshold:
        return "#dc3545"
    return "#6c757d"


def step_upload():
    st.markdown("## 📂 上传 FCS 数据文件")
    st.markdown("拖拽上传 FCS 文件，或手动输入数据文件夹路径。")

    input_mode = st.radio(
        "输入方式", ["upload", "manual"],
        format_func=lambda x: {"upload": "📎 拖拽上传文件", "manual": "⌨️ 手动输入路径"}[x],
        horizontal=True)

    input_dir = ""

    if input_mode == "upload":
        uploaded_files = st.file_uploader(
            "拖拽或点击上传 FCS 文件", accept_multiple_files=True, type=['fcs'], key="fcs_upload_main")

        if uploaded_files:
            upload_dir = os.path.join(tempfile.gettempdir(), "facs_upload")
            os.makedirs(upload_dir, exist_ok=True)
            uploaded_names = []
            for uf in uploaded_files:
                safe_name = uf.name.encode('utf-8', errors='replace').decode('utf-8')
                save_path = os.path.join(upload_dir, safe_name)
                with open(save_path, 'wb') as f:
                    f.write(uf.getbuffer())
                uploaded_names.append(safe_name)
            input_dir = upload_dir
            st.session_state['uploaded_file_names'] = uploaded_names

    elif input_mode == "manual":
        input_dir = st.text_input("文件夹路径", placeholder="C:\\data\\fcs_files", key="upload_manual")

    fcs_files = []
    if input_dir and os.path.isdir(input_dir):
        if input_mode == "upload":
            uploaded_names = st.session_state.get('uploaded_file_names', [])
            fcs_files = sorted([f for f in uploaded_names if f.lower().endswith('.fcs')])
        else:
            fcs_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith('.fcs')])

    if fcs_files:
        st.success(f"✅ 发现 **{len(fcs_files)}** 个 FCS 文件")
        with st.expander("查看文件列表"):
            for f in fcs_files:
                st.text(f.encode('utf-8', errors='replace').decode('utf-8'))

        st.session_state['input_dir'] = input_dir
        st.session_state['fcs_files'] = fcs_files

        if st.button("下一步：解析通道 →", use_container_width=True, type="primary"):
            st.session_state.step = 1
            st.rerun()
    elif input_dir:
        st.error("❌ 路径下未找到 .fcs 文件")
    else:
        st.info("👆 请先上传或指定 FCS 数据文件")


def step_parse():
    input_dir = st.session_state.get('input_dir', '')
    fcs_files = st.session_state.get('fcs_files', [])

    if not input_dir or not fcs_files:
        st.warning("请先上传数据文件")
        _back_button("← 返回上传", 0, key="back_parse_warn")
        return

    st.markdown("## 🔍 解析通道信息")
    st.markdown(f"正在解析 **{fcs_files[0]}** 中的通道...")

    cfg = load_config(None)
    fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)

    first_path = os.path.join(input_dir, fcs_files[0])

    with st.spinner("读取 FCS 文件元数据..."):
        try:
            df_first, channels, fsc_h_col, fsc_w_col, channel_meta = load_fcs(
                first_path, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
        except Exception as e:
            st.error(f"读取失败: {e}")
            _back_button("← 返回上传", 0, key="back_parse_err")
            return

    fluor_channels = discover_fluorescence_channels(
        df_first, channels, fsc_h_col, fsc_w_col, channel_meta, cfg)

    def safe_str(s):
        if not isinstance(s, str):
            s = str(s)
        s = s.replace('\x00', '').replace('\r', '').replace('\n', ' ')
        s = ''.join(c for c in s if c.isprintable() or c in ' \t-_/')
        return s.strip()

    clean_channel_meta = {}
    for ch, meta in channel_meta.items():
        clean_ch = safe_str(ch)
        clean_channel_meta[clean_ch] = {
            'system': safe_str(meta.get('system', '')),
            'marker': safe_str(meta.get('marker', '')),
        }

    clean_fluor_channels = [safe_str(ch) for ch in fluor_channels]
    clean_channels = [safe_str(ch) for ch in channels]

    st.session_state['channels'] = clean_channels
    st.session_state['fsc_h_col'] = safe_str(fsc_h_col) if fsc_h_col else None
    st.session_state['fsc_w_col'] = safe_str(fsc_w_col) if fsc_w_col else None
    st.session_state['parsed_channels'] = clean_channels
    st.session_state['parsed_fluor_channels'] = clean_fluor_channels
    st.session_state['parsed_channel_meta'] = clean_channel_meta

    col1, col2, col3 = st.columns(3)
    with col1:
        _render_stat_card("总通道数", len(channels))
    with col2:
        _render_stat_card("荧光通道", len(fluor_channels))
    with col3:
        _render_stat_card("事件数", f"{len(df_first):,}")

    st.divider()
    st.markdown("### 选择本次分析需要聚焦的通道")
    st.markdown("勾选你关心的荧光通道，未勾选的通道将被忽略。")

    marker_map = cfg.get('fluorescence', {}).get('marker_map', {})

    cols_per_row = 4
    selected = []

    for row_start in range(0, len(fluor_channels), cols_per_row):
        row_channels = fluor_channels[row_start:row_start + cols_per_row]
        cols = st.columns(len(row_channels))
        for col, ch in zip(cols, row_channels):
            with col:
                display_name = marker_map.get(ch, '')
                meta = channel_meta.get(ch, {})
                system_name = meta.get('system', '')
                marker_name = meta.get('marker', '')

                if not display_name and marker_name:
                    display_name = marker_name
                if not display_name:
                    display_name = ch

                label = f"**{display_name}**"
                if system_name and system_name != display_name:
                    label += f"\n`{system_name}`"
                if marker_name and marker_name != display_name:
                    label += f"\n{marker_name}"

                checked = st.checkbox(label, value=False, key=f"ch_sel_{ch}")
                if checked:
                    selected.append(ch)

    st.session_state['selected_channels'] = selected

    st.divider()

    col_back, col_next = st.columns([1, 2])
    with col_back:
        _back_button("← 返回上传", 0, key="back_parse_main")
    with col_next:
        if selected:
            if st.button(f"下一步：实验配置 ({len(selected)} 个通道) →", use_container_width=True, type="primary"):
                st.session_state.step = 2
                st.rerun()
        else:
            st.warning("请至少选择一个通道")


def step_experiment():
    fcs_files = st.session_state.get('fcs_files', [])
    selected_channels = st.session_state.get('selected_channels', [])

    if not fcs_files:
        st.warning("请先上传数据文件")
        _back_button("← 返回上传", 0, key="back_exp_warn")
        return

    st.markdown("## 🧪 实验内容配置")

    st.markdown("### 实验目的")
    experiment_purpose = st.text_area(
        "简要描述本次实验的目的",
        value=st.session_state.get('experiment_purpose', ''),
        placeholder="例如：检测 XX 诱导后细胞在 FITC 通道的荧光表达变化",
        key="exp_purpose_input")
    st.session_state['experiment_purpose'] = experiment_purpose

    st.divider()

    # ── Section 1: 质控对照（按类型选样品）──
    st.markdown("### 📋 质控对照")
    st.markdown("为每种质控对照类型选择对应的样品。质控对照用于设定阳性/阴性边界（画门），不参与实验组间比较。")

    qc_types = [
        ('unstained', '🟢 双阴 (Unstained)', '未染色对照，适用于所有通道的基线阈值'),
        ('single_stained', '🔵 单阳 (Single-Stained)', '单色阳性对照，为特定通道提供最准确的阈值'),
        ('fmo', '🟣 FMO', '荧光减一对照，为特定通道提供最精确的画门参考'),
        ('isotype', '🟡 同型 (Isotype)', '同型对照，评估非特异性结合'),
    ]

    qc_assignments = {}
    assigned_to_qc = set()

    for qc_type, qc_label, qc_desc in qc_types:
        with st.expander(f"{qc_label}", expanded=False):
            st.caption(qc_desc)
            default_selected = st.session_state.get(f'qc_sel_{qc_type}', [])
            valid_defaults = [f for f in default_selected if f in fcs_files]
            selected = st.multiselect(
                f"选择 {qc_label} 样品",
                fcs_files,
                default=valid_defaults,
                format_func=lambda x: x.encode('utf-8', errors='replace').decode('utf-8'),
                key=f"qc_sel_{qc_type}")

            qc_assignments[qc_type] = selected
            assigned_to_qc.update(selected)

            if qc_type == 'single_stained' and selected:
                ch_input = st.text_input(
                    "单阳适用通道 (逗号分隔)",
                    value=st.session_state.get('single_ch_input', ''),
                    placeholder=",".join(selected_channels[:2]),
                    key="single_ch_channels")
                st.session_state['single_ch_input'] = ch_input

    n_qc = len(assigned_to_qc)
    if n_qc > 0:
        qc_summary = []
        for qc_type, qc_label, _ in qc_types:
            cnt = len(qc_assignments.get(qc_type, []))
            if cnt > 0:
                qc_summary.append(f"{qc_label} ({cnt})")
        st.success(f"✅ {n_qc} 个质控对照: {', '.join(qc_summary)}")
    else:
        st.info("💡 未设置质控对照。后续分析将使用 GMM 自动阈值。")

    st.divider()

    # ── Section 2: 实验区块 ──
    st.markdown("### 🧪 实验区块")
    st.markdown("将样品划分为不同的区块（如不同实验批次、不同细胞系），每个区块内进行独立比较。"
                "每个样品独立成组，区块内所有组之间互相比较。")

    blocks_text = st.text_area(
        "区块名称（每行一个）",
        value=st.session_state.get('blocks_text', ''),
        placeholder="实验一\n实验二",
        key="blocks_input")
    st.session_state['blocks_text'] = blocks_text

    block_names = [b.strip() for b in blocks_text.split('\n') if b.strip()]
    if not block_names:
        block_names = ['默认区块']
    st.session_state['block_names'] = block_names

    remaining_files = [f for f in fcs_files if f not in assigned_to_qc]

    block_assignments = {}
    for block_name in block_names:
        with st.expander(f"📦 {block_name}", expanded=True):
            default_selected = st.session_state.get(f'block_sel_{block_name}', [])
            valid_defaults = [f for f in default_selected if f in remaining_files]
            selected = st.multiselect(
                f"选择 {block_name} 的样品",
                remaining_files,
                default=valid_defaults,
                format_func=lambda x: x.encode('utf-8', errors='replace').decode('utf-8'),
                key=f"block_sel_{block_name}")

            block_assignments[block_name] = selected

            if selected:
                st.markdown(f"💡 {len(selected)} 个样品，将各自独立成组，区块内两两比较")

    assigned_to_block = set()
    for files in block_assignments.values():
        assigned_to_block.update(files)

    unassigned = [f for f in remaining_files if f not in assigned_to_block]
    if unassigned:
        st.warning(f"⚠️ {len(unassigned)} 个样品未分配到任何区块: {', '.join(unassigned[:5])}{'...' if len(unassigned) > 5 else ''}")

    n_total_bio = len(assigned_to_block)
    if n_total_bio == 0:
        st.warning("⚠️ 请至少将一个样品分配到区块中")
    else:
        block_summary = []
        for bn in block_names:
            cnt = len(block_assignments.get(bn, []))
            if cnt > 0:
                block_summary.append(f"**{bn}** ({cnt} 样品)")
        qc_note = f" + {n_qc} 个质控对照" if n_qc > 0 else ""
        st.info(f"✅ {len(block_names)} 个区块: {', '.join(block_summary)}{qc_note}")

    st.divider()

    # ── Section 3: 比较配置 ──
    st.markdown("### 📊 比较配置")

    has_qc = n_qc > 0
    has_bio = n_total_bio > 0

    if not has_qc and not has_bio:
        st.info("💡 当前无需比较。")
        comparison_mode = 'none'
    else:
        mode_options = []
        mode_labels_map = {}
        if has_qc:
            mode_options.append('qc_gating')
            mode_labels_map['qc_gating'] = '📋 基于质控对照画门比较'
        if has_bio:
            mode_options.append('bio_only')
            mode_labels_map['bio_only'] = '🧪 仅区块内组间比较'
        if has_qc and has_bio:
            mode_options.append('both')
            mode_labels_map['both'] = '📋+🧪 两者都做'

        if len(mode_options) == 1:
            comparison_mode = mode_options[0]
            st.markdown(f"**比较方式**: {mode_labels_map[comparison_mode]}")
        else:
            comparison_mode = st.radio(
                "比较方式",
                mode_options,
                format_func=lambda x: mode_labels_map.get(x, x),
                horizontal=True,
                key="comparison_mode_radio")

        if comparison_mode in ('qc_gating', 'both') and has_qc:
            st.markdown("📋 质控对照将为每个通道设定阳性阈值，各样品基于该阈值计算阳性率")
        if comparison_mode in ('bio_only', 'both') and has_bio:
            st.markdown("🧪 每个区块内的样品独立成组，区块内所有样品两两比较（MFI、Cohen's d、KS 检验）")

    st.session_state['comparison_mode'] = comparison_mode

    # ── Build sample_groups data structure ──
    sample_groups = {}
    for fcs_file in fcs_files:
        sample_groups[fcs_file] = {
            'qc_type': 'none',
            'block': '',
            'channels': [],
        }

    for qc_type, files in qc_assignments.items():
        for f in files:
            if f in sample_groups:
                sample_groups[f]['qc_type'] = qc_type
                if qc_type == 'single_stained':
                    ch_input = st.session_state.get('single_ch_input', '')
                    sample_groups[f]['channels'] = [c.strip() for c in ch_input.split(',') if c.strip()]

    for block_name, files in block_assignments.items():
        for f in files:
            if f in sample_groups:
                sample_groups[f]['block'] = block_name

    st.session_state['sample_groups'] = sample_groups
    st.session_state['qc_assignments'] = qc_assignments
    st.session_state['block_assignments'] = block_assignments

    st.divider()

    # ── Section 4: 补偿矩阵 ──
    st.markdown("### 补偿矩阵")
    comp_mode = st.radio(
        "补偿方式",
        ["none", "fcs_embedded", "csv_upload"],
        format_func=lambda x: {"none": "❌ 不使用补偿",
                                "fcs_embedded": "📋 使用 FCS 内嵌补偿矩阵",
                                "csv_upload": "📎 上传补偿矩阵 CSV"}[x],
        horizontal=True, key="comp_mode_radio")

    st.session_state['compensation_mode'] = comp_mode

    if comp_mode == 'fcs_embedded':
        input_dir = st.session_state.get('input_dir', '')
        fcs_files_local = st.session_state.get('fcs_files', [])
        if fcs_files_local and input_dir:
            first_path = os.path.join(input_dir, fcs_files_local[0])
            comp_ch, comp_mat = extract_spillover_matrix(first_path)
            if comp_ch is not None:
                st.success(f"✅ 检测到 {len(comp_ch)}×{len(comp_ch)} 内嵌补偿矩阵")
                with st.expander("查看补偿矩阵"):
                    df_comp = pd.DataFrame(comp_mat, index=comp_ch, columns=comp_ch)
                    st.dataframe(df_comp.style.format("{:.4f}"), use_container_width=True)
                st.session_state['compensation_matrix'] = {'channels': comp_ch, 'matrix': comp_mat}
            else:
                st.warning("⚠️ FCS 文件中未检测到内嵌补偿矩阵 ($SPILLOVER)")
                st.session_state['compensation_matrix'] = None
    elif comp_mode == 'csv_upload':
        comp_file = st.file_uploader("上传补偿矩阵 CSV", type=['csv'], key="comp_csv_upload")
        if comp_file is not None:
            tmp_path = os.path.join(tempfile.gettempdir(), "comp_matrix.csv")
            with open(tmp_path, 'wb') as f:
                f.write(comp_file.getbuffer())
            fluor_channels = st.session_state.get('selected_channels', [])
            comp_ch, comp_mat = load_compensation_csv(tmp_path, fluor_channels)
            if comp_ch is not None:
                st.success(f"✅ 加载 {len(comp_ch)}×{len(comp_ch)} 补偿矩阵")
                with st.expander("查看补偿矩阵"):
                    df_comp = pd.DataFrame(comp_mat, index=comp_ch, columns=comp_ch)
                    st.dataframe(df_comp.style.format("{:.4f}"), use_container_width=True)
                st.session_state['compensation_matrix'] = {'channels': comp_ch, 'matrix': comp_mat}
            else:
                st.warning("⚠️ CSV 补偿矩阵加载失败，请检查格式")
                st.session_state['compensation_matrix'] = None
    else:
        st.session_state['compensation_matrix'] = None

    st.divider()

    col_back, col_next = st.columns([1, 2])
    with col_back:
        _back_button("← 返回选通道", 1, key="back_exp_main")
    with col_next:
        if n_total_bio > 0:
            if st.button(f"下一步：分析模式 →", use_container_width=True, type="primary"):
                st.session_state.step = 3
                st.rerun()


def step_analysis_mode():
    selected_channels = st.session_state.get('selected_channels', [])
    n_channels = len(selected_channels)

    if n_channels == 0:
        st.warning("请先选择通道")
        _back_button("← 返回选通道", 1, key="back_mode_warn2")
        return

    st.markdown("## 🔀 分析模式")

    if n_channels == 1:
        mode = 'single'
        st.markdown("### 🎯 单通道分析模式")
        st.markdown(f"当前选择了 **1** 个荧光通道，将进入**单通道分析**路径。")
        st.markdown("**分析内容：**")
        st.markdown("- 1D 荧光直方图 + GMM 拟合")
        st.markdown("- 阳性率计算（基于对照阈值或 GMM 阈值）")
        st.markdown("- 对照组 vs 实验组比较（MFI 倍数、染色指数、KS 检验）")
        st.markdown("- 阈值敏感性扫描")
    elif n_channels == 2:
        mode = 'dual'
        st.markdown("### 🔲 双通道分析模式")
        st.markdown(f"当前选择了 **2** 个荧光通道，将进入**双通道分析**路径。")
        st.markdown("**分析内容：**")
        st.markdown("- 单通道分析的全部内容")
        st.markdown("- 2D 散点图 + 象限门（双阳/单阳1/单阳2/双阴）")
        st.markdown("- 各象限百分比统计")
        ch1, ch2 = selected_channels[0], selected_channels[1]
        st.markdown(f"- 配对分析：`{ch1}` vs `{ch2}`")
    else:
        mode = 'multi'
        st.markdown("### 🌈 多通道分析模式")
        st.markdown(f"当前选择了 **{n_channels}** 个荧光通道，将进入**多通道分析**路径。")
        st.markdown("**分析内容：**")
        st.markdown("- 每个通道的独立 1D 分析")
        st.markdown("- 所有通道两两配对的 2D 象限门分析")
        st.markdown("- 阳性率热力图（样本 × 通道矩阵）")
        st.markdown("- 多通道综合统计报告")

    st.session_state['analysis_mode'] = mode

    st.divider()

    col_back, col_next = st.columns([1, 2])
    with col_back:
        _back_button("← 返回实验配置", 2, key="back_mode_main")
    with col_next:
        if st.button("下一步：分析配置 →", use_container_width=True, type="primary"):
            st.session_state.step = 4
            st.rerun()


def step_analysis_config():
    selected_channels = st.session_state.get('selected_channels', [])
    sample_groups = st.session_state.get('sample_groups', {})
    block_names = st.session_state.get('block_names', ['默认区块'])

    has_control = any(v.get('qc_type', 'none') != 'none' for v in sample_groups.values())
    n_blocks = len(set(
        v['block'] for v in sample_groups.values()
        if v.get('block', '') != ''))

    st.markdown("## ⚙️ 分析方法配置")

    if has_control:
        with st.expander("📏 阈值方法", expanded=True):
            threshold_method = st.selectbox("阈值方法", ["fpr", "percentile", "mean_sd", "gmm"],
                                            format_func=lambda x: {"fpr": "FPR (假阳性率控制)",
                                                                   "percentile": "百分位法",
                                                                   "mean_sd": "Mean + n*SD",
                                                                   "gmm": "GMM 自动"}[x],
                                            index=0, key="cfg_threshold_method")

            if threshold_method == "fpr":
                st.slider("假阳性率 (FPR)", 0.001, 0.05, 0.01, 0.001, format="%.3f", key="cfg_fpr")
            elif threshold_method == "percentile":
                st.slider("百分位", 95.0, 99.9, 99.0, 0.1, key="cfg_pct")
            elif threshold_method == "mean_sd":
                st.slider("标准差倍数", 1.0, 4.0, 2.576, 0.1, key="cfg_n_sd")

            st.checkbox("同时计算所有阈值方法", value=True, key="cfg_compute_all")
            st.checkbox("阈值敏感性扫描", value=True, key="cfg_sensitivity_scan")
    else:
        st.info("未设置质控对照，阈值方法配置不可用。如需对照画门，请返回上一步设置质控对照样本。")
        threshold_method = "fpr"

    with st.expander("🚪 门控设置", expanded=True):
        gating_strategy = st.radio(
            "活细胞门控策略",
            ["standard", "debris_only"],
            format_func=lambda x: {
                "standard": "🧬 标准门控（GMM + 马氏距离）",
                "debris_only": "🧹 仅去碎片（宽松门控）"
            }[x],
            key="cfg_gating_strategy",
            help="标准门控：用 GMM 识别活细胞簇 + 马氏距离严格筛选，适合普通实验\n"
                 "仅去碎片：只去除 FSC 极低的细胞碎片，保留所有完整细胞（含死/凋亡细胞），适合细胞死亡相关课题")

        if gating_strategy == "debris_only":
            st.caption("💡 宽松门控模式：仅在 FSC 维度用 GMM 分离碎片峰，保留所有完整细胞，避免将形态改变的死/凋亡细胞误判为非活细胞")
        else:
            st.caption("💡 标准模式：GMM 聚类 + 马氏距离严格筛选活细胞簇，适合细胞形态正常的普通实验")

        st.session_state['gating_strategy'] = gating_strategy

        st.checkbox("启用单细胞门", value=True, key="cfg_singlet_enabled")
        st.slider("Optuna 寻优次数", 10, 200, 50, 10, key="cfg_n_trials")

    st.divider()

    col_back, col_run = st.columns([1, 2])
    with col_back:
        _back_button("← 返回分析模式", 3, key="back_cfg_main")
    with col_run:
        if st.button("🚀 开始分析", use_container_width=True, type="primary"):
            run_full_analysis(has_control, threshold_method)


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run_full_analysis(has_control, threshold_method):
    input_dir = st.session_state.get('input_dir', '')
    selected_channels = st.session_state.get('selected_channels', [])
    fcs_files = st.session_state.get('fcs_files', [])
    sample_groups = st.session_state.get('sample_groups', {})
    block_names = st.session_state.get('block_names', ['默认区块'])
    block_assignments = st.session_state.get('block_assignments', {})
    comparison_mode = st.session_state.get('comparison_mode', 'none')

    control_groups = []
    for fcs_file, info in sample_groups.items():
        qc_type = info.get('qc_type', 'none')
        if qc_type == 'none':
            continue
        ch_list = info.get('channels', [])
        applies_to_all = qc_type in ('unstained', 'fmo', 'isotype')
        control_groups.append({
            'type': qc_type,
            'name': f"{qc_type} ({fcs_file})",
            'path': os.path.join(input_dir, fcs_file),
            'channels': ch_list,
            'applies_to_all': applies_to_all,
        })

    treatment_file_map = {}
    for fcs_file, info in sample_groups.items():
        block = info.get('block', '')
        if block:
            group_name = f"{block}/{fcs_file}"
            treatment_file_map[group_name] = [fcs_file]

    experiment_files = []
    for block_name in block_names:
        for fcs_file in block_assignments.get(block_name, []):
            experiment_files.append(fcs_file)

    cfg = load_config(None)
    cfg['core_settings']['n_trials'] = st.session_state.get('cfg_n_trials', 50)
    cfg['singlet_gate']['enabled'] = st.session_state.get('cfg_singlet_enabled', True)
    cfg['control']['enabled'] = has_control and comparison_mode in ('qc_gating', 'both')
    cfg['control']['groups'] = control_groups
    cfg['control']['threshold_method'] = threshold_method
    cfg['control']['compute_all_methods'] = st.session_state.get('cfg_compute_all', True)
    cfg['control']['sensitivity_scan'] = st.session_state.get('cfg_sensitivity_scan', True)

    if threshold_method == 'fpr':
        cfg['control']['fpr'] = st.session_state.get('cfg_fpr', 0.01)
    elif threshold_method == 'percentile':
        cfg['control']['percentile_value'] = st.session_state.get('cfg_pct', 99)
    elif threshold_method == 'mean_sd':
        cfg['control']['n_sd'] = st.session_state.get('cfg_n_sd', 2.576)

    cfg['fluorescence']['enabled'] = True

    config_json = json.dumps(cfg, cls=NpEncoder)
    output_dir = tempfile.mkdtemp(prefix="facs_result_")

    with st.spinner("🔄 正在分析中..."):
        progress = st.progress(0, text="📊 读取 FCS 文件 & Optuna 寻优...")

        fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)
        first_path = os.path.join(input_dir, fcs_files[0])
        df_first, ch_first, fsc_h_col, fsc_w_col, channel_meta = load_fcs(
            first_path, fsc_p, ssc_p, fsc_h_p, fsc_w_p)

        all_fluor = discover_fluorescence_channels(
            df_first, ch_first, fsc_h_col, fsc_w_col, channel_meta, cfg)

        fluor_channels = [ch for ch in all_fluor if ch in selected_channels]

        channels = ch_first

        comp_info = st.session_state.get('compensation_matrix', None)
        comp_mode = st.session_state.get('compensation_mode', 'none')

        progress.progress(5, text="📊 读取所有样本用于统一门控拟合...")

        all_singlet_dfs = []
        for fcs_file in experiment_files:
            filepath = os.path.join(input_dir, fcs_file)
            try:
                df_tmp, ch_tmp, fsc_h_tmp, fsc_w_tmp, _ = load_fcs(filepath, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
                if ch_tmp != channels:
                    continue
                if comp_mode != 'none' and comp_info is not None:
                    df_tmp = apply_compensation(
                        df_tmp, fluor_channels,
                        comp_info['channels'], comp_info['matrix'])
                if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df_tmp.columns:
                    df_tmp_singlet = apply_singlet_gate(df_tmp, channels[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)[0]
                else:
                    df_tmp_singlet = df_tmp
                all_singlet_dfs.append(df_tmp_singlet[channels].copy())
            except Exception as e:
                logger.warning(f"合并singlet数据时跳过文件: {e}")
                continue

        if all_singlet_dfs:
            df_merged_singlet = pd.concat(all_singlet_dfs, ignore_index=True)
        else:
            if comp_mode != 'none' and comp_info is not None:
                df_first = apply_compensation(
                    df_first, fluor_channels,
                    comp_info['channels'], comp_info['matrix'])
            if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df_first.columns:
                df_merged_singlet = apply_singlet_gate(df_first, channels[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)[0]
            else:
                df_merged_singlet = df_first

        study = run_optuna_search(df_merged_singlet, channels, cfg)
        best_params = study.best_params
        plot_optuna_diagnostics(study, os.path.join(output_dir, "optuna_diagnostics.png"))

        gating_strategy = st.session_state.get('gating_strategy', 'standard')
        if gating_strategy == 'debris_only':
            unified_gate = fit_unified_debris_gate(df_merged_singlet, best_params, channels, cfg)
        else:
            unified_gate = fit_unified_gmm_gate(df_merged_singlet, best_params, channels, cfg)

        progress.progress(20, text="📊 处理对照样本...")

        control_thresholds = None
        channel_control_map = {}
        control_data_cache = {}

        if cfg.get('control', {}).get('enabled', False) and fluor_channels:
            groups = cfg['control'].get('groups', [])
            if groups:
                channel_control_map = resolve_channel_controls(fluor_channels, cfg)
                control_thresholds, control_stats, control_data_cache = \
                    compute_per_channel_thresholds(
                        channel_control_map, fluor_channels, cfg,
                        best_params, channels, fsc_w_col)
                if control_stats:
                    pd.DataFrame(control_stats).to_csv(
                        os.path.join(output_dir, "control_thresholds.csv"),
                        index=False, encoding='utf-8-sig')
                    plot_control_thresholds(control_stats, os.path.join(output_dir, "control_thresholds_table.png"))

        if control_thresholds is None and fluor_channels:
            df_ref_result, _, _ = _apply_unified_gate(df_merged_singlet, channels, unified_gate)
            df_ref_live = df_ref_result[df_ref_result['Is_Live']].copy()
            if len(df_ref_live) > 0:
                unified_fluor_thresholds, unified_fluor_stats = compute_unified_fluor_thresholds(
                    df_ref_live, fluor_channels, cfg)
                control_thresholds = unified_fluor_thresholds
                if unified_fluor_stats:
                    pd.DataFrame(unified_fluor_stats).to_csv(
                        os.path.join(output_dir, "unified_fluor_thresholds.csv"),
                        index=False, encoding='utf-8-sig')

        progress.progress(30, text="📊 批量处理样本...")

        all_gating_rows = []
        all_fluor_detail = []
        all_fluor_matrix_rows = []
        all_comparison_rows = []
        all_sensitivity_data = {}
        treatment_live_cache = {}

        for idx, fcs_file in enumerate(experiment_files):
            pct = 30 + int(60 * (idx + 1) / len(experiment_files))
            progress.progress(pct, text=f"📊 处理 [{idx+1}/{len(experiment_files)}] {fcs_file}...")

            filepath = os.path.join(input_dir, fcs_file)
            try:
                df, ch, fsc_h_col_f, fsc_w_col_f, _ = load_fcs(filepath, fsc_p, ssc_p, fsc_h_p, fsc_w_p)
                if ch != channels:
                    continue
                if fsc_h_col and not fsc_h_col_f:
                    fsc_h_col_f = fsc_h_col

                if comp_mode != 'none' and comp_info is not None:
                    df = apply_compensation(
                        df, fluor_channels,
                        comp_info['channels'], comp_info['matrix'])

                total_events = len(df)

                if cfg['singlet_gate']['enabled'] and fsc_h_col_f and fsc_h_col_f in df.columns:
                    (df_singlet, is_singlet, ratio, median_ratio, lower, upper, sg_cofactor,
                     is_singlet_aw, w_median_ratio, w_lower_bound, w_upper_bound) = \
                        apply_singlet_gate(df, ch[0], fsc_h_col_f, cfg, fsc_w_col=fsc_w_col_f)
                else:
                    df_singlet = df

                singlet_events = len(df_singlet)
                singlet_pct = singlet_events / total_events * 100

                gating_strategy = st.session_state.get('gating_strategy', 'standard')
                df_result, live_id, _ = _apply_unified_gate(df_singlet, ch, unified_gate)
                live_pct = df_result['Is_Live'].mean() * 100
                live_count = int(df_result['Is_Live'].sum())
                live_of_total_pct = live_count / total_events * 100

                base_name = os.path.splitext(fcs_file)[0]

                if cfg['singlet_gate']['enabled'] and fsc_h_col_f and fsc_h_col_f in df.columns:
                    sg_path = os.path.join(output_dir, f"singlet_gate_{base_name}.png")
                    plot_singlet_gate(df, ch[0], fsc_h_col_f, is_singlet, ratio, median_ratio,
                                      lower, upper, sg_cofactor, sg_path,
                                      fsc_w_col=fsc_w_col_f, is_singlet_aw=is_singlet_aw,
                                      w_median_ratio=w_median_ratio, w_lower_bound=w_lower_bound,
                                      w_upper_bound=w_upper_bound)

                gate_path = os.path.join(output_dir, f"gating_result_{base_name}.png")
                plot_gating_result(df_singlet, df_result, best_params, ch, live_id, gate_path)

                file_treatment_group = sample_groups.get(fcs_file, {}).get('block', '')

                all_gating_rows.append({
                    'File': fcs_file,
                    'Treatment_Group': file_treatment_group,
                    'Total_Events': total_events,
                    'Singlet_Events': singlet_events,
                    'Singlet_Pct': round(singlet_pct, 2),
                    'Live_Events': live_count,
                    'Live_Pct_of_Singlets': round(live_pct, 2),
                    'Live_Pct_of_Total': round(live_of_total_pct, 2)
                })

                if fluor_channels:
                    df_live = df_result[df_result['Is_Live']].copy()
                    if file_treatment_group:
                        if fcs_file not in treatment_live_cache:
                            treatment_live_cache[fcs_file] = []
                        treatment_live_cache[fcs_file].append(df_live)
                    fluor_results_1d, detail_rows = analyze_all_fluorescence(
                        df_live, fluor_channels, cfg, control_thresholds=control_thresholds)

                    for row in detail_rows:
                        row['File'] = fcs_file
                    all_fluor_detail.extend(detail_rows)

                    panel_path = os.path.join(output_dir, f"fluorescence_panel_{base_name}.png")
                    plot_fluorescence_panel(df_live, fluor_channels, fluor_results_1d, cfg, panel_path)

                    marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
                    row_data = {'File': fcs_file}
                    for channel in fluor_channels:
                        display_name = marker_map.get(channel, channel)
                        pct_val = fluor_results_1d[channel].get('pct_positive', np.nan)
                        row_data[display_name] = pct_val
                    all_fluor_matrix_rows.append(row_data)

                    if channel_control_map and control_data_cache:
                        comp_rows, sens_data = compute_per_channel_comparisons(
                            channel_control_map, df_live, fluor_channels, cfg, control_data_cache)
                        for comp in comp_rows:
                            comp['File'] = fcs_file
                        all_comparison_rows.extend(comp_rows)

                        if comp_rows:
                            comp_path = os.path.join(output_dir, f"group_comparison_{base_name}.png")
                            plot_group_comparison(None, df_live, fluor_channels, comp_rows, cfg, comp_path,
                                                  channel_control_map=channel_control_map,
                                                  control_data_cache=control_data_cache)
                        if sens_data:
                            sens_path = os.path.join(output_dir, f"threshold_sensitivity_{base_name}.png")
                            plot_threshold_sensitivity(sens_data, cfg, sens_path)
                        for ch_key, sd in sens_data.items():
                            if ch_key not in all_sensitivity_data:
                                all_sensitivity_data[ch_key] = []
                            all_sensitivity_data[ch_key].extend(sd)

            except Exception as e:
                all_gating_rows.append({'File': fcs_file, 'Error': str(e)})

        treatment_comparison_rows = []
        if comparison_mode in ('bio_only', 'both') and treatment_live_cache and fluor_channels:
            progress.progress(90, text="📊 区块内组间比较...")
            marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
            cofactor_val = cfg.get('fluorescence', {}).get('cofactor', 150)

            for block_name in block_names:
                block_files = block_assignments.get(block_name, [])
                if len(block_files) < 2:
                    continue
                for i, file_a in enumerate(block_files):
                    for file_b in block_files[i+1:]:
                        dfs_a = treatment_live_cache.get(file_a, [])
                        dfs_b = treatment_live_cache.get(file_b, [])
                        if not dfs_a or not dfs_b:
                            continue
                        df_a = pd.concat(dfs_a, ignore_index=True)
                        df_b = pd.concat(dfs_b, ignore_index=True)
                        for channel in fluor_channels:
                            if channel not in df_a.columns or channel not in df_b.columns:
                                continue
                            raw_a = df_a[channel].replace([np.inf, -np.inf], np.nan).dropna()
                            raw_b = df_b[channel].replace([np.inf, -np.inf], np.nan).dropna()
                            if len(raw_a) < 10 or len(raw_b) < 10:
                                continue
                            vals_a = np.arcsinh(raw_a / cofactor_val).values
                            vals_b = np.arcsinh(raw_b / cofactor_val).values
                            threshold = control_thresholds.get(channel) if control_thresholds else None
                            comparison = compare_groups(vals_a, vals_b, threshold)
                            renamed = {
                                'Block': block_name,
                                'Group_A': file_a,
                                'Group_B': file_b,
                                'Channel': channel,
                                'Marker': marker_map.get(channel, channel),
                                'MFI_A': comparison.get('MFI_Control', np.nan),
                                'MFI_B': comparison.get('MFI_Experimental', np.nan),
                                'MFI_Ratio': comparison.get('MFI_Ratio', np.nan),
                                'Staining_Index': comparison.get('Staining_Index', np.nan),
                                'Cohens_d': comparison.get('Cohens_d', np.nan),
                                'KS_Statistic': comparison.get('KS_Statistic', np.nan),
                                'KS_pValue': comparison.get('KS_pValue', np.nan),
                                'N_A': comparison.get('N_Control', 0),
                                'N_B': comparison.get('N_Experimental', 0),
                            }
                            if threshold is not None:
                                renamed['Threshold'] = round(float(threshold), 4)
                                renamed['Pct_Positive_A'] = comparison.get('Pct_Positive_Control', np.nan)
                                renamed['Pct_Positive_B'] = comparison.get('Pct_Positive_Experimental', np.nan)
                                renamed['Delta_Pct_Positive'] = comparison.get('Delta_Pct_Positive', np.nan)
                            treatment_comparison_rows.append(renamed)

            if treatment_comparison_rows:
                pd.DataFrame(treatment_comparison_rows).to_csv(
                    os.path.join(output_dir, "treatment_comparison.csv"), index=False, encoding='utf-8-sig')

                try:
                    from visualization import plot_mfi_bar_chart
                    mfi_marker_map = cfg.get('fluorescence', {}).get('marker_map', {})
                    mfi_cofactor = cfg.get('fluorescence', {}).get('cofactor', 150)
                    mfi_chart_path = os.path.join(output_dir, "mfi_bar_chart.png")
                    plot_mfi_bar_chart(treatment_comparison_rows, fluor_channels, mfi_marker_map, mfi_chart_path, cofactor=mfi_cofactor)
                except Exception as e:
                    logger.warning(f"MFI 柱状图生成失败: {e}")

        progress.progress(95, text="📊 保存结果...")

        if all_fluor_detail:
            save_fluorescence_results(output_dir, pd.DataFrame(all_fluor_detail), pd.DataFrame(all_fluor_matrix_rows))
            if len(all_fluor_matrix_rows) > 1:
                heatmap_path = os.path.join(output_dir, "fluorescence_heatmap_pct_positive.png")
                plot_fluorescence_heatmap(pd.DataFrame(all_fluor_matrix_rows), heatmap_path)

        if all_comparison_rows:
            pd.DataFrame(all_comparison_rows).to_csv(
                os.path.join(output_dir, "group_comparison.csv"), index=False, encoding='utf-8-sig')

        if all_sensitivity_data:
            sens_rows = []
            for ch, data_list in all_sensitivity_data.items():
                for row in data_list:
                    row_with_ch = {'Channel': ch}
                    row_with_ch.update(row)
                    sens_rows.append(row_with_ch)
            pd.DataFrame(sens_rows).to_csv(
                os.path.join(output_dir, "threshold_sensitivity.csv"), index=False, encoding='utf-8-sig')

        save_results(output_dir, pd.DataFrame(all_gating_rows), best_params, study)

        results_for_report = {
            'best_params': best_params,
            'gating_rows': all_gating_rows,
            'fluor_detail': all_fluor_detail,
            'fluor_matrix': all_fluor_matrix_rows,
            'comparison_rows': all_comparison_rows,
            'sensitivity_data': all_sensitivity_data,
            'fluor_channels': fluor_channels,
            'treatment_groups': block_names,
            'treatment_file_map': treatment_file_map,
            'experiment_purpose': st.session_state.get('experiment_purpose', ''),
            'treatment_comparison_rows': treatment_comparison_rows,
            'comparison_mode': st.session_state.get('comparison_mode', 'none'),
            'block_assignments': block_assignments,
        }
        report_path = generate_report(results_for_report, cfg, output_dir)

        progress.progress(100, text="✅ 分析完成！")

    results = {
        'best_params': best_params,
        'gating_rows': all_gating_rows,
        'fluor_detail': all_fluor_detail,
        'fluor_matrix': all_fluor_matrix_rows,
        'comparison_rows': all_comparison_rows,
        'sensitivity_data': all_sensitivity_data,
        'fluor_channels': fluor_channels,
        'channels': channels,
        'output_dir': output_dir,
        'fcs_files': fcs_files,
        'control_thresholds': control_thresholds,
        'treatment_groups': block_names,
        'treatment_file_map': treatment_file_map,
        'experiment_purpose': st.session_state.get('experiment_purpose', ''),
        'treatment_comparison_rows': treatment_comparison_rows,
        'comparison_mode': st.session_state.get('comparison_mode', 'none'),
        'block_assignments': block_assignments,
        'gating_strategy': st.session_state.get('gating_strategy', 'standard'),
    }

    st.session_state['results'] = results
    st.session_state['cfg'] = cfg
    st.session_state.step = 5
    st.rerun()


def step_results():
    results = st.session_state.get('results')
    if not results:
        st.warning("请先完成分析")
        _back_button("← 返回分析配置", 4, key="back_results_warn")
        return

    cfg = st.session_state.get('cfg', {})
    gating_rows = results['gating_rows']
    fluor_detail = results['fluor_detail']
    fluor_matrix = results['fluor_matrix']
    comparison_rows = results['comparison_rows']
    sensitivity_data = results['sensitivity_data']
    output_dir = results['output_dir']
    best_params = results['best_params']
    fluor_channels = results['fluor_channels']
    analysis_mode = st.session_state.get('analysis_mode', 'single')

    df_gating = pd.DataFrame(gating_rows)
    n_success = len([r for r in gating_rows if 'Error' not in r])
    n_total = len(gating_rows)

    mode_labels = {'single': '🎯 单通道', 'dual': '🔲 双通道', 'multi': '🌈 多通道'}

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        _render_stat_card("样本数", n_total, "FCS 文件")
    with col2:
        succ_sub = "✅ 全部成功" if n_success == n_total else "⚠️ 部分失败"
        _render_stat_card("成功率", f"{n_success}/{n_total}", succ_sub)
    with col3:
        _render_stat_card("分析通道", len(fluor_channels), mode_labels.get(analysis_mode, ""))
    with col4:
        _render_stat_card("Cofactor", f"{best_params.get('cofactor', 0):.1f}", "Optuna 最优")
    with col5:
        gating_strat = results.get('gating_strategy', 'standard')
        strat_label = "🧬 标准" if gating_strat == 'standard' else "🧹 去碎片"
        strat_sub = "GMM+马氏距离" if gating_strat == 'standard' else "宽松门控"
        _render_stat_card("门控策略", strat_label, strat_sub, "font-size:1.2rem")
    with col6:
        comp_mode = st.session_state.get('compensation_mode', 'none')
        comp_label = {"none": "无", "fcs_embedded": "FCS内嵌", "csv_upload": "CSV导入"}.get(comp_mode, "无")
        _render_stat_card("补偿", comp_label, "已应用" if comp_mode != "none" else "未使用", "font-size:1.2rem")

    st.divider()

    tab_report, tab_gating, tab_fluor, tab_compare, tab_sensitivity, tab_images, tab_download = st.tabs(
        ["📝 分析报告", "🚪 画门汇总", "🔬 荧光分析", "📊 组间比较", "📈 敏感性分析", "🖼️ 图表浏览", "💾 下载结果"])

    with tab_report:
        report_path = os.path.join(output_dir, "analysis_report.txt")
        if os.path.exists(report_path):
            with open(report_path, 'r', encoding='utf-8') as f:
                report_text = f.read()
            st.text_area("分析报告", report_text, height=600, key="report_view", label_visibility="collapsed")
            with open(report_path, 'rb') as f:
                st.download_button("📥 下载报告 (TXT)", f.read(), file_name="analysis_report.txt", mime="text/plain")
        else:
            st.info("报告未生成")

    with tab_gating:
        st.subheader("画门汇总")
        if not df_gating.empty:
            st.dataframe(df_gating, use_container_width=True, hide_index=True)
            if 'Live_Pct_of_Total' in df_gating.columns:
                numeric_cols = df_gating.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    st.markdown("#### 统计摘要")
                    st.dataframe(df_gating[numeric_cols].describe().round(2), use_container_width=True)

        optuna_path = os.path.join(output_dir, "optuna_diagnostics.png")
        if os.path.exists(optuna_path):
            st.markdown("#### Optuna 寻优诊断")
            st.image(optuna_path, use_container_width=True)

    with tab_fluor:
        st.subheader("荧光通道分析")
        if fluor_detail:
            df_fluor = pd.DataFrame(fluor_detail)
            st.dataframe(df_fluor, use_container_width=True, hide_index=True)

            st.markdown("#### 各通道阳性率概览")
            for ch in fluor_channels:
                ch_rows = [r for r in fluor_detail if r.get('Channel') == ch]
                if ch_rows:
                    marker = ch_rows[0].get('Marker', ch)
                    pct = ch_rows[0].get('Pct_Positive', np.nan)
                    status = ch_rows[0].get('Gating_Status', '')
                    thresh = ch_rows[0].get('Threshold', np.nan)
                    pct_str = f"{pct:.1f}%" if isinstance(pct, (int, float)) and not np.isnan(pct) else "N/A"
                    thresh_str = f"{thresh:.3f}" if isinstance(thresh, (int, float)) and not np.isnan(thresh) else "N/A"
                    color = "#28a745" if (isinstance(pct, float) and pct > 50) else "#ffc107" if (isinstance(pct, float) and pct > 10) else "#dc3545"
                    st.markdown(
                        f'<div class="stat-card" style="display:inline-block;margin:8px;min-width:180px;">'
                        f'<div class="label">{marker}</div>'
                        f'<div class="value" style="color:{color};font-size:1.4rem;">{pct_str}</div>'
                        f'<div class="sub">阈值={thresh_str} | {status}</div></div>',
                        unsafe_allow_html=True)
        else:
            st.info("无荧光分析结果")

        if fluor_matrix:
            df_matrix = pd.DataFrame(fluor_matrix)
            st.markdown("#### 阳性率矩阵")
            st.dataframe(df_matrix, use_container_width=True, hide_index=True)
            if len(fluor_matrix) > 1:
                heatmap_path = os.path.join(output_dir, "fluorescence_heatmap_pct_positive.png")
                if os.path.exists(heatmap_path):
                    st.image(heatmap_path, use_container_width=True)

    with tab_compare:
        st.subheader("阈值对照比较")
        st.caption("阈值对照（Unstained/FMO/Isotype等）vs 实验组的比较，用于验证阳性信号")
        if comparison_rows:
            df_comp = pd.DataFrame(comparison_rows)
            display_cols = ['File', 'Channel', 'Marker', 'Control_Type', 'Primary_Method', 'Threshold',
                           'Pct_Positive_Control', 'Pct_Positive_Experimental', 'Delta_Pct_Positive',
                           'MFI_Ratio', 'Staining_Index', 'Cohens_d', 'KS_pValue']
            existing_cols = [c for c in display_cols if c in df_comp.columns]
            st.dataframe(df_comp[existing_cols], use_container_width=True, hide_index=True)

            st.markdown("#### 关键指标解读")
            for _, row in df_comp.iterrows():
                marker = row.get('Marker', row.get('Channel', ''))
                delta = row.get('Delta_Pct_Positive', np.nan)
                mfi_ratio = row.get('MFI_Ratio', np.nan)
                si = row.get('Staining_Index', np.nan)
                ks_p = row.get('KS_pValue', np.nan)

                if not np.isnan(delta) if isinstance(delta, float) else False:
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        color = "#28a745" if delta > 10 else "#ffc107" if delta > 0 else "#dc3545"
                        _render_stat_card(f"{marker} Δ%Pos", f"{delta:.1f}%", value_style=f"color:{color}")
                    with col_b:
                        _render_stat_card("MFI 倍数", f"{mfi_ratio:.2f}×")
                    with col_c:
                        si_color = "#28a745" if si > 2 else "#ffc107" if si > 1 else "#dc3545"
                        _render_stat_card("染色指数", f"{si:.2f}", value_style=f"color:{si_color}")
                    with col_d:
                        sig = "p<0.001" if ks_p < 0.001 else f"p={ks_p:.3f}"
                        _render_stat_card("KS 检验", sig, value_style="font-size:1.2rem")

                    if isinstance(delta, float) and delta > 10:
                        st.success(f"✅ **{marker}**: 实验组阳性率显著高于对照组 (Δ={delta:.1f}%)")
                    elif isinstance(delta, float) and delta > 0:
                        st.warning(f"⚠️ **{marker}**: 实验组阳性率略高于对照组 (Δ={delta:.1f}%)，建议结合染色指数和 KS 检验综合判断")
                    elif isinstance(delta, float):
                        st.error(f"❌ **{marker}**: 实验组与对照组阳性率无显著差异 (Δ={delta:.1f}%)")
        else:
            st.info("未启用阈值对照或无比较结果")

        st.divider()

        st.subheader("实验组间比较")
        treatment_comp_rows = results.get('treatment_comparison_rows', [])
        comp_mode = results.get('comparison_mode', 'none')
        block_assignments_res = results.get('block_assignments', {})
        if treatment_comp_rows:
            mode_labels = {
                'qc_gating': '基于质控对照画门',
                'bio_only': '仅区块内组间比较',
                'both': '两者都做',
            }
            st.caption(f"比较方式: {mode_labels.get(comp_mode, comp_mode)} | 区块数: {len(block_assignments_res)}")

            df_tcomp = pd.DataFrame(treatment_comp_rows)
            t_display_cols = ['Block', 'Group_A', 'Group_B', 'Channel', 'Marker', 'Threshold',
                             'Pct_Positive_A', 'Pct_Positive_B', 'Delta_Pct_Positive',
                             'MFI_A', 'MFI_B', 'MFI_Ratio', 'Staining_Index', 'Cohens_d', 'KS_pValue']
            t_existing = [c for c in t_display_cols if c in df_tcomp.columns]
            st.dataframe(df_tcomp[t_existing], use_container_width=True, hide_index=True)

            unique_blocks = df_tcomp['Block'].unique() if 'Block' in df_tcomp.columns else []
            for block_name in unique_blocks:
                block_rows = df_tcomp[df_tcomp['Block'] == block_name] if 'Block' in df_tcomp.columns else df_tcomp
                st.markdown(f"#### 📦 {block_name}")

                for _, row in block_rows.iterrows():
                    ga = row.get('Group_A', '')
                    gb = row.get('Group_B', '')
                    marker = row.get('Marker', row.get('Channel', ''))
                    delta = row.get('Delta_Pct_Positive', np.nan)
                    mfi_ratio = row.get('MFI_Ratio', np.nan)
                    si = row.get('Staining_Index', np.nan)
                    cohens_d = row.get('Cohens_d', np.nan)
                    ks_p = row.get('KS_pValue', np.nan)

                    has_delta = isinstance(delta, (int, float)) and not np.isnan(delta)
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        if has_delta:
                            color = "#28a745" if delta > 10 else "#ffc107" if delta > 0 else "#dc3545"
                            _render_stat_card(f"{ga}→{gb} Δ%Pos", f"{delta:.1f}%", value_style=f"color:{color}")
                        else:
                            _render_stat_card(f"{ga}→{gb}", "无阈值", value_style="font-size:0.9rem")
                    with col_b:
                        if isinstance(mfi_ratio, float) and not np.isnan(mfi_ratio):
                            _render_stat_card("MFI 倍数", f"{mfi_ratio:.2f}×")
                    with col_c:
                        if isinstance(si, float) and not np.isnan(si):
                            si_color = "#28a745" if si > 2 else "#ffc107" if si > 1 else "#dc3545"
                            _render_stat_card("染色指数", f"{si:.2f}", value_style=f"color:{si_color}")
                        elif isinstance(cohens_d, float) and not np.isnan(cohens_d):
                            d_color = "#28a745" if abs(cohens_d) > 0.8 else "#ffc107" if abs(cohens_d) > 0.5 else "#dc3545"
                            _render_stat_card("Cohen's d", f"{cohens_d:.2f}", value_style=f"color:{d_color}")
                    with col_d:
                        if isinstance(ks_p, float) and not np.isnan(ks_p):
                            sig = "p<0.001" if ks_p < 0.001 else f"p={ks_p:.3f}"
                            _render_stat_card("KS 检验", sig, value_style="font-size:1.2rem")

                    if has_delta:
                        if delta > 10:
                            st.success(f"✅ **{marker}** ({ga} → {gb}): 阳性率显著升高 (Δ={delta:.1f}%)")
                        elif delta > 0:
                            st.warning(f"⚠️ **{marker}** ({ga} → {gb}): 阳性率略升高 (Δ={delta:.1f}%)，建议结合染色指数和 KS 检验综合判断")
                        elif delta < -10:
                            st.info(f"ℹ️ **{marker}** ({ga} → {gb}): 阳性率显著降低 (Δ={delta:.1f}%)")
                        elif delta < 0:
                            st.warning(f"⚠️ **{marker}** ({ga} → {gb}): 阳性率略降低 (Δ={delta:.1f}%)")
                        else:
                            st.error(f"❌ **{marker}** ({ga} → {gb}): 阳性率无差异 (Δ={delta:.1f}%)")
                    else:
                        if not np.isnan(mfi_ratio) if isinstance(mfi_ratio, float) else False:
                            if mfi_ratio > 2:
                                st.success(f"✅ **{marker}** ({ga} → {gb}): MFI 显著升高 ({mfi_ratio:.2f}×)")
                            elif mfi_ratio > 1:
                                st.warning(f"⚠️ **{marker}** ({ga} → {gb}): MFI 略升高 ({mfi_ratio:.2f}×)")
                            else:
                                st.error(f"❌ **{marker}** ({ga} → {gb}): MFI 无升高 ({mfi_ratio:.2f}×)")
        else:
            if comp_mode == 'none':
                st.info("💡 未配置实验组间比较。如需比较，请在实验配置步骤中添加区块并选择比较方式。")
            else:
                st.info("区块内组间比较无结果（可能区块内不足 2 个样品或数据不足）")

        mfi_chart_path = os.path.join(output_dir, "mfi_bar_chart.png")
        if os.path.exists(mfi_chart_path):
            st.divider()
            st.subheader("MFI 柱状图")
            st.image(mfi_chart_path, use_container_width=True)

    with tab_sensitivity:
        st.subheader("阈值敏感性分析")
        if sensitivity_data:
            sens_rows = []
            for ch, data_list in sensitivity_data.items():
                for row in data_list:
                    row_with_ch = {'Channel': ch}
                    row_with_ch.update(row)
                    sens_rows.append(row_with_ch)
            if sens_rows:
                st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

            st.markdown("#### 敏感性评估")
            for ch, data_list in sensitivity_data.items():
                if data_list:
                    pct_values = [d.get('Pct_Positive', np.nan) for d in data_list]
                    valid_pcts = [p for p in pct_values if isinstance(p, (int, float)) and not np.isnan(p)]
                    if valid_pcts:
                        spread = max(valid_pcts) - min(valid_pcts)
                        if spread > 20:
                            st.warning(f"⚠️ **{ch}**: 阳性率波动 {spread:.1f}%，阈值选择对结果影响较大")
                        else:
                            st.success(f"✅ **{ch}**: 阳性率波动 {spread:.1f}%，结果较为稳健")

            for img_path in sorted(glob.glob(os.path.join(output_dir, "threshold_sensitivity_*.png"))):
                st.image(img_path, use_container_width=True)
        else:
            st.info("未启用敏感性扫描或无数据")

    with tab_images:
        st.subheader("图表浏览")
        image_categories = {
            "🚪 单细胞门": "singlet_gate_*.png",
            "🧬 活细胞门": "gating_result_*.png",
            "🔬 荧光面板": "fluorescence_panel_*.png",
            "📊 组间比较": "group_comparison_*.png",
            "📈 MFI 柱状图": "mfi_bar_chart_*.png",
            "📉 敏感性分析": "threshold_sensitivity_*.png",
        }
        for cat_name, pattern in image_categories.items():
            images = sorted(glob.glob(os.path.join(output_dir, pattern)))
            if images:
                with st.expander(f"{cat_name} ({len(images)} 张)"):
                    for img_path in images:
                        st.markdown(f"**{os.path.basename(img_path)}**")
                        st.image(img_path, use_container_width=True)

    with tab_download:
        st.subheader("下载结果")

        st.markdown("#### 📝 报告文件")
        report_path = os.path.join(output_dir, "analysis_report.txt")
        if os.path.exists(report_path):
            with open(report_path, 'rb') as f:
                st.download_button("📥 analysis_report.txt", f.read(), file_name="analysis_report.txt", mime="text/plain")

        st.markdown("#### 📊 CSV 数据表")
        csv_files = sorted(glob.glob(os.path.join(output_dir, "*.csv")))
        if csv_files:
            for csv_path in csv_files:
                fname = os.path.basename(csv_path)
                with open(csv_path, 'rb') as f:
                    st.download_button(f"📥 {fname}", f.read(), file_name=fname, mime='text/csv')
        else:
            st.info("无 CSV 文件")

        st.markdown("#### 🖼️ 图表文件")
        png_files = sorted(glob.glob(os.path.join(output_dir, "*.png")))
        if png_files:
            for png_path in png_files:
                fname = os.path.basename(png_path)
                with open(png_path, 'rb') as f:
                    st.download_button(f"📥 {fname}", f.read(), file_name=fname, mime='image/png')
        else:
            st.info("无图表文件")

        st.markdown("#### 📦 全部结果打包")
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            for csv_path in glob.glob(os.path.join(output_dir, "*.csv")):
                zf.write(csv_path, os.path.basename(csv_path))
            for png_path in glob.glob(os.path.join(output_dir, "*.png")):
                zf.write(png_path, os.path.basename(png_path))
            for txt_path in glob.glob(os.path.join(output_dir, "*.txt")):
                zf.write(txt_path, os.path.basename(txt_path))
        zip_buf.seek(0)
        st.download_button("📦 下载全部 (ZIP)", zip_buf.read(), file_name="facs_results.zip", mime="application/zip")

    st.divider()
    col_new, col_reconfig = st.columns(2)
    with col_new:
        if st.button("🔄 开始新分析", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    with col_reconfig:
        if st.button("⚙️ 重新配置", use_container_width=True):
            st.session_state.step = 4
            st.session_state.pop('results', None)
            st.rerun()


def main():
    init_session_state()

    st.markdown("""
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:1rem;">
        <h1 style="margin:0; font-size:1.8rem;">🚪 GateMate</h1>
        <span style="color:#999; font-size:0.85rem;">v{}</span>
    </div>
    """.format(VERSION), unsafe_allow_html=True)

    render_step_bar()
    st.divider()

    step = st.session_state.step

    if step == 0:
        step_upload()
    elif step == 1:
        step_parse()
    elif step == 2:
        step_experiment()
    elif step == 3:
        step_analysis_mode()
    elif step == 4:
        step_analysis_config()
    elif step == 5:
        step_results()


if __name__ == "__main__":
    main()
