import os
import re
import logging
import numpy as np
import pandas as pd
import fcsparser

logger = logging.getLogger('FACS.io')


def _sanitize_column_names(df):
    """
    清洗 DataFrame 列名：去除空字节、不可打印字符、前后空格
    ★ 解决 Beckman CytoFLEX FCS 文件列名带 \x00 隐藏字符的问题
    """
    new_columns = {}
    for col in df.columns:
        if isinstance(col, bytes):
            new_col = col.decode('utf-8', errors='replace')
        else:
            new_col = str(col)
        new_col = new_col.replace('\x00', '')
        new_col = ''.join(c for c in new_col if c.isprintable() or c in ' \t')
        new_col = new_col.strip()
        new_columns[col] = new_col

    # 检查清洗后是否有重复列名
    cleaned_names = list(new_columns.values())
    if len(cleaned_names) != len(set(cleaned_names)):
        logger.warning("列名清洗后发现重复，将添加后缀区分")
        seen = {}
        for old_col in list(new_columns.keys()):
            name = new_columns[old_col]
            if name in seen:
                seen[name] += 1
                new_name = f"{name}_{seen[name]}"
                new_columns[old_col] = new_name
                logger.warning(f"  列 {repr(old_col)} 重命名为 {new_name}")
            else:
                seen[name] = 0

    return df.rename(columns=new_columns)


def _extract_channel_meta(meta, df_columns):
    """
    从 FCS 元数据中提取通道映射，并以 DataFrame 实际列名为 key
    ★ 关键改进：以 df_columns 为基准构建，确保 100% 对齐
    """
    n_channels = int(meta.get('$PAR', 0))

    # 第一步：从 meta 中构建 lookup（以 cleaned display_name 和 system_name 为 key）
    meta_lookup = {}
    for i in range(1, n_channels + 1):
        raw_sys = meta.get(f'$P{i}N', '')
        raw_marker = meta.get(f'$P{i}S', '')

        # 清洗
        if isinstance(raw_sys, bytes):
            raw_sys = raw_sys.decode('utf-8', errors='replace')
        if isinstance(raw_marker, bytes):
            raw_marker = raw_marker.decode('utf-8', errors='replace')

        sys_name = raw_sys.replace('\x00', '').strip()
        marker_name = raw_marker.replace('\x00', '').strip()
        display_name = marker_name if marker_name else sys_name
        display_name = display_name.replace('\x00', '').strip()
        display_name = ''.join(c for c in display_name if c.isprintable() or c in ' \t').strip()
        sys_name = ''.join(c for c in sys_name if c.isprintable() or c in ' \t').strip()
        marker_name = ''.join(c for c in marker_name if c.isprintable() or c in ' \t').strip()

        info = {'system': sys_name, 'marker': marker_name}

        # 用多种 key 注册，增加匹配概率
        if display_name:
            meta_lookup[display_name] = info
        if sys_name and sys_name != display_name:
            meta_lookup[sys_name] = info

    # 第二步：以 DataFrame 实际列名为准，构建 channel_meta
    channel_meta = {}
    for col in df_columns:
        if col in meta_lookup:
            channel_meta[col] = meta_lookup[col]
        else:
            # 尝试大小写不敏感匹配
            found = False
            for key, val in meta_lookup.items():
                if key.lower() == col.lower():
                    channel_meta[col] = val
                    found = True
                    break
            if not found:
                # 实在找不到，用列名本身作为系统名
                channel_meta[col] = {'system': col, 'marker': ''}

    return channel_meta


def find_channel(columns, channel_meta, patterns_cfg):
    """
    智能通道匹配：双重映射 + 多层级匹配
    优先匹配系统名(防止用户改名干扰)，其次匹配显示名，支持正则
    """
    if isinstance(patterns_cfg, list):
        patterns_cfg = {'exact': patterns_cfg, 'regex': []}

    exact_patterns = patterns_cfg.get('exact', [])
    regex_patterns = patterns_cfg.get('regex', [])

    # 层级 1: 精确匹配系统名 ($PnN)
    for p in exact_patterns:
        for col in columns:
            meta = channel_meta.get(col, {})
            if meta.get('system', '').lower() == p.lower():
                return col

    # 层级 2: 精确匹配显示名 (列名)
    for p in exact_patterns:
        for col in columns:
            if p.lower() == col.lower():
                return col

    # 层级 3: 正则匹配系统名
    for regex in regex_patterns:
        try:
            pattern = re.compile(regex)
            for col in columns:
                meta = channel_meta.get(col, {})
                if pattern.match(meta.get('system', '')):
                    return col
        except re.error:
            logger.warning(f"正则表达式错误: {regex}")

    # 层级 4: 正则匹配显示名
    for regex in regex_patterns:
        try:
            pattern = re.compile(regex)
            for col in columns:
                if pattern.match(col):
                    return col
        except re.error:
            pass

    # 层级 5: 模糊包含匹配
    for p in exact_patterns:
        base = p.split('-')[0].lower()
        base = base.replace('a', '').replace('h', '').replace('w', '')
        if not base:
            continue
        for col in columns:
            meta = channel_meta.get(col, {})
            if base in meta.get('system', '').lower() or base in col.lower():
                return col

    return None


def discover_fluorescence_channels(df, scatter_channels, fsc_h_col, fsc_w_col, channel_meta, cfg):
    """
    自动发现荧光通道：排除散射门通道、非-A 后缀通道、Time 等非荧光通道
    """
    fluor_cfg = cfg.get('fluorescence', {})
    suffix = fluor_cfg.get('channel_suffix', '-A')

    exclude = set(scatter_channels)
    if fsc_h_col:
        exclude.add(fsc_h_col)
    if fsc_w_col:
        exclude.add(fsc_w_col)

    # 排除基于系统名的散射通道
    exclude_system_bases = {'fsc', 'ssc', 'fs', 'ss'}
    for col in df.columns:
        meta = channel_meta.get(col, {})
        sys_base = meta.get('system', '').split('-')[0].lower()
        if sys_base in exclude_system_bases:
            exclude.add(col)

    # 排除 -H / -W / -Width 版本及 Time/Event 等
    for col in df.columns:
        if col.endswith('-H') or col.endswith('-W') or col.endswith('-Width'):
            exclude.add(col)
        if any(kw in col.lower() for kw in ['time', 'event', 'sample', 'acquisition']):
            exclude.add(col)
        meta = channel_meta.get(col, {})
        if any(kw in meta.get('system', '').lower() for kw in ['time', 'event']):
            exclude.add(col)

    fluor_channels = [col for col in df.columns if col.endswith(suffix) and col not in exclude]
    return sorted(fluor_channels)


def load_fcs(filepath, fsc_patterns, ssc_patterns, fsc_h_patterns=None, fsc_w_patterns=None):
    """读取 FCS 文件，提取元数据并建立智能映射，返回全部列"""
    filename = os.path.basename(filepath)
    logger.debug(f"正在读取: {filename}")
    try:
        meta, data = fcsparser.parse(filepath, reformat_meta=True)
    except Exception as e:
        logger.error(f"{filename}: FCS 文件解析失败 - {e}")
        raise

    # ★ 清洗列名
    data = _sanitize_column_names(data)

    logger.debug(f"{filename}: 原始事件数 = {len(data)}, 原始列数 = {len(data.columns)}")
    logger.debug(f"{filename}: 清洗后列名 = {list(data.columns)}")

    # ★ 核心修复：以 DataFrame 实际列名为基准构建 channel_meta
    channel_meta = _extract_channel_meta(meta, data.columns)

    # 验证对齐
    for col in data.columns:
        if col not in channel_meta:
            logger.warning(f"{filename}: 列 '{col}' 未在 channel_meta 中找到，已自动补全")

    # ★ 智能匹配 FSC/SSC
    fsc_col = find_channel(data.columns, channel_meta, fsc_patterns)
    ssc_col = find_channel(data.columns, channel_meta, ssc_patterns)

    if not fsc_col or not ssc_col:
        available = list(data.columns[:40])
        sys_names = [channel_meta.get(c, {}).get('system', '?') for c in available]
        logger.error(f"{filename}: 未找到 FSC/SSC 通道！")
        logger.error(f"  可用显示名: {available}")
        logger.error(f"  可用系统名: {sys_names}")
        logger.error(f"  FSC 匹配规则: {fsc_patterns}")
        logger.error(f"  SSC 匹配规则: {ssc_patterns}")
        raise ValueError(f"未找到 FSC/SSC 通道！请检查 config.yaml 中的 channel_patterns")

    # ★ 安全校验：确认找到的列名确实存在于 DataFrame 中
    for col_name, label in [(fsc_col, 'FSC'), (ssc_col, 'SSC')]:
        if col_name not in data.columns:
            logger.error(f"{filename}: {label} 通道 '{col_name}' 匹配成功但不在 DataFrame 中！")
            logger.error(f"  DataFrame 实际列: {list(data.columns)}")
            raise KeyError(f"{label}通道 '{col_name}' 匹配成功但不在 DataFrame 中")

    fsc_h_col = find_channel(data.columns, channel_meta, fsc_h_patterns) if fsc_h_patterns else None
    fsc_w_col = find_channel(data.columns, channel_meta, fsc_w_patterns) if fsc_w_patterns else None

    # ★ 构建通道信息日志（使用 .get() 防御性编程）
    fsc_sys = channel_meta.get(fsc_col, {}).get('system', '')
    ssc_sys = channel_meta.get(ssc_col, {}).get('system', '')

    channel_info = f"FSC=[{fsc_col}"
    if fsc_sys and fsc_sys != fsc_col:
        channel_info += f" (Sys:{fsc_sys})"
    channel_info += f"], SSC=[{ssc_col}"
    if ssc_sys and ssc_sys != ssc_col:
        channel_info += f" (Sys:{ssc_sys})"
    if fsc_h_col:
        channel_info += f", FSC-H=[{fsc_h_col}]"
    else:
        channel_info += ", FSC-H=[未找到]"
    if fsc_w_col:
        channel_info += f", FSC-W=[{fsc_w_col}]"
    else:
        channel_info += ", FSC-W=[未找到]"

    logger.info(f"🔍 {filename}: 匹配通道 → {channel_info}")

    channels = [fsc_col, ssc_col]

    # 保留所有列，只基于 FSC/SSC 过滤行
    df = data.copy()

    # 仅对 FSC/SSC 去除 Inf/NaN
    df[channels] = df[channels].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=channels)

    # 异常值过滤 (仅 FSC/SSC)
    for ch in channels:
        n_before = len(df)
        low, high = np.percentile(df[ch], [0.5, 99.5])
        df = df[(df[ch] >= low) & (df[ch] <= high)]
        Q1, Q3 = np.percentile(df[ch], [25, 75])
        IQR = Q3 - Q1
        df = df[(df[ch] >= Q1 - 3 * IQR) & (df[ch] <= Q3 + 3 * IQR)]
        n_after = len(df)
        if n_before > n_after:
            logger.debug(f"{filename}: {ch} 异常值过滤 → {n_before} → {n_after}")

    logger.info(f"📊 {filename}: 有效事件数 = {len(df)} (原始 {len(data)})")

    return df.reset_index(drop=True), channels, fsc_h_col, fsc_w_col, channel_meta


def save_results(output_dir, df_summary, best_params, study):
    logger = logging.getLogger('FACS.io')
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "gating_summary.csv")
    df_summary.to_csv(csv_path, index=False, encoding='utf-8-sig')
    logger.info(f"💾 汇总表已保存: {csv_path}")

    params_path = os.path.join(output_dir, "best_params.txt")
    best_trial = study.best_trial
    with open(params_path, 'w', encoding='utf-8') as f:
        f.write("Optuna Best Parameters (BIC minimized)\n")
        f.write("=" * 40 + "\n")
        for k, v in best_params.items():
            if isinstance(v, float):
                f.write(f"{k}: {v:.4f}\n")
            else:
                f.write(f"{k}: {v}\n")
        f.write(f"\nBIC: {study.best_value:.1f}\n")
        if 'silhouette' in best_trial.user_attrs:
            f.write(f"Silhouette: {best_trial.user_attrs['silhouette']:.4f}\n")
    logger.info(f"💾 最佳参数已保存: {params_path}")


def save_fluorescence_results(output_dir, fluor_detail, fluor_matrix):
    """保存荧光分析结果：长格式详情表 + 宽格式矩阵"""
    logger = logging.getLogger('FACS.io')
    detail_path = os.path.join(output_dir, "fluorescence_detail.csv")
    fluor_detail.to_csv(detail_path, index=False, encoding='utf-8-sig')
    logger.info(f"💾 荧光详情表已保存: {detail_path}")

    matrix_path = os.path.join(output_dir, "fluorescence_matrix_pct_positive.csv")
    fluor_matrix.to_csv(matrix_path, index=False, encoding='utf-8-sig')
    logger.info(f"💾 荧光阳性率矩阵已保存: {matrix_path}")


def extract_spillover_matrix(filepath):
    """从 FCS 文件元数据中提取内嵌的 spillover (补偿) 矩阵"""
    try:
        meta, _ = fcsparser.parse(filepath, reformat_meta=True)
    except Exception as e:
        logger.warning(f"无法读取 FCS 元数据以提取补偿矩阵: {e}")
        return None, None

    spillover_str = meta.get('$SPILLOVER', None)
    if spillover_str is None:
        logger.info("FCS 文件中未找到 $SPILLOVER 关键字")
        return None, None

    if isinstance(spillover_str, bytes):
        spillover_str = spillover_str.decode('utf-8', errors='replace')

    parts = spillover_str.strip().split(',')
    try:
        n = int(parts[0])
        channel_names = [p.strip().replace('\x00', '') for p in parts[1:n+1]]
        values = [float(v) for v in parts[n+1:]]
        if len(values) != n * n:
            logger.warning(f"补偿矩阵维度不匹配: 期望 {n*n} 个值, 实际 {len(values)}")
            return None, None
        matrix = np.array(values).reshape(n, n)
        logger.info(f"✅ 成功提取 {n}×{n} 补偿矩阵, 通道: {channel_names}")
        return channel_names, matrix
    except (ValueError, IndexError) as e:
        logger.warning(f"解析 $SPILLOVER 失败: {e}")
        return None, None


def load_compensation_csv(csv_path, fluor_channels):
    """从 CSV 文件加载补偿矩阵，自动匹配通道名"""
    try:
        df = pd.read_csv(csv_path, index_col=0, encoding='utf-8-sig')
    except Exception as e:
        logger.warning(f"读取补偿 CSV 失败: {e}")
        return None, None

    csv_channels = [str(c).strip().replace('\x00', '') for c in df.columns]
    matrix = df.values.astype(float)

    matched_indices = []
    matched_channels = []
    for fc in fluor_channels:
        for i, cc in enumerate(csv_channels):
            if fc == cc or fc.lower() == cc.lower():
                matched_indices.append(i)
                matched_channels.append(fc)
                break

    if not matched_indices:
        logger.warning("CSV 补偿矩阵通道名与荧光通道无匹配")
        return None, None

    sub_matrix = matrix[np.ix_(matched_indices, matched_indices)]
    logger.info(f"✅ 从 CSV 加载 {len(matched_channels)}×{len(matched_channels)} 补偿矩阵")
    return matched_channels, sub_matrix


def apply_compensation(df, fluor_channels, comp_channels, comp_matrix):
    """对 DataFrame 应用补偿矩阵"""
    common = [ch for ch in comp_channels if ch in df.columns and ch in fluor_channels]
    if not common:
        logger.warning("补偿通道与数据列无交集，跳过补偿")
        return df

    idx_map = {ch: i for i, ch in enumerate(comp_channels)}
    common_idx = [idx_map[ch] for ch in common]
    sub_matrix = comp_matrix[np.ix_(common_idx, common_idx)]

    values = df[common].values.astype(float)
    compensated = values @ np.linalg.inv(sub_matrix)
    df_comp = df.copy()
    df_comp[common] = compensated

    logger.info(f"✅ 已对 {len(common)} 个通道应用补偿")
    return df_comp
