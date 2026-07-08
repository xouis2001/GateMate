import time
import logging
import numpy as np
import optuna
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from scipy.stats import chi2, norm
import pandas as pd

from config import get_channel_patterns

logger = logging.getLogger('FACS.core')

MAD_TO_SD_FACTOR = 1.4826
RANDOM_SEED = 42
GMM_N_INIT = 3
GMM_MAX_ITER = 200
GMM_TOL = 1e-3
FAILED_TRIAL_BIC = 1e10
IMBALANCE_RATIO_THRESHOLD = 0.003
IMBALANCE_BIC_PENALTY = 5000
SILHOUETTE_SAMPLE_CAP = 5000
DECISION_BOUNDARY_GRID_POINTS = 2000
DECISION_BOUNDARY_TOLERANCE = 0.1
SI_MIN_EVENTS = 10
SI_GRID_SIZE = 500


def _fit_gmm_with_fallback(n_components, X, covariance_type='full', random_state=RANDOM_SEED,
                            n_init=GMM_N_INIT, max_iter=GMM_MAX_ITER, tol=GMM_TOL):
    try:
        gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                              random_state=random_state, init_params='kmeans', n_init=n_init,
                              max_iter=max_iter, tol=tol)
        gmm.fit(X)
    except OSError:
        gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                              random_state=random_state, init_params='random', n_init=n_init,
                              max_iter=max_iter, tol=tol)
        gmm.fit(X)
    return gmm


def arcsinh_transform(df, cofactor):
    return np.arcsinh(df / cofactor)


# ============================================================
# 散射门相关函数
# ============================================================

def apply_singlet_gate(df, fsc_col, fsc_h_col, cfg, fsc_w_col=None):
    singlet_cfg = cfg['singlet_gate']
    cofactor = singlet_cfg['cofactor']
    n_mad = singlet_cfg['n_mad']

    df_trans = arcsinh_transform(df[[fsc_col, fsc_h_col]], cofactor)
    df_trans = df_trans.replace([np.inf, -np.inf], np.nan).dropna()

    ratio = df_trans[fsc_col] / df_trans[fsc_h_col]
    median_ratio = ratio.median()
    mad = np.median(np.abs(ratio - median_ratio)) * MAD_TO_SD_FACTOR

    lower_bound = median_ratio - n_mad * mad
    upper_bound = median_ratio + n_mad * mad

    is_singlet_ah = (ratio >= lower_bound) & (ratio <= upper_bound)

    singlet_pct_ah = is_singlet_ah.mean() * 100
    doublet_pct_ah = 100 - singlet_pct_ah
    logger.info(f"🚪 FSC-A/FSC-H 门: {singlet_pct_ah:.2f}% 为单细胞, 排除 {doublet_pct_ah:.2f}% 双联体")

    is_singlet_aw = None
    w_median_ratio = None
    w_lower_bound = None
    w_upper_bound = None

    if fsc_w_col and fsc_w_col in df.columns:
        df_trans_w = arcsinh_transform(df[[fsc_col, fsc_w_col]], cofactor)
        df_trans_w = df_trans_w.replace([np.inf, -np.inf], np.nan).dropna()

        ratio_w = df_trans_w[fsc_col] / df_trans_w[fsc_w_col]
        w_median_ratio = ratio_w.median()
        mad_w = np.median(np.abs(ratio_w - w_median_ratio)) * MAD_TO_SD_FACTOR

        w_lower_bound = w_median_ratio - n_mad * mad_w
        w_upper_bound = w_median_ratio + n_mad * mad_w

        is_singlet_aw = (ratio_w >= w_lower_bound) & (ratio_w <= w_upper_bound)

        singlet_pct_aw = is_singlet_aw.mean() * 100
        doublet_pct_aw = 100 - singlet_pct_aw
        logger.info(f"🚪 FSC-A/FSC-W 门: {singlet_pct_aw:.2f}% 为单细胞, 排除 {doublet_pct_aw:.2f}% 双联体")

        is_singlet = is_singlet_ah & is_singlet_aw
        combined_pct = is_singlet.mean() * 100
        logger.info(f"🚪 组合单细胞门: {combined_pct:.2f}% 为单细胞 (A/H ∩ A/W)")
    else:
        is_singlet = is_singlet_ah

    singlet_pct = is_singlet.mean() * 100
    doublet_pct = 100 - singlet_pct
    logger.info(f"🚪 最终单细胞门: {singlet_pct:.2f}% 为单细胞, 排除 {doublet_pct:.2f}% 双联体")

    df_out = df.loc[is_singlet.index[is_singlet]].copy()
    df_out['Is_Singlet'] = True
    return (df_out.reset_index(drop=True), is_singlet, ratio, median_ratio,
            lower_bound, upper_bound, cofactor,
            is_singlet_aw, w_median_ratio, w_lower_bound, w_upper_bound)


def _gate_live_cells(df, best_params, channels, cfg, fsc_w_col=None):
    fsc_p, ssc_p, fsc_h_p, fsc_w_p = get_channel_patterns(cfg)
    fsc_h_col = None
    for p in fsc_h_p:
        patterns = p if isinstance(p, list) else [p]
        for col in df.columns:
            for pat in patterns:
                if pat.lower() == col.lower():
                    fsc_h_col = col
                    break
            if fsc_h_col:
                break
        if fsc_h_col:
            break

    if fsc_w_col is None:
        fsc_w_col = None
        for p in fsc_w_p:
            patterns = p if isinstance(p, list) else [p]
            for col in df.columns:
                for pat in patterns:
                    if pat.lower() == col.lower():
                        fsc_w_col = col
                        break
                if fsc_w_col:
                    break
            if fsc_w_col:
                break

    if cfg['singlet_gate']['enabled'] and fsc_h_col and fsc_h_col in df.columns:
        df_singlet = apply_singlet_gate(df, channels[0], fsc_h_col, cfg, fsc_w_col=fsc_w_col)[0]
    else:
        df_singlet = df

    df_result, _, _ = identify_live_cluster(df_singlet, best_params, channels, cfg)
    df_live = df_result[df_result['Is_Live']].copy()
    return df_live, df_result, df_singlet


def objective(trial, df_raw, channels, cfg):
    """Optuna 目标函数 — 只用 FSC/SSC"""
    ranges = cfg['optuna_ranges']
    core = cfg['core_settings']

    cofactor = trial.suggest_float('cofactor', ranges['cofactor_min'], ranges['cofactor_max'], log=True)
    n_components = trial.suggest_int('n_components', ranges['n_components_min'], ranges['n_components_max'])
    cov_type = trial.suggest_categorical('covariance_type', ranges['covariance_types'])

    # ★ 只对 FSC/SSC 做变换
    df_trans = arcsinh_transform(df_raw[channels], cofactor)
    df_trans = df_trans.replace([np.inf, -np.inf], np.nan).dropna()

    sample_size = core['sample_size']
    if len(df_trans) > sample_size:
        X_sample = df_trans.sample(n=sample_size, random_state=RANDOM_SEED).values
    else:
        X_sample = df_trans.values

    try:
        gmm = _fit_gmm_with_fallback(n_components, X_sample, covariance_type=cov_type)
        labels = gmm.predict(X_sample)
        bic = gmm.bic(X_sample)

        unique_labels, counts = np.unique(labels, return_counts=True)
        if counts.min() / len(labels) < IMBALANCE_RATIO_THRESHOLD:
            bic += IMBALANCE_BIC_PENALTY
            logger.debug(f"Trial {trial.number}: 极端不平衡聚类，BIC 惩罚 +{IMBALANCE_BIC_PENALTY}")

        if len(unique_labels) >= 2:
            sil = silhouette_score(X_sample, labels, sample_size=min(SILHOUETTE_SAMPLE_CAP, len(X_sample)))
            trial.set_user_attr('silhouette', sil)
            logger.debug(
                f"Trial {trial.number}: cofactor={cofactor:.2f}, K={n_components}, cov={cov_type}, BIC={bic:.1f}, Sil={sil:.3f}")
        return bic
    except Exception as e:
        logger.debug(f"Trial {trial.number}: GMM 拟合失败 - {e}")
        trial.set_user_attr('error', str(e))
        return FAILED_TRIAL_BIC


def run_optuna_search(df_raw, channels, cfg):
    n_trials = cfg['core_settings']['n_trials']
    logger.info(f"🔎 开始 Optuna 寻优 (trials={n_trials}, 数据量={len(df_raw)})...")
    start_time = time.time()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda trial: objective(trial, df_raw, channels, cfg), n_trials=n_trials, show_progress_bar=True)

    elapsed = time.time() - start_time
    logger.info(f"⏱️ 寻优完成，耗时 {elapsed:.1f} 秒")
    return study


def identify_live_cluster(df_raw, best_params, channels, cfg):
    """GMM + 马氏距离识别活细胞 — 只用 FSC/SSC"""
    confidence = cfg['core_settings']['mahal_confidence']

    # ★ 只对 FSC/SSC 做变换
    df_trans = arcsinh_transform(df_raw[channels], best_params['cofactor'])
    df_trans = df_trans.replace([np.inf, -np.inf], np.nan).dropna()

    valid_idx = df_trans.index
    df_raw_aligned = df_raw.loc[valid_idx]

    gmm = _fit_gmm_with_fallback(best_params['n_components'], df_trans.values,
                                  covariance_type=best_params['covariance_type'])
    labels = gmm.predict(df_trans.values)

    unique_labels, counts = np.unique(labels, return_counts=True)
    for lbl, cnt in zip(unique_labels, counts):
        pct = cnt / len(labels) * 100
        logger.debug(f"  Cluster {lbl}: {cnt} 个点 ({pct:.1f}%), 中心={gmm.means_[lbl].round(2)}")

    fsc_col, ssc_col = channels[0], channels[1]

    df_temp = df_raw_aligned.copy()
    df_temp['Cluster'] = labels
    cluster_profiles = df_temp.groupby('Cluster')[channels].mean()
    fsc_median = df_raw_aligned[fsc_col].median()
    candidate_clusters = cluster_profiles[cluster_profiles[fsc_col] > fsc_median]

    if len(candidate_clusters) == 0:
        live_cluster_id = cluster_profiles[fsc_col].idxmax()
    else:
        live_cluster_id = candidate_clusters[ssc_col].idxmin()

    live_mean = gmm.means_[live_cluster_id]
    live_cov = gmm.covariances_[live_cluster_id] if best_params['covariance_type'] == 'full' else gmm.covariances_
    try:
        live_cov_inv = np.linalg.inv(live_cov)
    except np.linalg.LinAlgError:
        logger.warning("协方差矩阵奇异，使用伪逆")
        live_cov_inv = np.linalg.pinv(live_cov)

    diff = df_trans.values - live_mean
    mahal_dist_sq = np.sum(diff @ live_cov_inv * diff, axis=1)
    threshold = chi2.ppf(confidence, df=len(channels))

    df_result = df_raw_aligned.copy()
    df_result['Cluster'] = labels
    df_result['MahalDist'] = mahal_dist_sq
    df_result['Is_Live'] = mahal_dist_sq <= threshold

    live_pct = df_result['Is_Live'].mean() * 100
    logger.info(f"🧬 活细胞门: {live_pct:.2f}% 为活细胞 ({int(df_result['Is_Live'].sum())}/{len(df_result)})")

    return df_result, live_cluster_id, cluster_profiles


def remove_debris(df_raw, best_params, channels, cfg):
    """
    宽松门控策略：仅去除细胞碎片，保留所有完整细胞（包括死细胞/凋亡细胞）

    原理：在 FSC 1D 分布上用 GMM 识别碎片峰（最低均值成分），
    以决策边界为阈值，低于阈值的判定为碎片，其余全部保留。
    适用于细胞死亡/凋亡相关课题，这些细胞形态改变导致
    标准 GMM+马氏距离门控可能将它们误判为非活细胞。

    Returns: (df_result, debris_component_id, cluster_profiles)
        与 identify_live_cluster 返回格式兼容
    """
    fsc_col = channels[0]
    cofactor = best_params['cofactor']

    fsc_raw = df_raw[fsc_col].replace([np.inf, -np.inf], np.nan).dropna()
    valid_idx = fsc_raw.index
    df_raw_aligned = df_raw.loc[valid_idx]

    fsc_arcsinh = np.arcsinh(fsc_raw / cofactor).values.reshape(-1, 1)

    try:
        gmm2 = _fit_gmm_with_fallback(2, fsc_arcsinh)
        bic2 = gmm2.bic(fsc_arcsinh)

        gmm1 = GaussianMixture(n_components=1, random_state=RANDOM_SEED)
        gmm1.fit(fsc_arcsinh)
        bic1 = gmm1.bic(fsc_arcsinh)
    except Exception as e:
        logger.warning(f"碎片检测 GMM 拟合失败，回退到百分位法: {e}")
        threshold_val = np.percentile(fsc_arcsinh, 2)
        is_not_debris = fsc_arcsinh[:, 0] >= threshold_val
        df_result = df_raw_aligned.copy()
        df_result['Cluster'] = 0
        df_result['MahalDist'] = np.nan
        df_result['Is_Live'] = is_not_debris
        live_pct = df_result['Is_Live'].mean() * 100
        logger.info(f"🧬 碎片去除门 (百分位回退): {live_pct:.2f}% 保留 ({int(df_result['Is_Live'].sum())}/{len(df_result)})")
        return df_result, -1, pd.DataFrame()

    if bic1 <= bic2:
        logger.info("🧬 FSC 分布呈单峰，未检测到明显碎片峰，保留全部细胞")
        df_result = df_raw_aligned.copy()
        df_result['Cluster'] = 0
        df_result['MahalDist'] = np.nan
        df_result['Is_Live'] = True
        return df_result, 0, pd.DataFrame()

    means = gmm2.means_[:, 0].copy()
    if means[0] > means[1]:
        gmm2.means_ = gmm2.means_[::-1]
        gmm2.covariances_ = gmm2.covariances_[::-1]
        gmm2.weights_ = gmm2.weights_[::-1]

    debris_component_id = 0
    cell_component_id = 1

    threshold_val = _find_decision_boundary(gmm2, fsc_arcsinh)

    is_not_debris = fsc_arcsinh[:, 0] >= threshold_val

    labels = gmm2.predict(fsc_arcsinh)
    if gmm2.means_[0, 0] > gmm2.means_[1, 0]:
        labels = 1 - labels

    df_result = df_raw_aligned.copy()
    df_result['Cluster'] = labels
    df_result['MahalDist'] = np.nan
    df_result['Is_Live'] = is_not_debris

    n_debris = int((~is_not_debris).sum())
    n_kept = int(is_not_debris.sum())
    live_pct = is_not_debris.mean() * 100
    logger.info(f"🧬 碎片去除门: 保留 {live_pct:.2f}% ({n_kept}/{len(df_result)}), "
                f"去除碎片 {n_debris} ({100 - live_pct:.2f}%), FSC阈值={threshold_val:.3f}")

    cluster_profiles = df_result.groupby('Cluster')[channels].mean()

    return df_result, debris_component_id, cluster_profiles


# ============================================================
# 统一画门函数 (参考样本拟合 → 所有样本共用门控边界)
# ============================================================

def fit_unified_gmm_gate(df_ref, best_params, channels, cfg):
    """
    在参考样本上拟合 GMM，返回统一门控参数

    Returns: dict with keys:
        live_mean, live_cov, live_cov_inv, mahal_threshold,
        gmm, live_cluster_id, cluster_profiles, cofactor
    """
    confidence = cfg['core_settings']['mahal_confidence']
    cofactor = best_params['cofactor']

    df_trans = arcsinh_transform(df_ref[channels], cofactor)
    df_trans = df_trans.replace([np.inf, -np.inf], np.nan).dropna()
    valid_idx = df_trans.index
    df_raw_aligned = df_ref.loc[valid_idx]

    gmm = _fit_gmm_with_fallback(best_params['n_components'], df_trans.values,
                                  covariance_type=best_params['covariance_type'])
    labels = gmm.predict(df_trans.values)

    fsc_col, ssc_col = channels[0], channels[1]

    df_temp = df_raw_aligned.copy()
    df_temp['Cluster'] = labels
    cluster_profiles = df_temp.groupby('Cluster')[channels].mean()
    fsc_median = df_raw_aligned[fsc_col].median()
    candidate_clusters = cluster_profiles[cluster_profiles[fsc_col] > fsc_median]

    if len(candidate_clusters) == 0:
        live_cluster_id = cluster_profiles[fsc_col].idxmax()
    else:
        live_cluster_id = candidate_clusters[ssc_col].idxmin()

    live_mean = gmm.means_[live_cluster_id].copy()
    live_cov = (gmm.covariances_[live_cluster_id]
                if best_params['covariance_type'] == 'full'
                else gmm.covariances_.copy())
    try:
        live_cov_inv = np.linalg.inv(live_cov)
    except np.linalg.LinAlgError:
        logger.warning("协方差矩阵奇异，使用伪逆")
        live_cov_inv = np.linalg.pinv(live_cov)
    mahal_threshold = chi2.ppf(confidence, df=len(channels))

    logger.info(f"🧬 统一门控拟合完成: 活细胞簇={live_cluster_id}, "
                f"中心={live_mean.round(2)}, 马氏距离阈值={mahal_threshold:.3f}")

    return {
        'live_mean': live_mean,
        'live_cov': live_cov,
        'live_cov_inv': live_cov_inv,
        'mahal_threshold': mahal_threshold,
        'gmm': gmm,
        'live_cluster_id': live_cluster_id,
        'cluster_profiles': cluster_profiles,
        'cofactor': cofactor,
    }


def apply_unified_gmm_gate(df_raw, channels, gate_params):
    """
    用统一门控参数对样本进行活细胞判定

    Parameters:
        gate_params: fit_unified_gmm_gate 的返回值

    Returns: (df_result, live_cluster_id, cluster_profiles)
        与 identify_live_cluster 返回格式兼容
    """
    cofactor = gate_params['cofactor']
    live_mean = gate_params['live_mean']
    live_cov_inv = gate_params['live_cov_inv']
    mahal_threshold = gate_params['mahal_threshold']
    ref_gmm = gate_params['gmm']
    live_cluster_id = gate_params['live_cluster_id']

    df_trans = arcsinh_transform(df_raw[channels], cofactor)
    df_trans = df_trans.replace([np.inf, -np.inf], np.nan).dropna()
    valid_idx = df_trans.index
    df_raw_aligned = df_raw.loc[valid_idx]

    labels = ref_gmm.predict(df_trans.values)

    diff = df_trans.values - live_mean
    mahal_dist_sq = np.sum(diff @ live_cov_inv * diff, axis=1)

    df_result = df_raw_aligned.copy()
    df_result['Cluster'] = labels
    df_result['MahalDist'] = mahal_dist_sq
    df_result['Is_Live'] = mahal_dist_sq <= mahal_threshold

    live_pct = df_result['Is_Live'].mean() * 100
    logger.info(f"🧬 统一门控应用: {live_pct:.2f}% 为活细胞 "
                f"({int(df_result['Is_Live'].sum())}/{len(df_result)})")

    cluster_profiles = df_result.groupby('Cluster')[channels].mean()
    return df_result, live_cluster_id, cluster_profiles


def fit_unified_debris_gate(df_ref, best_params, channels, cfg):
    """
    在参考样本上拟合 FSC 1D GMM，返回统一碎片阈值

    Returns: dict with keys:
        fsc_threshold, cofactor, has_debris_peak
    """
    fsc_col = channels[0]
    cofactor = best_params['cofactor']

    fsc_raw = df_ref[fsc_col].replace([np.inf, -np.inf], np.nan).dropna()
    fsc_arcsinh = np.arcsinh(fsc_raw / cofactor).values.reshape(-1, 1)

    try:
        gmm2 = _fit_gmm_with_fallback(2, fsc_arcsinh)
        bic2 = gmm2.bic(fsc_arcsinh)

        gmm1 = GaussianMixture(n_components=1, random_state=RANDOM_SEED)
        gmm1.fit(fsc_arcsinh)
        bic1 = gmm1.bic(fsc_arcsinh)
    except Exception as e:
        logger.warning(f"碎片检测 GMM 拟合失败，回退到百分位法: {e}")
        threshold_val = np.percentile(fsc_arcsinh, 2)
        return {
            'fsc_threshold': float(threshold_val),
            'cofactor': cofactor,
            'has_debris_peak': True,
        }

    if bic1 <= bic2:
        logger.info("🧬 参考样本 FSC 呈单峰，未检测到碎片峰，统一门控将保留全部细胞")
        return {
            'fsc_threshold': None,
            'cofactor': cofactor,
            'has_debris_peak': False,
        }

    means = gmm2.means_[:, 0].copy()
    if means[0] > means[1]:
        gmm2.means_ = gmm2.means_[::-1]
        gmm2.covariances_ = gmm2.covariances_[::-1]
        gmm2.weights_ = gmm2.weights_[::-1]

    threshold_val = _find_decision_boundary(gmm2, fsc_arcsinh)
    logger.info(f"🧬 统一碎片门控拟合完成: FSC阈值={threshold_val:.3f}")

    return {
        'fsc_threshold': float(threshold_val),
        'cofactor': cofactor,
        'has_debris_peak': True,
    }


def apply_unified_debris_gate(df_raw, channels, gate_params):
    """
    用统一碎片阈值对样本进行判定

    Returns: (df_result, debris_component_id, cluster_profiles)
        与 remove_debris 返回格式兼容
    """
    fsc_col = channels[0]
    cofactor = gate_params['cofactor']
    fsc_threshold = gate_params['fsc_threshold']
    has_debris_peak = gate_params['has_debris_peak']

    fsc_raw = df_raw[fsc_col].replace([np.inf, -np.inf], np.nan).dropna()
    valid_idx = fsc_raw.index
    df_raw_aligned = df_raw.loc[valid_idx]
    fsc_arcsinh = np.arcsinh(fsc_raw / cofactor).values

    if not has_debris_peak or fsc_threshold is None:
        df_result = df_raw_aligned.copy()
        df_result['Cluster'] = 0
        df_result['MahalDist'] = np.nan
        df_result['Is_Live'] = True
        logger.info(f"🧬 统一碎片门控: 无碎片峰，保留全部 ({len(df_result)})")
        return df_result, -1, pd.DataFrame()

    is_not_debris = fsc_arcsinh >= fsc_threshold

    df_result = df_raw_aligned.copy()
    df_result['Cluster'] = 0
    df_result['MahalDist'] = np.nan
    df_result['Is_Live'] = is_not_debris

    n_debris = int((~is_not_debris).sum())
    n_kept = int(is_not_debris.sum())
    live_pct = is_not_debris.mean() * 100
    logger.info(f"🧬 统一碎片门控: 保留 {live_pct:.2f}% ({n_kept}/{len(df_result)}), "
                f"去除碎片 {n_debris} ({100 - live_pct:.2f}%)")

    cluster_profiles = pd.DataFrame()
    return df_result, -1, cluster_profiles


# ============================================================
# 荧光通道分析函数 (Step 6 新增)
# ============================================================

def gate_fluorescence_1d(values_arcsinh, cfg, external_threshold=None):
    """
    单通道 1D GMM 自动画门

    Parameters:
        values_arcsinh: arcsinh 变换后的值
        cfg: 配置字典
        external_threshold: 外部阈值 (来自对照样本)
            如果提供，则用此阈值计算 %positive，GMM 仅用于可视化

    Returns: dict
    """
    fluor_cfg = cfg.get('fluorescence', {})
    sep_threshold = fluor_cfg.get('separation_threshold', 1.0)

    X = values_arcsinh.reshape(-1, 1)
    n_events = len(X)

    if n_events < fluor_cfg.get('min_events', 100):
        return _empty_result(n_events, "Insufficient Events")

    if np.std(X) < 1e-10:
        return _empty_result(n_events, "Constant Values")

    # 始终拟合 GMM (用于可视化和参考)
    try:
        gmm1 = GaussianMixture(n_components=1, random_state=RANDOM_SEED)
        gmm1.fit(X)
        bic1 = gmm1.bic(X)

        gmm2 = _fit_gmm_with_fallback(2, X)
        bic2 = gmm2.bic(X)
    except Exception as e:
        logger.debug(f"1D GMM 拟合失败: {e}")
        return _empty_result(n_events, f"GMM Failed: {e}")

    # ★ 如果有外部阈值，直接用它
    if external_threshold is not None:
        threshold = external_threshold
        labels = (X[:, 0] >= threshold).astype(int)

        mask_pos = labels == 1
        pct_positive = mask_pos.mean() * 100
        mfi_positive = float(np.median(X[mask_pos])) if mask_pos.any() else np.nan
        mfi_negative = float(np.median(X[~mask_pos])) if (~mask_pos).any() else np.nan
        median_all = float(np.median(X))

        # 仍然保存 GMM 模型供可视化
        best_gmm = gmm2 if bic2 < bic1 else gmm1

        return {
            'n_components': best_gmm.n_components, 'labels': labels,
            'threshold': threshold, 'gmm': best_gmm,
            'pct_positive': pct_positive,
            'mfi_positive': mfi_positive,
            'mfi_negative': mfi_negative,
            'median_all': median_all,
            'gating_status': 'Control-Based',
            'gmm_bic_winner': 2 if bic2 < bic1 else 1  # 记录 GMM 选择的 K
        }

    # ★ 原有逻辑：无外部阈值时用 GMM
    if bic1 <= bic2:
        median_all = float(np.median(X))
        return {
            'n_components': 1, 'labels': np.zeros(n_events, dtype=int),
            'threshold': None, 'gmm': gmm1,
            'pct_positive': np.nan, 'mfi_positive': np.nan, 'mfi_negative': np.nan,
            'median_all': median_all, 'gating_status': 'Unimodal'
        }

    # 双峰排序: component 0 = 阴性(低均值), component 1 = 阳性(高均值)
    means = gmm2.means_[:, 0].copy()
    if means[0] > means[1]:
        gmm2.means_ = gmm2.means_[::-1]
        gmm2.covariances_ = gmm2.covariances_[::-1]
        gmm2.weights_ = gmm2.weights_[::-1]

    # 分离度检验
    mu_neg, mu_pos = gmm2.means_[0, 0], gmm2.means_[1, 0]
    sigma_neg = np.sqrt(gmm2.covariances_[0, 0, 0])
    sigma_pos = np.sqrt(gmm2.covariances_[1, 0, 0])
    sigma_avg = (sigma_neg + sigma_pos) / 2
    separation = (mu_pos - mu_neg) / sigma_avg if sigma_avg > 0 else 0

    if separation < sep_threshold:
        median_all = float(np.median(X))
        return {
            'n_components': 1, 'labels': np.zeros(n_events, dtype=int),
            'threshold': None, 'gmm': gmm1,
            'pct_positive': np.nan, 'mfi_positive': np.nan, 'mfi_negative': np.nan,
            'median_all': median_all, 'gating_status': 'Unimodal (Low Separation)'
        }

    threshold = _find_decision_boundary(gmm2, X)
    labels = gmm2.predict(X)
    if gmm2.means_[0, 0] > gmm2.means_[1, 0]:
        labels = 1 - labels

    mask_pos = labels == 1
    pct_positive = mask_pos.mean() * 100
    mfi_positive = float(np.median(X[mask_pos])) if mask_pos.any() else np.nan
    mfi_negative = float(np.median(X[~mask_pos])) if (~mask_pos).any() else np.nan
    median_all = float(np.median(X))

    return {
        'n_components': 2, 'labels': labels,
        'threshold': threshold, 'gmm': gmm2,
        'pct_positive': pct_positive,
        'mfi_positive': mfi_positive,
        'mfi_negative': mfi_negative,
        'median_all': median_all,
        'gating_status': 'Bimodal'
    }


def compute_unified_fluor_thresholds(df_ref_live, fluor_channels, cfg):
    """
    在参考样本的活细胞上拟合 GMM，得到统一荧光阈值

    用于无质控对照时的兜底方案：所有样本共用同一阈值

    Parameters:
        df_ref_live: 参考样本的活细胞数据 (DataFrame)
        fluor_channels: 荧光通道列表
        cfg: 配置字典

    Returns:
        thresholds: dict {channel: threshold_value_in_arcsinh}
        stats_list: list of dict, 每通道的统计信息
    """
    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})
    min_events = fluor_cfg.get('min_events', 100)

    thresholds = {}
    stats_list = []

    logger.info("📏 无对照，在参考样本上拟合统一荧光阈值 (GMM)")

    for channel in fluor_channels:
        marker = marker_map.get(channel, channel)

        if channel not in df_ref_live.columns:
            logger.warning(f"  ⚠️ 参考数据中缺少通道 {channel}")
            continue

        raw = df_ref_live[channel].replace([np.inf, -np.inf], np.nan).dropna()
        if len(raw) < min_events:
            logger.warning(f"  ⚠️ 参考通道 {channel} ({marker}): 事件数不足 ({len(raw)})，跳过")
            continue

        values_arcsinh = np.arcsinh(raw / cofactor)
        result = gate_fluorescence_1d(values_arcsinh.values, cfg, external_threshold=None)

        threshold = result.get('threshold')
        if threshold is None:
            threshold = np.percentile(values_arcsinh, 99)
            method_desc = "GMM→P99 Fallback"
        else:
            method_desc = f"GMM (K={result['n_components']})"

        thresholds[channel] = threshold
        stats_list.append({
            'Channel': channel,
            'Marker': marker,
            'Method': method_desc,
            'Threshold': round(threshold, 4),
            'N_Events': len(raw),
            'Status': result.get('gating_status', 'OK')
        })

        logger.info(f"  📏 {channel} ({marker}): 统一阈值={threshold:.3f} [{method_desc}]")

    return thresholds, stats_list


def _find_decision_boundary(gmm, X, n_grid=DECISION_BOUNDARY_GRID_POINTS):
    """在 GMM 两个成分的等概率点寻找决策边界"""
    try:
        x_grid = np.linspace(X.min(), X.max(), n_grid).reshape(-1, 1)
        proba = gmm.predict_proba(x_grid)
        diff = np.abs(proba[:, 0] - 0.5)
        boundary_idx = np.argmin(diff)
        if diff[boundary_idx] < DECISION_BOUNDARY_TOLERANCE:
            return float(x_grid[boundary_idx, 0])
    except Exception as e:
        logger.debug(f"决策边界搜索失败，使用均值中点: {e}")
    return float(np.mean(gmm.means_[:, 0]))


def _empty_result(n_events, status):
    """返回空结果（通道不可用时的占位）"""
    return {
        'n_components': 0, 'labels': np.array([]),
        'threshold': None, 'gmm': None,
        'pct_positive': np.nan, 'mfi_positive': np.nan, 'mfi_negative': np.nan,
        'median_all': np.nan, 'gating_status': status
    }


def analyze_all_fluorescence(df_live, fluor_channels, cfg, control_thresholds=None):
    """
    对活细胞的每个荧光通道进行 1D 画门

    Parameters:
        control_thresholds: dict {channel: threshold_value} 来自对照样本
    """
    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})
    min_events = fluor_cfg.get('min_events', 100)

    results = {}
    detail_rows = []

    for channel in fluor_channels:
        marker = marker_map.get(channel, channel)

        raw_values = df_live[channel].replace([np.inf, -np.inf], np.nan).dropna()
        if len(raw_values) < min_events:
            logger.warning(f"  ⚠️ {channel} ({marker}): 事件数不足 ({len(raw_values)} < {min_events})，跳过")
            result = _empty_result(len(raw_values), "Insufficient Events")
            results[channel] = result
            detail_rows.append(_make_detail_row('', channel, marker, result))
            continue

        values_arcsinh = np.arcsinh(raw_values / cofactor)

        # ★ 获取对照阈值 (如果有)
        ext_thresh = None
        if control_thresholds and channel in control_thresholds:
            ext_thresh = control_thresholds[channel]

        result = gate_fluorescence_1d(values_arcsinh.values, cfg, external_threshold=ext_thresh)
        results[channel] = result

        status = result['gating_status']
        if status == 'Control-Based':
            logger.info(f"  🔵 {channel} ({marker}): {status} | 阈值={ext_thresh:.3f} | "
                        f"%Pos={result['pct_positive']:.1f}% | MFI_pos={result['mfi_positive']:.2f}")
        elif result['n_components'] == 2:
            logger.info(f"  🟢 {channel} ({marker}): {status} | %Pos={result['pct_positive']:.1f}% | "
                        f"MFI_pos={result['mfi_positive']:.2f} | MFI_neg={result['mfi_negative']:.2f}")
        else:
            logger.info(f"  ⚪ {channel} ({marker}): {status} | Median={result.get('median_all', np.nan):.2f}")

        detail_rows.append(_make_detail_row('', channel, marker, result))

    return results, detail_rows


def _make_detail_row(filename, channel, marker, result):
    """构造荧光详情表的一行"""
    return {
        'File': filename,
        'Channel': channel,
        'Marker': marker,
        'Gating_Status': result.get('gating_status', 'N/A'),
        'N_Components': result.get('n_components', 0),
        'Pct_Positive': round(result.get('pct_positive', np.nan), 2) if not np.isnan(
            result.get('pct_positive', np.nan)) else np.nan,
        'MFI_Positive': round(result.get('mfi_positive', np.nan), 3) if not np.isnan(
            result.get('mfi_positive', np.nan)) else np.nan,
        'MFI_Negative': round(result.get('mfi_negative', np.nan), 3) if not np.isnan(
            result.get('mfi_negative', np.nan)) else np.nan,
        'Median_All': round(result.get('median_all', np.nan), 3) if not np.isnan(
            result.get('median_all', np.nan)) else np.nan,
        'Threshold': round(result['threshold'], 3) if result.get('threshold') is not None else np.nan,
    }


# ============================================================
# 二维荧光通道分析函数 (Step 7 新增)
# ============================================================

def analyze_channel_pairs(df_live, channel_pairs_cfg, fluor_results_1d, cfg):
    """
    二维象限门分析：复用 1D GMM 的阈值作为十字线

    Returns:
        pair_results: list of dict, 每个配对的结果
    """
    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    marker_map = fluor_cfg.get('marker_map', {})
    min_events = fluor_cfg.get('min_events', 100)

    pairs = channel_pairs_cfg.get('pairs', [])
    if not pairs:
        return []

    pair_results = []

    for pair in pairs:
        if len(pair) != 2:
            continue

        ch1, ch2 = pair[0], pair[1]
        marker1 = marker_map.get(ch1, ch1)
        marker2 = marker_map.get(ch2, ch2)

        # 检查通道是否存在
        missing = [ch for ch in [ch1, ch2] if ch not in df_live.columns]
        if missing:
            logger.warning(f"  ⚠️ 跳过配对 [{marker1} vs {marker2}]: 通道 {missing} 不存在于数据中")
            continue

        # 提取变换后的值
        v1 = df_live[ch1].replace([np.inf, -np.inf], np.nan).dropna()
        v2 = df_live[ch2].replace([np.inf, -np.inf], np.nan).dropna()

        # 取交集索引 (确保两个通道都有值)
        common_idx = v1.index.intersection(v2.index)
        if len(common_idx) < min_events:
            logger.warning(f"  ⚠️ 跳过配对 [{marker1} vs {marker2}]: 事件数不足 ({len(common_idx)})")
            continue

        vals1 = np.arcsinh(df_live.loc[common_idx, ch1] / cofactor)
        vals2 = np.arcsinh(df_live.loc[common_idx, ch2] / cofactor)

        # 获取 1D GMM 阈值 (复用 Step 6 的结果！)
        res1 = fluor_results_1d.get(ch1, {})
        res2 = fluor_results_1d.get(ch2, {})

        thresh1 = res1.get('threshold')
        thresh2 = res2.get('threshold')

        # 如果 1D GMM 是 Unimodal (无阈值)，退化为使用中位数作为视觉分割线
        status1 = res1.get('gating_status', 'N/A')
        status2 = res2.get('gating_status', 'N/A')

        if thresh1 is None:
            thresh1 = np.median(vals1)
            status1 = f"Median Fallback ({status1})"
        if thresh2 is None:
            thresh2 = np.median(vals2)
            status2 = f"Median Fallback ({status2})"

        # 计算四象限百分比
        mask_ch1_pos = vals1 >= thresh1
        mask_ch2_pos = vals2 >= thresh2

        pct_q1_ur = np.mean(mask_ch1_pos & mask_ch2_pos) * 100  # 右上: 双阳 (Ch1+ Ch2+)
        pct_q2_ul = np.mean(~mask_ch1_pos & mask_ch2_pos) * 100  # 左上: Ch1- Ch2+
        pct_q3_ll = np.mean(~mask_ch1_pos & ~mask_ch2_pos) * 100  # 左下: 双阴 (Ch1- Ch2-)
        pct_q4_lr = np.mean(mask_ch1_pos & ~mask_ch2_pos) * 100  # 右下: Ch1+ Ch2-

        result = {
            'Channel_1': ch1, 'Channel_2': ch2,
            'Marker_1': marker1, 'Marker_2': marker2,
            'Threshold_1': round(thresh1, 3), 'Threshold_2': round(thresh2, 3),
            'Thresh_Status_1': status1, 'Thresh_Status_2': status2,
            'Pct_Double_Positive': round(pct_q1_ur, 2),
            'Pct_Ch1_Pos_Ch2_Neg': round(pct_q4_lr, 2),
            'Pct_Ch1_Neg_Ch2_Pos': round(pct_q2_ul, 2),
            'Pct_Double_Negative': round(pct_q3_ll, 2),
            'N_Events': len(common_idx)
        }
        pair_results.append(result)

        logger.info(f"  🔲 [{marker1} vs {marker2}]: 双阳={pct_q1_ur:.1f}% | "
                    f"{marker1}+{marker2}-={pct_q4_lr:.1f}% | "
                    f"{marker1}-{marker2}+={pct_q2_ul:.1f}% | 双阴={pct_q3_ll:.1f}%")

    return pair_results


# ============================================================
# 对照样本阈值计算 (Step 8 新增)
# ============================================================

def compute_fpr_threshold(control_values_arcsinh, fpr=0.01):
    threshold = np.percentile(control_values_arcsinh, (1 - fpr) * 100)
    return float(threshold)


def compute_si_optimal_threshold(control_values_arcsinh, exp_values_arcsinh, n_grid=SI_GRID_SIZE):
    ctrl_median = np.median(control_values_arcsinh)
    exp_p95 = np.percentile(exp_values_arcsinh, 95)

    low = ctrl_median
    high = exp_p95
    if low >= high:
        all_vals = np.concatenate([control_values_arcsinh, exp_values_arcsinh])
        low = np.percentile(all_vals, 10)
        high = np.percentile(all_vals, 90)

    thresholds = np.linspace(low, high, n_grid)

    best_si = -np.inf
    best_threshold = None
    si_values = []

    for t in thresholds:
        ctrl_neg = control_values_arcsinh[control_values_arcsinh < t]
        exp_pos = exp_values_arcsinh[exp_values_arcsinh >= t]

        if len(ctrl_neg) < SI_MIN_EVENTS or len(exp_pos) < SI_MIN_EVENTS:
            si_values.append(np.nan)
            continue

        mfi_ctrl = np.median(ctrl_neg)
        mfi_exp = np.median(exp_pos)
        sd_ctrl = np.std(ctrl_neg)

        if sd_ctrl < 1e-10:
            si_values.append(np.nan)
            continue

        si = (mfi_exp - mfi_ctrl) / (2 * sd_ctrl)
        si_values.append(si)

        if si > best_si:
            best_si = si
            best_threshold = float(t)

    return best_threshold, float(best_si) if best_si > -np.inf else np.nan, thresholds, si_values


def compute_threshold_sensitivity(control_values_arcsinh, exp_values_arcsinh,
                                  pct_range=(95, 99.9), n_steps=50):
    pcts = np.linspace(pct_range[0], pct_range[1], n_steps)
    results = []

    for pct in pcts:
        threshold = np.percentile(control_values_arcsinh, pct)
        pct_pos_ctrl = np.mean(control_values_arcsinh >= threshold) * 100
        pct_pos_exp = np.mean(exp_values_arcsinh >= threshold) * 100
        delta = pct_pos_exp - pct_pos_ctrl

        ctrl_neg = control_values_arcsinh[control_values_arcsinh < threshold]
        exp_pos = exp_values_arcsinh[exp_values_arcsinh >= threshold]

        if len(ctrl_neg) >= SI_MIN_EVENTS and len(exp_pos) >= SI_MIN_EVENTS:
            sd_ctrl = np.std(ctrl_neg)
            si = (np.median(exp_pos) - np.median(ctrl_neg)) / (2 * sd_ctrl) if sd_ctrl > 0 else np.nan
        else:
            si = np.nan

        results.append({
            'percentile': round(float(pct), 2),
            'threshold': round(float(threshold), 4),
            'pct_positive_control': round(float(pct_pos_ctrl), 2),
            'pct_positive_experimental': round(float(pct_pos_exp), 2),
            'delta_pct_positive': round(float(delta), 2),
            'staining_index': round(float(si), 3) if not np.isnan(si) else np.nan,
        })

    return results


def compare_groups(control_values_arcsinh, exp_values_arcsinh, threshold=None):
    from scipy.stats import ks_2samp

    mfi_ctrl = float(np.median(control_values_arcsinh))
    mfi_exp = float(np.median(exp_values_arcsinh))
    mean_ctrl = float(np.mean(control_values_arcsinh))
    mean_exp = float(np.mean(exp_values_arcsinh))

    mfi_ratio = mfi_exp / mfi_ctrl if mfi_ctrl > 0 else np.nan

    pooled_std = np.sqrt((np.var(control_values_arcsinh) + np.var(exp_values_arcsinh)) / 2)
    cohens_d = (mean_exp - mean_ctrl) / pooled_std if pooled_std > 0 else np.nan

    ks_stat, ks_pvalue = ks_2samp(control_values_arcsinh, exp_values_arcsinh)

    sd_ctrl = float(np.std(control_values_arcsinh))
    si = (mfi_exp - mfi_ctrl) / (2 * sd_ctrl) if sd_ctrl > 0 else np.nan

    result = {
        'MFI_Control': round(mfi_ctrl, 4),
        'MFI_Experimental': round(mfi_exp, 4),
        'MFI_Ratio': round(mfi_ratio, 4) if not np.isnan(mfi_ratio) else np.nan,
        'Mean_Control': round(mean_ctrl, 4),
        'Mean_Experimental': round(mean_exp, 4),
        'Staining_Index': round(si, 4) if not np.isnan(si) else np.nan,
        'Cohens_d': round(cohens_d, 4) if not np.isnan(cohens_d) else np.nan,
        'KS_Statistic': round(float(ks_stat), 6),
        'KS_pValue': float(ks_pvalue),
        'N_Control': len(control_values_arcsinh),
        'N_Experimental': len(exp_values_arcsinh),
    }

    if threshold is not None:
        result['Threshold'] = round(float(threshold), 4)
        result['Pct_Positive_Control'] = round(float(np.mean(control_values_arcsinh >= threshold) * 100), 2)
        result['Pct_Positive_Experimental'] = round(float(np.mean(exp_values_arcsinh >= threshold) * 100), 2)
        result['Delta_Pct_Positive'] = round(result['Pct_Positive_Experimental'] - result['Pct_Positive_Control'], 2)

    return result


def compute_group_comparison(control_values_arcsinh, exp_values_arcsinh, cfg, channel, marker):
    control_cfg = cfg.get('control', {})
    primary_method = control_cfg.get('threshold_method', 'percentile')
    compute_all = control_cfg.get('compute_all_methods', True)

    thresholds = {}

    fpr = control_cfg.get('fpr', 0.01)
    thresholds['fpr'] = compute_fpr_threshold(control_values_arcsinh, fpr)

    pct = control_cfg.get('percentile_value', 99)
    thresholds['percentile'] = float(np.percentile(control_values_arcsinh, pct))

    n_sd = control_cfg.get('n_sd', 2.576)
    thresholds['mean_sd'] = float(np.mean(control_values_arcsinh) + n_sd * np.std(control_values_arcsinh))

    si_thresh, si_val, _, _ = compute_si_optimal_threshold(control_values_arcsinh, exp_values_arcsinh)
    thresholds['si_optimal'] = si_thresh

    primary_threshold = thresholds.get(primary_method, thresholds['fpr'])

    comparison = compare_groups(control_values_arcsinh, exp_values_arcsinh, primary_threshold)
    comparison['Channel'] = channel
    comparison['Marker'] = marker
    comparison['Primary_Method'] = primary_method

    if compute_all:
        for method_name, thresh in thresholds.items():
            if thresh is None:
                continue
            comparison[f'Threshold_{method_name}'] = round(float(thresh), 4)
            pct_ctrl = float(np.mean(control_values_arcsinh >= thresh) * 100)
            pct_exp = float(np.mean(exp_values_arcsinh >= thresh) * 100)
            comparison[f'PctPos_Ctrl_{method_name}'] = round(pct_ctrl, 2)
            comparison[f'PctPos_Exp_{method_name}'] = round(pct_exp, 2)
            comparison[f'Delta_PctPos_{method_name}'] = round(pct_exp - pct_ctrl, 2)

    sensitivity_data = None
    if control_cfg.get('sensitivity_scan', True):
        pct_range = control_cfg.get('sensitivity_range', [95, 99.9])
        n_steps = control_cfg.get('sensitivity_steps', 50)
        sensitivity_data = compute_threshold_sensitivity(
            control_values_arcsinh, exp_values_arcsinh, pct_range, n_steps)

    return comparison, thresholds, sensitivity_data


def compute_control_thresholds(df_control_live, fluor_channels, cfg):
    """
    从对照样本 (unstained / isotype) 计算各荧光通道的阳性阈值

    Returns:
        thresholds: dict {channel_name: threshold_value_in_arcsinh}
        stats_list: list of dict, 每通道的统计信息 (用于输出 CSV)
    """
    fluor_cfg = cfg.get('fluorescence', {})
    cofactor = fluor_cfg.get('cofactor', 150)
    control_cfg = cfg.get('control', {})
    method = control_cfg.get('threshold_method', 'percentile')
    marker_map = fluor_cfg.get('marker_map', {})
    min_events = fluor_cfg.get('min_events', 100)

    thresholds = {}
    stats_list = []

    logger.info(f"📏 对照阈值计算方法: {method}")

    for channel in fluor_channels:
        marker = marker_map.get(channel, channel)
        if channel not in df_control_live.columns:
            logger.warning(f"  ⚠️ 对照通道 {channel} ({marker}): 通道不存在，跳过")
            stats_list.append({
                'Channel': channel, 'Marker': marker,
                'Method': method, 'Threshold': np.nan,
                'N_Events': 0, 'Mean': np.nan, 'Std': np.nan,
                'Median': np.nan, 'P95': np.nan, 'P99': np.nan,
                'Status': 'Missing Channel'
            })
            continue

        raw = df_control_live[channel].replace([np.inf, -np.inf], np.nan).dropna()

        if len(raw) < min_events:
            logger.warning(f"  ⚠️ 对照通道 {channel} ({marker}): 事件数不足 ({len(raw)})，跳过")
            stats_list.append({
                'Channel': channel, 'Marker': marker,
                'Method': method, 'Threshold': np.nan,
                'N_Events': len(raw), 'Mean': np.nan, 'Std': np.nan,
                'Median': np.nan, 'P95': np.nan, 'P99': np.nan,
                'Status': 'Insufficient Events'
            })
            continue

        values = np.arcsinh(raw / cofactor)
        mean_val = np.mean(values)
        std_val = np.std(values)
        median_val = np.median(values)
        p95 = np.percentile(values, 95)
        p99 = np.percentile(values, 99)

        if method == 'percentile':
            pct = control_cfg.get('percentile_value', 99)
            threshold = np.percentile(values, pct)
            method_desc = f"P{pct}"
        elif method == 'fpr':
            fpr = control_cfg.get('fpr', 0.01)
            threshold = compute_fpr_threshold(values, fpr)
            method_desc = f"FPR={fpr}"
        elif method == 'mean_sd':
            n_sd = control_cfg.get('n_sd', 2.576)
            threshold = mean_val + n_sd * std_val
            method_desc = f"Mean+{n_sd}*SD"
        elif method == 'gmm':
            result = gate_fluorescence_1d(values.values, cfg)
            threshold = result.get('threshold')
            if threshold is None:
                threshold = p99
                method_desc = "GMM→P99 Fallback"
            else:
                method_desc = "GMM"
        else:
            threshold = p99
            method_desc = "P99 Default"

        thresholds[channel] = threshold
        stats_list.append({
            'Channel': channel, 'Marker': marker,
            'Method': method_desc, 'Threshold': round(threshold, 4),
            'N_Events': len(raw),
            'Mean': round(mean_val, 4), 'Std': round(std_val, 4),
            'Median': round(median_val, 4),
            'P95': round(p95, 4), 'P99': round(p99, 4),
            'Status': 'OK'
        })

        logger.info(f"  📏 {channel} ({marker}): 阈值={threshold:.3f} [{method_desc}] | "
                    f"对照均值={mean_val:.3f}, 对照P99={p99:.3f}")

    return thresholds, stats_list
