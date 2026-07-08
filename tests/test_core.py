import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import (
    arcsinh_transform,
    apply_singlet_gate,
    _fit_gmm_with_fallback,
    identify_live_cluster,
    remove_debris,
    fit_unified_gmm_gate,
    apply_unified_gmm_gate,
    fit_unified_debris_gate,
    apply_unified_debris_gate,
    gate_fluorescence_1d,
    compute_unified_fluor_thresholds,
    analyze_all_fluorescence,
    _find_decision_boundary,
    _empty_result,
    compute_fpr_threshold,
    compute_si_optimal_threshold,
    compute_threshold_sensitivity,
    compare_groups,
    compute_control_thresholds,
    MAD_TO_SD_FACTOR,
    RANDOM_SEED,
    FAILED_TRIAL_BIC,
    IMBALANCE_RATIO_THRESHOLD,
    IMBALANCE_BIC_PENALTY,
    SI_MIN_EVENTS,
)


def _make_cfg(**overrides):
    cfg = {
        'core_settings': {
            'sample_size': 1000,
            'n_trials': 5,
            'mahal_confidence': 0.99,
            'random_seed': 42,
        },
        'singlet_gate': {'enabled': True, 'cofactor': 150, 'n_mad': 3.0},
        'optuna_ranges': {
            'cofactor_min': 5.0,
            'cofactor_max': 150.0,
            'n_components_min': 2,
            'n_components_max': 3,
            'covariance_types': ['full'],
        },
        'fluorescence': {
            'enabled': True,
            'cofactor': 150,
            'channel_suffix': '-A',
            'min_events': 50,
            'separation_threshold': 1.0,
            'marker_map': {},
        },
        'control': {
            'enabled': False,
            'threshold_method': 'percentile',
            'fpr': 0.01,
            'percentile_value': 99,
            'n_sd': 2.576,
            'compute_all_methods': True,
            'sensitivity_scan': False,
            'sensitivity_range': [95, 99.9],
            'sensitivity_steps': 50,
            'priority': [],
            'groups': [],
        },
        'channel_pairs': {'pairs': []},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and k in cfg:
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def _make_fcs_df(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    fsc_a = rng.lognormal(mean=7, sigma=0.5, size=n)
    fsc_h = fsc_a * rng.normal(1.0, 0.02, size=n)
    ssc_a = rng.lognormal(mean=6, sigma=0.5, size=n)
    df = pd.DataFrame({'FSC-A': fsc_a, 'FSC-H': fsc_h, 'SSC-A': ssc_a})
    return df


def _make_fluor_df(n=1000, seed=42):
    rng = np.random.RandomState(seed)
    fsc = rng.lognormal(mean=7, sigma=0.3, size=n)
    ssc = rng.lognormal(mean=6, sigma=0.3, size=n)
    neg_pop = rng.normal(2, 0.5, size=int(n * 0.7))
    pos_pop = rng.normal(6, 1.0, size=int(n * 0.3))
    fluor = np.concatenate([neg_pop, pos_pop])
    rng.shuffle(fluor)
    df = pd.DataFrame({
        'FSC-A': fsc,
        'SSC-A': ssc,
        'FL1-A': fluor,
        'FL2-A': rng.normal(3, 1, size=n),
    })
    return df


class TestConstants:
    def test_mad_to_sd_factor_value(self):
        assert MAD_TO_SD_FACTOR == pytest.approx(1.4826, abs=1e-4)

    def test_random_seed_is_int(self):
        assert isinstance(RANDOM_SEED, int)

    def test_failed_trial_bic_is_large(self):
        assert FAILED_TRIAL_BIC > 1e9

    def test_imbalance_threshold_in_range(self):
        assert 0 < IMBALANCE_RATIO_THRESHOLD < 0.1

    def test_si_min_events_positive(self):
        assert SI_MIN_EVENTS > 0


class TestArcsinhTransform:
    def test_basic_transform(self):
        df = pd.DataFrame({'x': [0, 150, 1500]})
        result = arcsinh_transform(df, cofactor=150)
        expected = np.arcsinh(np.array([0, 1, 10]))
        np.testing.assert_allclose(result['x'].values, expected, atol=1e-10)

    def test_zero_values(self):
        df = pd.DataFrame({'x': [0.0]})
        result = arcsinh_transform(df, cofactor=150)
        assert result['x'].iloc[0] == 0.0

    def test_large_values(self):
        df = pd.DataFrame({'x': [1e6]})
        result = arcsinh_transform(df, cofactor=150)
        assert np.isfinite(result['x'].iloc[0])

    def test_cofactor_one(self):
        df = pd.DataFrame({'x': [1.0]})
        result = arcsinh_transform(df, cofactor=1)
        np.testing.assert_allclose(result['x'].values, [np.arcsinh(1.0)], atol=1e-10)

    def test_preserves_shape(self):
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        result = arcsinh_transform(df, cofactor=150)
        assert result.shape == df.shape
        assert list(result.columns) == list(df.columns)


class TestFitGmmWithFallback:
    def test_basic_fit(self):
        rng = np.random.RandomState(42)
        X = rng.normal(0, 1, (200, 2))
        gmm = _fit_gmm_with_fallback(2, X)
        assert gmm.n_components == 2
        assert hasattr(gmm, 'means_')

    def test_single_component(self):
        rng = np.random.RandomState(42)
        X = rng.normal(5, 1, (100, 2))
        gmm = _fit_gmm_with_fallback(1, X)
        assert gmm.n_components == 1

    def test_custom_params(self):
        rng = np.random.RandomState(42)
        X = rng.normal(0, 1, (100, 2))
        gmm = _fit_gmm_with_fallback(2, X, covariance_type='tied', n_init=1, max_iter=50)
        assert gmm.covariance_type == 'tied'

    def test_reproducibility(self):
        rng = np.random.RandomState(42)
        X = rng.normal(0, 1, (200, 2))
        gmm1 = _fit_gmm_with_fallback(2, X, random_state=42)
        gmm2 = _fit_gmm_with_fallback(2, X, random_state=42)
        np.testing.assert_array_equal(gmm1.means_, gmm2.means_)


class TestApplySingletGate:
    def test_basic_singlet_gate(self):
        df = _make_fcs_df()
        cfg = _make_cfg()
        result = apply_singlet_gate(df, 'FSC-A', 'FSC-H', cfg)
        df_out, is_singlet, ratio, median_ratio, lb, ub, cofactor, _, _, _, _ = result
        assert len(df_out) > 0
        assert 'Is_Singlet' in df_out.columns
        assert (df_out['Is_Singlet'] == True).all()
        assert cofactor == 150
        assert lb < median_ratio < ub

    def test_singlet_gate_with_width(self):
        df = _make_fcs_df()
        rng = np.random.RandomState(42)
        df['FSC-W'] = df['FSC-A'] * rng.normal(1.0, 0.02, size=len(df))
        cfg = _make_cfg()
        result = apply_singlet_gate(df, 'FSC-A', 'FSC-H', cfg, fsc_w_col='FSC-W')
        df_out = result[0]
        assert len(df_out) > 0
        assert 'Is_Singlet' in df_out.columns

    def test_singlet_gate_filters_doublets(self):
        df = _make_fcs_df()
        cfg = _make_cfg()
        result = apply_singlet_gate(df, 'FSC-A', 'FSC-H', cfg)
        df_out = result[0]
        assert len(df_out) < len(df)

    def test_singlet_gate_missing_width_col(self):
        df = _make_fcs_df()
        cfg = _make_cfg()
        result = apply_singlet_gate(df, 'FSC-A', 'FSC-H', cfg, fsc_w_col='NONEXISTENT')
        df_out = result[0]
        assert len(df_out) > 0
        assert result[7] is None


class TestIdentifyLiveCluster:
    def test_basic_live_identification(self):
        df = _make_fcs_df(n=2000)
        cfg = _make_cfg()
        best_params = {'cofactor': 50, 'n_components': 2, 'covariance_type': 'full'}
        channels = ['FSC-A', 'SSC-A']
        df_result, live_id, profiles = identify_live_cluster(df, best_params, channels, cfg)
        assert 'Is_Live' in df_result.columns
        assert 'Cluster' in df_result.columns
        assert 'MahalDist' in df_result.columns
        assert df_result['Is_Live'].sum() > 0
        assert isinstance(live_id, (int, np.integer))
        assert isinstance(profiles, pd.DataFrame)

    def test_live_cluster_fraction_reasonable(self):
        df = _make_fcs_df(n=2000)
        cfg = _make_cfg()
        best_params = {'cofactor': 50, 'n_components': 2, 'covariance_type': 'full'}
        channels = ['FSC-A', 'SSC-A']
        df_result, _, _ = identify_live_cluster(df, best_params, channels, cfg)
        live_pct = df_result['Is_Live'].mean() * 100
        assert 10 < live_pct < 99


class TestRemoveDebris:
    def test_basic_debris_removal(self):
        rng = np.random.RandomState(42)
        n = 2000
        fsc = rng.lognormal(mean=7, sigma=0.5, size=n)
        debris_fsc = rng.lognormal(mean=3, sigma=0.5, size=200)
        all_fsc = np.concatenate([fsc, debris_fsc])
        ssc = rng.lognormal(mean=6, sigma=0.5, size=len(all_fsc))
        df = pd.DataFrame({'FSC-A': all_fsc, 'SSC-A': ssc})
        cfg = _make_cfg()
        best_params = {'cofactor': 50}
        channels = ['FSC-A', 'SSC-A']
        df_result, debris_id, profiles = remove_debris(df, best_params, channels, cfg)
        assert 'Is_Live' in df_result.columns
        assert df_result['Is_Live'].sum() > 0

    def test_single_peak_no_debris(self):
        rng = np.random.RandomState(42)
        fsc = rng.normal(500, 50, size=1000)
        ssc = rng.normal(300, 30, size=1000)
        df = pd.DataFrame({'FSC-A': np.abs(fsc), 'SSC-A': np.abs(ssc)})
        cfg = _make_cfg()
        best_params = {'cofactor': 50}
        channels = ['FSC-A', 'SSC-A']
        df_result, debris_id, profiles = remove_debris(df, best_params, channels, cfg)
        assert 'Is_Live' in df_result.columns


class TestUnifiedGmmGate:
    def test_fit_and_apply_consistency(self):
        df_ref = _make_fcs_df(n=2000, seed=42)
        df_target = _make_fcs_df(n=1000, seed=99)
        cfg = _make_cfg()
        best_params = {'cofactor': 50, 'n_components': 2, 'covariance_type': 'full'}
        channels = ['FSC-A', 'SSC-A']

        gate_params = fit_unified_gmm_gate(df_ref, best_params, channels, cfg)
        assert 'live_mean' in gate_params
        assert 'live_cov' in gate_params
        assert 'live_cov_inv' in gate_params
        assert 'mahal_threshold' in gate_params
        assert 'gmm' in gate_params
        assert 'cofactor' in gate_params

        df_result, live_id, profiles = apply_unified_gmm_gate(df_target, channels, gate_params)
        assert 'Is_Live' in df_result.columns
        assert df_result['Is_Live'].sum() > 0

    def test_unified_gate_deterministic(self):
        df = _make_fcs_df(n=2000, seed=42)
        cfg = _make_cfg()
        best_params = {'cofactor': 50, 'n_components': 2, 'covariance_type': 'full'}
        channels = ['FSC-A', 'SSC-A']

        gate1 = fit_unified_gmm_gate(df, best_params, channels, cfg)
        gate2 = fit_unified_gmm_gate(df, best_params, channels, cfg)
        np.testing.assert_array_equal(gate1['live_mean'], gate2['live_mean'])


class TestUnifiedDebrisGate:
    def test_fit_and_apply(self):
        rng = np.random.RandomState(42)
        n = 2000
        fsc = rng.lognormal(mean=7, sigma=0.5, size=n)
        debris = rng.lognormal(mean=3, sigma=0.5, size=300)
        all_fsc = np.concatenate([fsc, debris])
        ssc = rng.lognormal(mean=6, sigma=0.5, size=len(all_fsc))
        df_ref = pd.DataFrame({'FSC-A': all_fsc, 'SSC-A': ssc})
        df_target = _make_fcs_df(n=1000, seed=99)

        cfg = _make_cfg()
        best_params = {'cofactor': 50}
        channels = ['FSC-A', 'SSC-A']

        gate_params = fit_unified_debris_gate(df_ref, best_params, channels, cfg)
        assert 'fsc_threshold' in gate_params
        assert 'cofactor' in gate_params
        assert 'has_debris_peak' in gate_params

        df_result, _, _ = apply_unified_debris_gate(df_target, channels, gate_params)
        assert 'Is_Live' in df_result.columns

    def test_no_debris_peak(self):
        rng = np.random.RandomState(42)
        fsc = rng.normal(500, 50, size=1000)
        ssc = rng.normal(300, 30, size=1000)
        df_ref = pd.DataFrame({'FSC-A': np.abs(fsc), 'SSC-A': np.abs(ssc)})

        cfg = _make_cfg()
        best_params = {'cofactor': 50}
        channels = ['FSC-A', 'SSC-A']

        gate_params = fit_unified_debris_gate(df_ref, best_params, channels, cfg)
        if not gate_params['has_debris_peak']:
            assert gate_params['fsc_threshold'] is None


class TestGateFluorescence1d:
    def test_unimodal_distribution(self):
        rng = np.random.RandomState(42)
        values = rng.normal(5, 1, size=500)
        cfg = _make_cfg()
        result = gate_fluorescence_1d(values, cfg)
        assert result['gating_status'] in ['Unimodal', 'Unimodal (Low Separation)', 'Bimodal']
        assert result['n_components'] >= 1
        assert result['gmm'] is not None

    def test_bimodal_distribution(self):
        rng = np.random.RandomState(42)
        neg = rng.normal(2, 0.5, size=350)
        pos = rng.normal(8, 1.0, size=150)
        values = np.concatenate([neg, pos])
        cfg = _make_cfg()
        result = gate_fluorescence_1d(values, cfg)
        assert result['n_components'] == 2
        assert result['gating_status'] == 'Bimodal'
        assert result['threshold'] is not None
        assert 0 < result['pct_positive'] < 100

    def test_external_threshold(self):
        rng = np.random.RandomState(42)
        values = rng.normal(5, 1, size=500)
        cfg = _make_cfg()
        result = gate_fluorescence_1d(values, cfg, external_threshold=5.0)
        assert result['gating_status'] == 'Control-Based'
        assert result['threshold'] == 5.0
        assert result['pct_positive'] >= 0

    def test_insufficient_events(self):
        values = np.array([1.0, 2.0, 3.0])
        cfg = _make_cfg()
        result = gate_fluorescence_1d(values, cfg)
        assert result['gating_status'] == 'Insufficient Events'
        assert result['n_components'] == 0

    def test_constant_values(self):
        values = np.ones(100) * 5.0
        cfg = _make_cfg()
        result = gate_fluorescence_1d(values, cfg)
        assert result['gating_status'] == 'Constant Values'

    def test_empty_result_structure(self):
        result = _empty_result(0, "Test Status")
        assert result['n_components'] == 0
        assert result['gating_status'] == 'Test Status'
        assert result['threshold'] is None
        assert result['gmm'] is None


class TestFindDecisionBoundary:
    def test_well_separated_gmm(self):
        rng = np.random.RandomState(42)
        X1 = rng.normal(0, 0.5, size=200).reshape(-1, 1)
        X2 = rng.normal(10, 0.5, size=200).reshape(-1, 1)
        X = np.vstack([X1, X2])
        gmm = _fit_gmm_with_fallback(2, X)
        boundary = _find_decision_boundary(gmm, X)
        assert 3 < boundary < 7

    def test_returns_mean_on_failure(self):
        rng = np.random.RandomState(42)
        X = rng.normal(5, 1, size=100).reshape(-1, 1)
        gmm = _fit_gmm_with_fallback(1, X)
        boundary = _find_decision_boundary(gmm, X)
        mean_of_means = np.mean(gmm.means_[:, 0])
        assert boundary == pytest.approx(mean_of_means, abs=0.01)


class TestComputeFprThreshold:
    def test_basic_fpr(self):
        rng = np.random.RandomState(42)
        values = rng.normal(5, 1, size=10000)
        threshold = compute_fpr_threshold(values, fpr=0.01)
        pct_above = np.mean(values >= threshold) * 100
        assert 0.5 < pct_above < 2.0

    def test_fpr_zero(self):
        values = np.array([1, 2, 3, 4, 5])
        threshold = compute_fpr_threshold(values, fpr=0.0)
        assert threshold >= values.max()

    def test_fpr_one(self):
        values = np.array([1, 2, 3, 4, 5])
        threshold = compute_fpr_threshold(values, fpr=1.0)
        assert threshold <= values.min()


class TestComputeSiOptimalThreshold:
    def test_basic_si(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(2, 0.5, size=500)
        exp = rng.normal(8, 1.0, size=500)
        threshold, si, thresholds, si_values = compute_si_optimal_threshold(ctrl, exp)
        assert threshold is not None
        assert si > 0
        assert len(thresholds) > 0
        assert len(si_values) > 0

    def test_overlapping_distributions(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(5, 1, size=500)
        exp = rng.normal(5.5, 1, size=500)
        threshold, si, _, _ = compute_si_optimal_threshold(ctrl, exp)
        assert si < 5


class TestComputeThresholdSensitivity:
    def test_basic_sensitivity(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(2, 0.5, size=500)
        exp = rng.normal(8, 1.0, size=500)
        results = compute_threshold_sensitivity(ctrl, exp)
        assert len(results) == 50
        assert 'percentile' in results[0]
        assert 'threshold' in results[0]
        assert 'delta_pct_positive' in results[0]

    def test_custom_range(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(2, 0.5, size=500)
        exp = rng.normal(8, 1.0, size=500)
        results = compute_threshold_sensitivity(ctrl, exp, pct_range=(90, 99), n_steps=20)
        assert len(results) == 20
        assert results[0]['percentile'] == pytest.approx(90, abs=0.5)
        assert results[-1]['percentile'] == pytest.approx(99, abs=0.5)


class TestCompareGroups:
    def test_basic_comparison(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(2, 0.5, size=500)
        exp = rng.normal(8, 1.0, size=500)
        result = compare_groups(ctrl, exp)
        assert 'MFI_Control' in result
        assert 'MFI_Experimental' in result
        assert 'Cohens_d' in result
        assert 'KS_Statistic' in result
        assert 'KS_pValue' in result
        assert result['Cohens_d'] > 0

    def test_with_threshold(self):
        rng = np.random.RandomState(42)
        ctrl = rng.normal(2, 0.5, size=500)
        exp = rng.normal(8, 1.0, size=500)
        result = compare_groups(ctrl, exp, threshold=5.0)
        assert 'Threshold' in result
        assert 'Pct_Positive_Control' in result
        assert 'Pct_Positive_Experimental' in result
        assert 'Delta_Pct_Positive' in result
        assert result['Pct_Positive_Experimental'] > result['Pct_Positive_Control']


class TestComputeControlThresholds:
    def test_percentile_method(self):
        df = _make_fluor_df()
        cfg = _make_cfg(control={'threshold_method': 'percentile', 'percentile_value': 99})
        thresholds, stats = compute_control_thresholds(df, ['FL1-A', 'FL2-A'], cfg)
        assert 'FL1-A' in thresholds
        assert 'FL2-A' in thresholds
        assert len(stats) == 2
        assert stats[0]['Method'] == 'P99'

    def test_fpr_method(self):
        df = _make_fluor_df()
        cfg = _make_cfg(control={'threshold_method': 'fpr', 'fpr': 0.01})
        thresholds, stats = compute_control_thresholds(df, ['FL1-A'], cfg)
        assert 'FL1-A' in thresholds
        assert stats[0]['Method'] == 'FPR=0.01'

    def test_mean_sd_method(self):
        df = _make_fluor_df()
        cfg = _make_cfg(control={'threshold_method': 'mean_sd', 'n_sd': 2.576})
        thresholds, stats = compute_control_thresholds(df, ['FL1-A'], cfg)
        assert 'FL1-A' in thresholds

    def test_gmm_method(self):
        df = _make_fluor_df()
        cfg = _make_cfg(control={'threshold_method': 'gmm'})
        thresholds, stats = compute_control_thresholds(df, ['FL1-A'], cfg)
        assert 'FL1-A' in thresholds

    def test_insufficient_events(self):
        df = pd.DataFrame({'FL1-A': [1.0, 2.0]})
        cfg = _make_cfg()
        thresholds, stats = compute_control_thresholds(df, ['FL1-A'], cfg)
        assert 'FL1-A' not in thresholds
        assert stats[0]['Status'] == 'Insufficient Events'

    def test_missing_channel(self):
        df = _make_fluor_df()
        cfg = _make_cfg()
        thresholds, stats = compute_control_thresholds(df, ['NONEXISTENT-A'], cfg)
        assert 'NONEXISTENT-A' not in thresholds


class TestComputeUnifiedFluorThresholds:
    def test_basic_unified_thresholds(self):
        df = _make_fluor_df()
        cfg = _make_cfg()
        thresholds, stats = compute_unified_fluor_thresholds(df, ['FL1-A', 'FL2-A'], cfg)
        assert 'FL1-A' in thresholds
        assert 'FL2-A' in thresholds
        assert len(stats) == 2

    def test_missing_channel(self):
        df = _make_fluor_df()
        cfg = _make_cfg()
        thresholds, stats = compute_unified_fluor_thresholds(df, ['NONEXISTENT-A'], cfg)
        assert 'NONEXISTENT-A' not in thresholds


class TestAnalyzeAllFluorescence:
    def test_basic_analysis(self):
        df = _make_fluor_df()
        cfg = _make_cfg()
        results, detail_rows = analyze_all_fluorescence(df, ['FL1-A', 'FL2-A'], cfg)
        assert 'FL1-A' in results
        assert 'FL2-A' in results
        assert len(detail_rows) == 2
        for row in detail_rows:
            assert 'Gating_Status' in row

    def test_with_control_thresholds(self):
        df = _make_fluor_df()
        cfg = _make_cfg()
        control_thresholds = {'FL1-A': 5.0}
        results, detail_rows = analyze_all_fluorescence(df, ['FL1-A'], cfg, control_thresholds=control_thresholds)
        assert results['FL1-A']['gating_status'] == 'Control-Based'

    def test_insufficient_events(self):
        df = pd.DataFrame({'FL1-A': [1.0, 2.0, 3.0]})
        cfg = _make_cfg()
        results, detail_rows = analyze_all_fluorescence(df, ['FL1-A'], cfg)
        assert results['FL1-A']['gating_status'] == 'Insufficient Events'
