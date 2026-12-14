import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.statistical_correction import StatisticalColorCorrection


def make_rgb(h=64, w=64, mean=(110, 115, 100), std=(20, 20, 20), dtype=np.uint8, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(loc=mean, scale=std, size=(h, w, 3)).clip(0, 255)
    return img.astype(dtype)


def make_ir(h=64, w=64, mean=120, std=15, dtype=np.uint8, seed=1):
    rng = np.random.default_rng(seed)
    img = rng.normal(loc=mean, scale=std, size=(h, w)).clip(0, 255)
    return img.astype(dtype)


def make_element(image, is_ir=False, markup=None):
    return DataElement(image=image, markup=markup or [], is_ir=is_ir)


@pytest.fixture
def sample_pair():
    rgb = make_element(make_rgb(seed=10), is_ir=False)
    ir = make_element(make_ir(seed=11), is_ir=True)
    return ir, rgb


@pytest.fixture
def ref_stats():
    return {
        "rgb_mean": [112.0, 118.0, 105.0],
        "rgb_std": [44.0, 43.0, 41.0],
        "ir_mean": 125.0,
        "ir_std": 28.0,
    }


# ---------- 1. Валидация ----------

def test_outlier_percentile_clamped():
    # верхнее значение зажимается
    algo = StatisticalColorCorrection(outlier_percentile=100.0)
    assert algo.outlier_percentile == StatisticalColorCorrection.PERCENTILE_MAX
    # отрицательное значение — ошибка (см. set_params)
    with pytest.raises(ValueError):
        StatisticalColorCorrection(outlier_percentile=-5.0)


# ---------- 2. Коррекция RGB / IR ----------

def test_rgb_stats_approach_reference(sample_pair, ref_stats):
    ir, rgb = sample_pair
    # Для точного совпадения по std используем полные статистики
    algo = StatisticalColorCorrection(
        reference_stats=ref_stats,
        use_robust_stats=False,
    )
    _, out_rgb = algo.apply(ir, rgb)

    out_mean = out_rgb.image.reshape(-1, 3).mean(axis=0)
    out_std = out_rgb.image.reshape(-1, 3).std(axis=0)

    assert np.allclose(out_mean, ref_stats["rgb_mean"], atol=2.0)
    assert np.allclose(out_std, ref_stats["rgb_std"], atol=2.0)


def test_ir_corrected_when_enabled(sample_pair, ref_stats):
    ir, rgb = sample_pair
    algo = StatisticalColorCorrection(
        reference_stats=ref_stats,
        apply_to_ir=True,
        use_robust_stats=False,
    )
    out_ir, _ = algo.apply(ir, rgb)

    out_mean = out_ir.image.reshape(-1).mean()
    out_std = out_ir.image.reshape(-1).std()
    assert np.isclose(out_mean, ref_stats["ir_mean"], atol=2.0)
    assert np.isclose(out_std, ref_stats["ir_std"], atol=2.0)


def test_rgb_robust_stats_do_not_equal_full(sample_pair, ref_stats):
    """Робастные статистики дают другое преобразование, чем полные."""
    ir, rgb = sample_pair
    algo_r = StatisticalColorCorrection(reference_stats=ref_stats, use_robust_stats=True)
    algo_f = StatisticalColorCorrection(reference_stats=ref_stats, use_robust_stats=False)

    _, out_r = algo_r.apply(make_element(rgb.image.copy()), make_element(ir.image.copy())) if False else (None, None)
    # корректнее: не мутируем фикстуры, делаем копии
    ir_copy = make_element(ir.image.copy(), is_ir=True)
    rgb_copy = make_element(rgb.image.copy(), is_ir=False)
    _, out_r = algo_r.apply(ir_copy, rgb_copy)

    ir_copy2 = make_element(ir.image.copy(), is_ir=True)
    rgb_copy2 = make_element(rgb.image.copy(), is_ir=False)
    _, out_f = algo_f.apply(ir_copy2, rgb_copy2)

    assert not np.allclose(out_r.image, out_f.image)


# ---------- 3. reference_elements ----------

def test_reference_elements_auto_stats():
    ref_rgb = make_element(make_rgb(mean=(100, 100, 100), std=(20, 20, 20), seed=2), False)
    ref_ir = make_element(make_ir(mean=100, std=10, seed=3), True)

    ir = make_element(make_ir(mean=150, std=30, seed=4), True)
    rgb = make_element(make_rgb(mean=(150, 140, 130), std=(40, 35, 30), seed=5), False)

    algo = StatisticalColorCorrection(
        reference_stats=None,
        reference_elements=[(ref_rgb, ref_ir)],
        apply_to_ir=True,
        use_robust_stats=False,  # для точности на синтетических данных
    )
    out_ir, out_rgb = algo.apply(ir, rgb)

    out_rgb_mean = out_rgb.image.reshape(-1, 3).mean(axis=0)
    assert np.allclose(out_rgb_mean, [100, 100, 100], atol=3.0)

    out_ir_mean = out_ir.image.reshape(-1).mean()
    assert np.isclose(out_ir_mean, 100.0, atol=3.0)