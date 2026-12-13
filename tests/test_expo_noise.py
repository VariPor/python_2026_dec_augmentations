import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.expo_noise import ExponentialNoise


# вспомогательные фабрики

def make_element(h=32, w=32, c=3, dtype=np.uint8, is_ir=True, fill=100):
    if c is None:
        image = np.full((h, w), fill, dtype=dtype)
    else:
        image = np.full((h, w, c), fill, dtype=dtype)
    return DataElement(image=image, markup=[], is_ir=is_ir)


def make_pair(h=32, w=32):
    ir = make_element(h, w, c=None, is_ir=True, fill=100)
    rgb = make_element(h, w, c=3, is_ir=False, fill=120)
    return ir, rgb




class TestInitAndParams:
    def test_defaults(self):
        algo = ExponentialNoise()
        assert algo.name == "ExponentialNoise"
        assert algo.scale is None
        assert algo.scale_range == (4.0, 14.0)
        assert algo.params["scale_min"] == 4.0
        assert algo.params["scale_max"] == 14.0

    def test_fixed_scale_is_clamped_high(self):
        algo = ExponentialNoise(scale=999.0)
        assert algo.scale == 14.0

    def test_fixed_scale_is_clamped_low(self):
        algo = ExponentialNoise(scale=0.001)
        assert algo.scale == 4.0

    def test_fixed_scale_inside_range(self):
        algo = ExponentialNoise(scale=7.5)
        assert algo.scale == 7.5

    def test_custom_range_is_clamped_to_global(self):
        algo = ExponentialNoise(scale_min=1.0, scale_max=100.0)
        assert algo.scale_range == (4.0, 14.0)

    def test_custom_range_inside_global(self):
        algo = ExponentialNoise(scale_min=5.0, scale_max=9.0)
        assert algo.scale_range == (5.0, 9.0)

    def test_invalid_negative_scale_raises(self):
        with pytest.raises(ValueError):
            ExponentialNoise(scale=-1.0)

    def test_invalid_negative_range_raises(self):
        with pytest.raises(ValueError):
            ExponentialNoise(scale_min=-1.0, scale_max=8.0)

    def test_invalid_reversed_range_raises(self):
        with pytest.raises(ValueError):
            ExponentialNoise(scale_min=9.0, scale_max=5.0)

    def test_set_params_updates_scale(self):
        algo = ExponentialNoise()
        algo.set_params(scale=6.0)
        assert algo.scale == 6.0

    def test_set_params_clamps_new_scale(self):
        algo = ExponentialNoise()
        algo.set_params(scale=1000.0)
        assert algo.scale == 14.0

    def test_set_params_none_resets_to_random(self):
        algo = ExponentialNoise(scale=6.0)
        algo.set_params(scale=None)
        assert algo.scale is None

    def test_seed_is_stored(self):
        algo = ExponentialNoise(seed=123)
        assert algo._seed == 123



class TestSampleScale:
    def test_fixed_scale_returns_fixed(self):
        algo = ExponentialNoise(scale=7.0)
        for _ in range(10):
            assert algo._sample_scale() == 7.0

    def test_random_scale_inside_range(self):
        algo = ExponentialNoise(scale=None, scale_min=5.0, scale_max=9.0)
        samples = [algo._sample_scale() for _ in range(200)]
        assert all(5.0 <= s <= 9.0 for s in samples)
        assert len(set(samples)) > 1

    def test_random_scale_deterministic_with_seed(self):
        a1 = ExponentialNoise(seed=42)
        a2 = ExponentialNoise(seed=42)
        seq1 = [a1._sample_scale() for _ in range(20)]
        seq2 = [a2._sample_scale() for _ in range(20)]
        assert seq1 == seq2

    def test_random_scale_differs_with_different_seed(self):
        a1 = ExponentialNoise(seed=1)
        a2 = ExponentialNoise(seed=2)
        seq1 = [a1._sample_scale() for _ in range(20)]
        seq2 = [a2._sample_scale() for _ in range(20)]
        assert seq1 != seq2



class TestApply:
    def test_rgb_untouched(self):
        algo = ExponentialNoise(scale=6.0)
        ir, rgb = make_pair()
        rgb_before = rgb.image.copy()
        algo.apply(ir, rgb)
        np.testing.assert_array_equal(rgb.image, rgb_before)

    def test_ir_changed(self):
        algo = ExponentialNoise(scale=6.0)
        ir, rgb = make_pair()
        ir_before = ir.image.copy()
        algo.apply(ir, rgb)
        assert not np.array_equal(ir.image, ir_before)

    def test_output_dtype_preserved_uint8(self):
        algo = ExponentialNoise(scale=6.0)
        ir, rgb = make_pair()
        algo.apply(ir, rgb)
        assert ir.image.dtype == np.uint8

    def test_output_shape_preserved(self):
        algo = ExponentialNoise(scale=6.0)
        ir, rgb = make_pair(h=48, w=64)
        algo.apply(ir, rgb)
        assert ir.image.shape == (48, 64)

    def test_noise_is_positive_on_average(self):
        algo = ExponentialNoise(scale=10.0)
        ir, rgb = make_pair(h=128, w=128)
        mean_before = ir.image.mean()
        algo.apply(ir, rgb)
        mean_after = ir.image.mean()
        assert mean_after > mean_before

    def test_noise_zero_mean_claim_is_false(self):
        algo = ExponentialNoise(scale=14.0)
        ir = make_element(h=256, w=256, c=None, fill=0)
        rgb = make_element(h=256, w=256, c=3, fill=0)
        algo.apply(ir, rgb)
        assert ir.image.mean() > 0 

    def test_deterministic_with_seed(self):
        ir1, rgb1 = make_pair()
        ir2, rgb2 = make_pair()
        ExponentialNoise(seed=7, scale=6.0).apply(ir1, rgb1)
        ExponentialNoise(seed=7, scale=6.0).apply(ir2, rgb2)
        np.testing.assert_array_equal(ir1.image, ir2.image)

    def test_different_seed_gives_different_result(self):
        ir1, rgb1 = make_pair()
        ir2, rgb2 = make_pair()
        ExponentialNoise(seed=1, scale=6.0).apply(ir1, rgb1)
        ExponentialNoise(seed=2, scale=6.0).apply(ir2, rgb2)
        assert not np.array_equal(ir1.image, ir2.image)

    def test_empty_image_raises(self):
        algo = ExponentialNoise(scale=6.0)
        bad = DataElement(image=np.array([], dtype=np.uint8), markup=[], is_ir=True)
        rgb = make_element()
        with pytest.raises(ValueError):
            algo.apply(bad, rgb)

    def test_invalid_ndim_raises(self):
        algo = ExponentialNoise(scale=6.0)
        bad = DataElement(
            image=np.zeros((4, 4, 4, 4), dtype=np.uint8), markup=[], is_ir=True
        )
        rgb = make_element()
        with pytest.raises(ValueError):
            algo.apply(bad, rgb)

    def test_values_within_uint8_range(self):
        algo = ExponentialNoise(scale=14.0)
        ir, rgb = make_pair(h=64, w=64)
        algo.apply(ir, rgb)
        assert ir.image.min() >= 0
        assert ir.image.max() <= 255



class TestDescribe:
    def test_describe_fixed(self):
        algo = ExponentialNoise(scale=6.0)
        assert "фиксированный" in algo.describe()
        assert "6" in algo.describe()

    def test_describe_random(self):
        algo = ExponentialNoise()
        text = algo.describe()
        assert "случайный" in text
        assert "4" in text and "14" in text