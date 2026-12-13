import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.histogram_equalization import HistogramEqualizationY


# --------------------------------------------------------------------------- #
#  Вспомогательные функции
# --------------------------------------------------------------------------- #
def make_rgb(h: int = 64, w: int = 64, dtype=np.uint8, seed: int = 0) -> np.ndarray:
    """Случайное RGB-изображение в заданном dtype."""
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return rng.random((h, w, 3), dtype=np.float32)


def make_ir(h: int = 64, w: int = 64, dtype=np.uint8, seed: int = 0) -> np.ndarray:
    """Случайное одноканальное ИК-изображение."""
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return rng.random((h, w), dtype=np.float32)


def make_ir_3ch(h: int = 64, w: int = 64, dtype=np.uint8, seed: int = 0) -> np.ndarray:
    """Трёхканальное ИК-изображение (все каналы одинаковые)."""
    base = make_ir(h, w, dtype, seed)
    return np.stack([base, base, base], axis=-1)


def make_element(image: np.ndarray, is_ir: bool, markup=None) -> DataElement:
    if markup is None:
        markup = [{
            "image_n": 0,
            "track_id": 1,
            "class_id": 0,
            "x": 10, "y": 10, "width": 20, "height": 20,
            "is_occluded": False,
            "is_truncated": False,
        }]
    return DataElement(image=image, markup=markup, is_ir=is_ir)


class TestBasic:
    def test_apply_returns_two_elements(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(), is_ir=True)
        rgb = make_element(make_rgb(), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert isinstance(out_ir, DataElement)
        assert isinstance(out_rgb, DataElement)

    def test_shape_preserved(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(50, 70), is_ir=True)
        rgb = make_element(make_rgb(50, 70), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.shape == ir.image.shape
        assert out_rgb.image.shape == rgb.image.shape

    def test_dtype_preserved_uint8(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(dtype=np.uint8), is_ir=True)
        rgb = make_element(make_rgb(dtype=np.uint8), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.dtype == np.uint8
        assert out_rgb.image.dtype == np.uint8

    def test_dtype_preserved_float32(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(dtype=np.float32), is_ir=True)
        rgb = make_element(make_rgb(dtype=np.float32), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.dtype == np.float32
        assert out_rgb.image.dtype == np.float32

    def test_range_uint8(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(dtype=np.uint8), is_ir=True)
        rgb = make_element(make_rgb(dtype=np.uint8), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.min() >= 0 and out_ir.image.max() <= 255
        assert out_rgb.image.min() >= 0 and out_rgb.image.max() <= 255

    def test_range_float32(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(dtype=np.float32), is_ir=True)
        rgb = make_element(make_rgb(dtype=np.float32), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.min() >= 0.0 and out_ir.image.max() <= 1.0
        assert out_rgb.image.min() >= 0.0 and out_rgb.image.max() <= 1.0

    def test_markup_preserved(self):
        markup = [{
            "image_n": 5, "track_id": 42, "class_id": 1,
            "x": 3, "y": 4, "width": 10, "height": 20,
            "is_occluded": True, "is_truncated": False,
        }]
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(), is_ir=True, markup=markup)
        rgb = make_element(make_rgb(), is_ir=False, markup=markup)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.markup == markup
        assert out_rgb.markup == markup
        # объект разметки не должен быть заменён
        assert out_ir.markup is markup
        assert out_rgb.markup is markup

    def test_is_ir_flag_preserved(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(), is_ir=True)
        rgb = make_element(make_rgb(), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.is_ir is True
        assert out_rgb.is_ir is False

    def test_deterministic(self):
        alg = HistogramEqualizationY(seed=123)
        ir = make_element(make_ir(seed=7), is_ir=True)
        rgb = make_element(make_rgb(seed=7), is_ir=False)
        a_ir, a_rgb = alg.apply(ir, rgb)
        b_ir, b_rgb = alg.apply(
            make_element(make_ir(seed=7), is_ir=True),
            make_element(make_rgb(seed=7), is_ir=False),
        )
        np.testing.assert_array_equal(a_ir.image, b_ir.image)
        np.testing.assert_array_equal(a_rgb.image, b_rgb.image)



class TestParams:
    def test_default_params(self):
        alg = HistogramEqualizationY()
        assert alg.clip_limit == pytest.approx(0.01)
        assert alg.tile_grid_size == (8, 8)

    def test_clip_limit_clamped_low(self):
        alg = HistogramEqualizationY(clip_limit=1e-9)
        assert alg.clip_limit == pytest.approx(alg.CLIP_LIMIT_MIN)

    def test_clip_limit_clamped_high(self):
        alg = HistogramEqualizationY(clip_limit=100.0)
        assert alg.clip_limit == pytest.approx(alg.CLIP_LIMIT_MAX)

    def test_clip_limit_negative_raises(self):
        with pytest.raises(ValueError):
            HistogramEqualizationY(clip_limit=-0.1)

    def test_clip_limit_zero_raises(self):
        with pytest.raises(ValueError):
            HistogramEqualizationY(clip_limit=0.0)

    def test_clip_limit_non_numeric_raises(self):
        with pytest.raises(ValueError):
            HistogramEqualizationY(clip_limit="abc")

    def test_tile_grid_valid(self):
        alg = HistogramEqualizationY(tile_grid_size=(4, 6))
        assert alg.tile_grid_size == (4, 6)

    def test_tile_grid_list_accepted(self):
        alg = HistogramEqualizationY(tile_grid_size=[3, 5])
        assert alg.tile_grid_size == (3, 5)

    @pytest.mark.parametrize("bad", [(0, 8), (8, 0), (-1, 8), (8, -1)])
    def test_tile_grid_non_positive_raises(self, bad):
        with pytest.raises(ValueError):
            HistogramEqualizationY(tile_grid_size=bad)

    @pytest.mark.parametrize("bad", [(8,), (8, 8, 8), "88", 8])
    def test_tile_grid_wrong_shape_raises(self, bad):
        with pytest.raises(ValueError):
            HistogramEqualizationY(tile_grid_size=bad)

    def test_set_params_returns_self(self):
        alg = HistogramEqualizationY()
        assert alg.set_params(clip_limit=0.05) is alg


class TestIR:
    def test_ir_2d_input(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(2 if False else 64, 64), is_ir=True)
        assert ir.image.ndim == 2
        out_ir, _ = alg.apply(ir, make_element(make_rgb(), is_ir=False))
        assert out_ir.image.ndim == 2

    def test_ir_3ch_input(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir_3ch(), is_ir=True)
        assert ir.image.ndim == 3
        out_ir, _ = alg.apply(ir, make_element(make_rgb(), is_ir=False))
        assert out_ir.image.ndim == 3
        # все каналы должны быть одинаковыми (I = Q = 0)
        np.testing.assert_array_equal(out_ir.image[:, :, 0], out_ir.image[:, :, 1])
        np.testing.assert_array_equal(out_ir.image[:, :, 0], out_ir.image[:, :, 2])

    def test_ir_not_affected_by_rgb(self):
        """Смена RGB-входа не должна менять результат для ИК."""
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(seed=3), is_ir=True)

        rgb_a = make_element(make_rgb(seed=1), is_ir=False)
        rgb_b = make_element(make_rgb(seed=2), is_ir=False)

        out_ir_a, _ = alg.apply(ir, rgb_a)
        out_ir_b, _ = alg.apply(ir, rgb_b)
        np.testing.assert_array_equal(out_ir_a.image, out_ir_b.image)


class TestRGB:
    def test_rgb_output_shape(self):
        alg = HistogramEqualizationY()
        rgb = make_element(make_rgb(48, 80), is_ir=False)
        _, out_rgb = alg.apply(make_element(make_ir(48, 80), is_ir=True), rgb)
        assert out_rgb.image.shape == (48, 80, 3)

    def test_rgb_wrong_channels_raises(self):
        alg = HistogramEqualizationY()
        bad = np.zeros((32, 32, 4), dtype=np.uint8)
        rgb = make_element(bad, is_ir=False)
        with pytest.raises(ValueError):
            alg.apply(make_element(make_ir(32, 32), is_ir=True), rgb)

    def test_rgb_not_affected_by_ir(self):
        """Смена ИК-входа не должна менять результат для RGB."""
        alg = HistogramEqualizationY()
        rgb = make_element(make_rgb(seed=3), is_ir=False)

        ir_a = make_element(make_ir(seed=1), is_ir=True)
        ir_b = make_element(make_ir(seed=2), is_ir=True)

        _, out_rgb_a = alg.apply(ir_a, rgb)
        _, out_rgb_b = alg.apply(ir_b, rgb)
        np.testing.assert_array_equal(out_rgb_a.image, out_rgb_b.image)

    def test_rgb_gray_image_uses_all_channels(self):
        """Если RGB на самом деле серое (R=G=B), YIQ даст I=Q=0, цвет должен сохраниться."""
        alg = HistogramEqualizationY()
        base = make_ir(64, 64, dtype=np.uint8, seed=1)
        rgb_arr = np.stack([base, base, base], axis=-1)
        rgb = make_element(rgb_arr, is_ir=False)
        _, out_rgb = alg.apply(make_element(make_ir(), is_ir=True), rgb)
        # R, G, B должны остаться равными
        np.testing.assert_allclose(out_rgb.image[:, :, 0], out_rgb.image[:, :, 1], atol=1)
        np.testing.assert_allclose(out_rgb.image[:, :, 0], out_rgb.image[:, :, 2], atol=1)


class TestEdgeCases:
    def test_small_image(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(2, 2), is_ir=True)
        rgb = make_element(make_rgb(2, 2), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.shape == (2, 2)
        assert out_rgb.image.shape == (2, 2, 3)

    def test_1x1_image(self):
        alg = HistogramEqualizationY()
        ir = make_element(np.array([[128]], dtype=np.uint8), is_ir=True)
        rgb = make_element(np.array([[[128, 128, 128]]], dtype=np.uint8), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.shape == (1, 1)
        assert out_rgb.image.shape == (1, 1, 3)

    def test_all_black(self):
        alg = HistogramEqualizationY()
        ir = make_element(np.zeros((32, 32), dtype=np.uint8), is_ir=True)
        rgb = make_element(np.zeros((32, 32, 3), dtype=np.uint8), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        # Полностью чёрное изображение не должно «взорваться»
        assert out_ir.image.min() == 0 and out_ir.image.max() == 0
        assert out_rgb.image.min() == 0 and out_rgb.image.max() == 0

    def test_all_white(self):
        alg = HistogramEqualizationY()
        ir = make_element(np.full((32, 32), 255, dtype=np.uint8), is_ir=True)
        rgb = make_element(np.full((32, 32, 3), 255, dtype=np.uint8), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.min() == 255 and out_ir.image.max() == 255
        assert out_rgb.image.min() == 255 and out_rgb.image.max() == 255

    def test_tile_grid_larger_than_image(self):
        """tile_grid_size > размеров изображения должен клампиться, а не падать."""
        alg = HistogramEqualizationY(tile_grid_size=(100, 100))
        ir = make_element(make_ir(16, 16), is_ir=True)
        rgb = make_element(make_rgb(16, 16), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.shape == (16, 16)
        assert out_rgb.image.shape == (16, 16, 3)

    def test_empty_image_raises(self):
        alg = HistogramEqualizationY()
        ir = make_element(np.empty((0, 0), dtype=np.uint8), is_ir=True)
        rgb = make_element(make_rgb(), is_ir=False)
        with pytest.raises(ValueError):
            alg.apply(ir, rgb)

    def test_non_square_image(self):
        alg = HistogramEqualizationY()
        ir = make_element(make_ir(30, 90), is_ir=True)
        rgb = make_element(make_rgb(30, 90), is_ir=False)
        out_ir, out_rgb = alg.apply(ir, rgb)
        assert out_ir.image.shape == (30, 90)
        assert out_rgb.image.shape == (30, 90, 3)


class TestContrastControl:
    def test_small_object_survives(self):
        """
        Мелкий тёмный объект на светлом фоне не должен полностью исчезнуть
        (т.е. его яркость должна отличаться от фона после обработки).
        """
        alg = HistogramEqualizationY(clip_limit=0.01, tile_grid_size=(8, 8))
        img = np.full((64, 64), 200, dtype=np.uint8)
        img[28:36, 28:36] = 20  # мелкий тёмный объект
        ir = make_element(img, is_ir=True)
        rgb = make_element(np.stack([img] * 3, axis=-1), is_ir=False)

        out_ir, out_rgb = alg.apply(ir, rgb)

        obj_mean = out_ir.image[28:36, 28:36].mean()
        bg_mean = out_ir.image[0:10, 0:10].mean()
        assert abs(float(obj_mean) - float(bg_mean)) > 5.0, (
            f"Мелкий объект слился с фоном: obj={obj_mean}, bg={bg_mean}"
        )

    def test_noise_not_amplified(self):
        """
        На почти однородном изображении с шумом дисперсия не должна
        раздуваться до максимума (контроль контраста работает).
        """
        rng = np.random.default_rng(0)
        base = 128
        img = (base + rng.integers(-5, 6, size=(64, 64))).astype(np.uint8)
        ir = make_element(img, is_ir=True)
        rgb = make_element(np.stack([img] * 3, axis=-1), is_ir=False)

        alg = HistogramEqualizationY(clip_limit=0.01, tile_grid_size=(8, 8))
        out_ir, _ = alg.apply(ir, rgb)

        # Дисперсия выросла, но не до 255^2 (как было бы без clipping)
        assert out_ir.image.std() < 80, (
            f"Шум слишком усилен: std={out_ir.image.std()}"
        )

    def test_clip_limit_effect(self):
        """
        Чем меньше clip_limit, тем слабее должен быть эффект (ближе к исходнику).
        """
        img = make_ir(64, 64, dtype=np.uint8, seed=0)
        ir = make_element(img, is_ir=True)
        rgb = make_element(make_rgb(), is_ir=False)

        out_soft, _ = HistogramEqualizationY(clip_limit=0.001).apply(ir, rgb)
        out_hard, _ = HistogramEqualizationY(clip_limit=0.5).apply(ir, rgb)

        diff_soft = np.abs(out_soft.image.astype(np.int32) - img.astype(np.int32)).mean()
        diff_hard = np.abs(out_hard.image.astype(np.int32) - img.astype(np.int32)).mean()

        assert diff_hard >= diff_soft, (
            f"clip_limit=0.5 должен менять сильнее, чем 0.001: "
            f"soft={diff_soft}, hard={diff_hard}"
        )


class TestDescribe:
    def test_describe_returns_string(self):
        alg = HistogramEqualizationY()
        desc = alg.describe()
        assert isinstance(desc, str)
        assert len(desc) > 0

    def test_describe_mentions_y(self):
        alg = HistogramEqualizationY()
        assert "Y" in alg.describe()

    def test_describe_mentions_params(self):
        alg = HistogramEqualizationY(clip_limit=0.05, tile_grid_size=(4, 4))
        desc = alg.describe()
        assert "0.05" in desc
        assert "(4, 4)" in desc