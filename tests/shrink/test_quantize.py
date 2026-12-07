import numpy as np
import pytest

from smolvec.shrink.quantize import (
    PRECISIONS,
    Int8Ranges,
    bytes_per_vector,
    decode,
    encode_binary,
    encode_int8,
    is_unit_length,
    truncate,
)


def _data(n=500, d=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def test_float16_round_trip_is_close():
    x = _data()
    y = decode(x, "float16")
    assert y.dtype == np.float32
    assert np.max(np.abs(x - y)) < 1e-2


def test_float16_clips_instead_of_overflowing():
    x = np.array([[1e6, -1e6, 1.0]], np.float32)
    assert np.all(np.isfinite(decode(x, "float16")))


def test_float32_is_unchanged():
    x = _data()
    assert np.array_equal(decode(x, "float32"), x)


def test_int8_ranges_come_from_data_per_dimension():
    x = _data()
    x[:, 3] *= 100.0
    r = Int8Ranges.fit(x)
    assert np.allclose(r.lo, x.min(axis=0))
    assert np.allclose(r.lo + r.diff, x.max(axis=0))


def test_int8_round_trip_error_is_within_one_step():
    x = _data()
    r = Int8Ranges.fit(x)
    y = decode(x, "int8", r)
    step = r.diff / 255.0
    assert np.all(np.abs(x - y) <= step[None, :] * 0.5 + 1e-6)


def test_int8_clips_values_outside_the_fitted_range():
    x = _data()
    r = Int8Ranges.fit(x)
    codes = encode_int8(x * 10, r)
    assert codes.dtype == np.uint8
    assert codes.min() == 0 and codes.max() == 255


def test_int8_constant_dimension_does_not_divide_by_zero():
    x = _data()
    x[:, 0] = 2.0
    y = decode(x, "int8", Int8Ranges.fit(x))
    assert np.all(np.isfinite(y))
    assert np.allclose(y[:, 0], 2.0, atol=1e-6)


def test_int8_fit_ignores_non_finite_rows():
    x = _data()
    x[0] = np.nan
    r = Int8Ranges.fit(x)
    assert np.all(np.isfinite(r.lo)) and np.all(np.isfinite(r.diff))


def test_binary_plus_minus_one_product_equals_dims_minus_twice_hamming():
    x, q = _data(200, 70, 1), _data(5, 70, 2)
    px, pq = encode_binary(x), encode_binary(q)
    hamming = np.unpackbits(pq[:, None, :] ^ px[None, :, :], axis=2).sum(axis=2).astype(np.int64)
    dot = decode(q, "binary") @ decode(x, "binary").T
    assert np.array_equal(dot, 70 - 2 * hamming)


def test_truncate_renormalises_only_when_asked():
    x = _data()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    t = truncate(x, 16, renorm=True)
    assert t.shape == (500, 16)
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-5)
    raw = truncate(x, 16, renorm=False)
    assert np.array_equal(raw, x[:, :16])


def test_truncate_keeps_zero_rows_zero():
    x = _data()
    x[0] = 0
    assert np.all(truncate(x, 8, renorm=True)[0] == 0)


def test_is_unit_length():
    x = _data()
    assert not is_unit_length(np.linalg.norm(x, axis=1))
    assert is_unit_length(np.ones(100))


@pytest.mark.parametrize(
    ("precision", "expected"), [("float32", 3072), ("float16", 1536), ("int8", 768), ("binary", 96)]
)
def test_bytes_per_vector(precision, expected):
    assert bytes_per_vector(768, precision) == expected


def test_binary_bytes_round_up():
    assert bytes_per_vector(100, "binary") == 13


def test_precisions_order_is_largest_first():
    assert PRECISIONS == ("float32", "float16", "int8", "binary")
