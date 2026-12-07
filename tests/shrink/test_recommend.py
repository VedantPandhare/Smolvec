import pytest

from smolvec.shrink.grid import Cell, default_grid
from smolvec.shrink.overlap import CellResult
from smolvec.shrink.recommend import make_rows, pareto, recommend


def test_grid_for_384_dims():
    grid = default_grid(384)
    assert sorted({c.dims for c in grid}) == [128, 256, 384]
    assert len(grid) == 3 * 4


def test_grid_for_3072_dims_includes_every_standard_size():
    assert sorted({c.dims for c in default_grid(3072)}) == [128, 256, 512, 768, 1024, 1536, 3072]


def test_grid_for_768_does_not_repeat_full_size():
    assert sorted({c.dims for c in default_grid(768)}) == [128, 256, 512, 768]


def test_pinecone_grid_is_float32_only():
    grid = default_grid(1536, "pinecone")
    assert {c.precision for c in grid} == {"float32"}
    assert sorted(c.dims for c in grid) == [128, 256, 512, 768, 1024, 1536]


def _rows(values):
    results = [CellResult(Cell(d, p), o, tol, tol) for (d, p, o, tol) in values]
    return make_rows(results, n_vectors=1000, full_dims=768)


def test_rows_carry_costs():
    (row,) = _rows([(768, "int8", 4, 0.97)])
    assert row.bytes_per_vector == 768
    assert row.memory_bytes == 768 * 1000
    assert row.relative_size == pytest.approx(0.25)
    assert row.originals_on_disk_bytes == 768 * 4 * 1000


def test_rows_without_rescoring_need_no_originals():
    (row,) = _rows([(768, "binary", 1, 0.5)])
    assert row.originals_on_disk_bytes == 0


def test_pareto_drops_dominated_rows():
    rows = _rows(
        [
            (768, "float32", 1, 1.0),
            (768, "float16", 1, 0.999),
            (768, "int8", 1, 0.90),
            (512, "float16", 1, 0.85),  # bigger than int8 768 and worse: dominated
            (768, "binary", 1, 0.60),
        ]
    )
    labels = {(r.cell.dims, r.cell.precision) for r in pareto(rows)}
    assert (512, "float16") not in labels
    assert {(768, "float32"), (768, "float16"), (768, "int8"), (768, "binary")} <= labels


def test_recommend_cheapest_that_meets_target():
    rows = _rows(
        [
            (768, "float32", 1, 1.0),
            (768, "float16", 1, 0.999),
            (768, "int8", 1, 0.93),
            (768, "int8", 2, 0.97),
            (768, "int8", 8, 0.99),
            (768, "binary", 8, 0.96),
            (256, "binary", 8, 0.80),
        ]
    )
    rec = recommend(rows, 0.95)
    assert rec.met
    assert (rec.row.cell, rec.row.oversample) == (Cell(768, "binary"), 8)


def test_recommend_prefers_lower_oversample_at_equal_memory():
    rows = _rows([(768, "float32", 1, 1.0), (768, "int8", 2, 0.97), (768, "int8", 8, 0.99)])
    assert recommend(rows, 0.95).row.oversample == 2


def test_recommend_original_when_nothing_meets_target():
    rows = _rows([(768, "float32", 1, 0.94), (768, "int8", 8, 0.90)])
    rec = recommend(rows, 0.95)
    assert not rec.met
    assert (rec.row.cell, rec.row.oversample) == (Cell(768, "float32"), 1)


def test_pareto_counts_rescoring_as_a_cost():
    rows = _rows(
        [
            (768, "float32", 1, 1.0),
            (768, "int8", 1, 0.995),
            (768, "int8", 2, 1.0),
            (768, "int8", 8, 1.0),  # same memory and overlap as x2, more rescoring: dominated
        ]
    )
    kept = {r.oversample for r in pareto(rows) if r.cell.precision == "int8"}
    assert kept == {1, 2}
    assert recommend(rows, 0.95).row in pareto(rows)


def test_recommendation_at_equal_cost_keeps_more():
    rows = _rows(
        [
            (768, "float32", 1, 1.0),
            (384, "float16", 1, 0.96),  # 768 bytes
            (768, "int8", 1, 0.99),  # also 768 bytes, keeps more
        ]
    )
    rec = recommend(rows, 0.95)
    assert rec.row.cell == Cell(768, "int8")
    assert rec.row in pareto(rows)
