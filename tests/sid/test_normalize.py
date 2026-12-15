import numpy as np
import pytest

from genrec.sid.normalize import apply_norm, fit_norm_stats, load_norm_stats, save_norm_stats


@pytest.fixture(scope="module")
def emb(synthetic_data_dir) -> np.ndarray:
    return np.load(synthetic_data_dir / "fusion" / "item_emb.npy")


def test_centred_and_unit_rms(emb):
    stats = fit_norm_stats(emb)
    assert stats["mean"].shape == (256,) and stats["mean"].dtype == np.float32
    assert stats["rms"].shape == () and stats["rms"].dtype == np.float32
    x = apply_norm(emb, stats)
    assert x.dtype == np.float32 and x.shape == emb.shape
    assert np.abs(x.mean(axis=0)).max() < 1e-5
    assert abs(np.sqrt((x**2).mean()) - 1.0) < 1e-4
    # Unit-norm inputs have a tiny scale: the scalar rms must be well below 1.
    assert float(stats["rms"]) < 0.2
    # A single scalar: relative per-dimension geometry is preserved (no whitening).
    centred = emb - emb.mean(axis=0)
    np.testing.assert_allclose(x * float(stats["rms"]), centred, atol=1e-6)


def test_saved_stats_reproduce_normalization(emb, tmp_path):
    stats = fit_norm_stats(emb)
    save_norm_stats(tmp_path / "sid" / "norm_stats.npz", stats)
    loaded = load_norm_stats(tmp_path / "sid" / "norm_stats.npz")
    assert loaded["mean"].dtype == np.float32 and loaded["rms"].shape == ()
    np.testing.assert_array_equal(apply_norm(emb, loaded), apply_norm(emb, stats))
    # new items are mapped with the *saved* statistics, not refitted ones
    new = emb[:5] + 0.1
    np.testing.assert_allclose(
        apply_norm(new, loaded), (new - stats["mean"]) / float(stats["rms"]), atol=1e-6
    )


def test_bad_inputs():
    with pytest.raises(ValueError, match="zero variance"):
        fit_norm_stats(np.ones((4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        apply_norm(np.zeros((2, 5), dtype=np.float32), fit_norm_stats(np.random.rand(4, 3)))
    with pytest.raises(ValueError, match="NaN"):
        fit_norm_stats(np.array([[np.nan, 1.0], [0.0, 1.0]]))
