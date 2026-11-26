"""The conventional arm's Dij truncation mode reaches the engine.

Run with ``python -m pytest studies/tg119``. ``--dij-truncation-mode`` selects
``run_dij``'s ``truncation_mode`` for every Dij the conventional (beamlet) arm builds:
the beamlet columns, the open-field (transmission) columns of the leaf model and the
independent out-of-sample check. The default stays the engine's ``"hard"``; the
threshold itself is never touched.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from case import N_PAIRS


class _Engine:
    """Records the keywords of every ``run_dij`` call; returns a one-entry-per-column Dij."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run_dij(self, source, n_histories_per_beamlet, **kwargs):
        self.calls.append(kwargs)
        n = len(source) if source is not None else 2
        return SimpleNamespace(n_voxels=2, n_beamlets=n, dose=np.ones(n),
                               indices=np.zeros(n, int), indptr=np.arange(n + 1))  # fmt: skip


def test_the_parser_defaults_to_the_hard_mode() -> None:
    """No option: the engine's hard mode; ``stochastic`` is accepted, anything else refused."""
    import run

    parser = run.make_parser()
    assert parser.parse_args(["arc"]).dij_truncation_mode == "hard"
    chosen = parser.parse_args(["arc", "--dij-truncation-mode", "stochastic"])
    assert chosen.dij_truncation_mode == "stochastic"
    with pytest.raises(SystemExit):
        parser.parse_args(["arc", "--dij-truncation-mode", "soft"])


@pytest.mark.parametrize("mode", [None, "hard", "stochastic"])
def test_the_beamlet_dij_passes_the_mode(mode) -> None:
    """The beamlet Dij carries the mode (hard when none is given), never a threshold."""
    import fmo

    engine = _Engine()
    kwargs = {} if mode is None else {"truncation_mode": mode}
    fmo.beamlet_dij(engine, None, 10, seed=1, **kwargs)
    (call,) = engine.calls
    assert call["truncation_mode"] == (mode or "hard")
    assert "truncation" not in call  # the threshold stays the engine's default


@pytest.mark.parametrize("columns", ["field_dij", "row_field_dij"])
@pytest.mark.parametrize("mode", [None, "stochastic"])
def test_the_open_field_columns_pass_the_mode(monkeypatch, columns, mode) -> None:
    """Both kinds of open-field (transmission) columns carry the same mode."""
    import fmo

    monkeypatch.setattr(fmo, "make_fan", lambda *a, **k: object())
    monkeypatch.setattr(fmo, "SegmentedFanSource", lambda fan_list, *a, **k: fan_list)
    monkeypatch.setattr(fmo, "make_stack", lambda *a, **k: SimpleNamespace(frame=None))
    engine = _Engine()
    kwargs = {} if mode is None else {"truncation_mode": mode}
    getattr(fmo, columns)(engine, None, None, None, np.array([10.0]), 4 * N_PAIRS, seed=3, **kwargs)
    (call,) = engine.calls
    assert call["truncation_mode"] == (mode or "hard")
    assert "truncation" not in call
