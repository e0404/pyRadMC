"""The paper scripts' magnetic field and air margin (``python -m pytest studies/tg119``).

``same_optimum.py --field / --air-margin`` reach ``run.py``'s parser for the arm and for the
shared start; without them the parsed arguments are run.py's defaults (0 T, air margin by
field), as before. ``same_optimum_score.py`` takes field and air margin from the plan records
(a snapshot from the record of the run it was taken from), never from a flag, and refuses a
session whose records disagree with each other or with its ``--machine``. Its ``--reuse``
parser keeps an empty field of an earlier ``e3_scores.csv`` empty instead of failing.
"""

from __future__ import annotations

import json
import sys

import pytest


class _CapturedError(Exception):
    """Stops ``same_optimum.main`` once it builds the shared start (nothing is simulated)."""


def _parsed(monkeypatch, argv: list[str]) -> list:
    """Return the run.py namespaces ``same_optimum.main`` builds for ``argv`` (arm, then start)."""
    import same_optimum

    seen = []
    original = same_optimum.make_parser

    def parser():
        p = original()
        parse = p.parse_args

        def recorded(values=None, namespace=None):
            ns = parse(values, namespace)
            seen.append(ns)
            return ns

        p.parse_args = recorded
        return p

    def arc(ctx, args):
        raise _CapturedError

    monkeypatch.setattr(same_optimum, "make_parser", parser)
    monkeypatch.setattr(same_optimum, "clocks", lambda: "")
    monkeypatch.setattr(same_optimum, "setup", lambda args: {})
    monkeypatch.setattr(same_optimum, "arc", arc)
    monkeypatch.setattr(sys, "argv", ["same_optimum.py", *argv])
    with pytest.raises(_CapturedError):
        same_optimum.main()
    return seen


@pytest.mark.parametrize("arm", ["mc", "beamlet-dlg"])
def test_without_the_options_run_py_gets_its_defaults(monkeypatch, arm) -> None:
    """No --field / --air-margin: 0 T and run.py's default air margin, arm and start alike."""
    for ns in _parsed(monkeypatch, ["--arm", arm]):
        assert ns.field == 0.0
        assert ns.air_margin is None


@pytest.mark.parametrize("arm", ["mc", "beamlet-dlg"])
def test_the_options_reach_the_arm_and_the_start(monkeypatch, arm) -> None:
    """--field 1.5 --air-margin 3 reach the arm's and the shared start's run.py arguments."""
    seen = _parsed(monkeypatch, ["--arm", arm, "--field", "1.5", "--air-margin", "3"])
    assert len(seen) == 2  # the arm, then the shared start
    for ns in seen:
        assert ns.field == 1.5
        assert ns.air_margin == 3.0


def _record(path, name: str, **info) -> None:
    (path / f"{name}.json").write_text(json.dumps(info))


def test_the_scorer_takes_field_and_margin_from_the_records(tmp_path) -> None:
    """Records give the session's field and margin; a snapshot reads its run's record."""
    import same_optimum_score as score

    _record(tmp_path, "arc_x_mc_L_s1", field=1.5, air_margin=3.0, machine="y")
    _record(tmp_path, "arc_x_mc_Lit0050_s1", snapshot_of="arc_x_mc_L_s1", iterations=50)
    infos = {"start": {}}
    for name in ("mc_L_s1", "mc_Lit0050_s1"):
        infos[name] = json.loads((tmp_path / f"arc_x_{name}.json").read_text())
    assert score.session_setting(infos, "y", tmp_path) == (1.5, 3.0)


def test_old_records_and_a_bare_start_mean_zero_field(tmp_path) -> None:
    """Records without the keys (and a start alone) score at 0 T without margin, as before."""
    import same_optimum_score as score

    assert score.session_setting({"start": {}}, "mlc", tmp_path) == (0.0, 0.0)
    old = {"start": {}, "mc_s1": {"iterations": 3}}
    assert score.session_setting(old, "mlc", tmp_path) == (0.0, 0.0)
    infos = {"start": {}, "mc_s1": {"field": 0.0, "air_margin": 0.0, "machine": "mlc"}}
    assert score.session_setting(infos, "mlc", tmp_path) == (0.0, 0.0)


def test_disagreeing_records_are_refused(tmp_path) -> None:
    """Two fields in one session, or a record on another machine, stop the scorer."""
    import same_optimum_score as score

    mixed = {"a": {"field": 0.0, "air_margin": 0.0}, "b": {"field": 1.5, "air_margin": 3.0}}
    with pytest.raises(SystemExit):
        score.session_setting(mixed, "y", tmp_path)
    with pytest.raises(SystemExit):
        score.session_setting(
            {"a": {"field": 1.5, "air_margin": 3.0, "machine": "mlc"}}, "y", tmp_path
        )


def test_a_record_of_another_head_or_beam_is_refused(tmp_path, monkeypatch) -> None:
    """A plan of the unity head / 7x-fff beam is not scored by a standard / 6x process."""
    import same_optimum_score as score

    monkeypatch.setattr(score, "HEAD", "standard")
    monkeypatch.setattr(score, "BEAM", "6x")
    with pytest.raises(SystemExit):
        score.session_setting(
            {"a": {"field": 1.5, "air_margin": 3.0, "head": "unity"}}, "y", tmp_path
        )
    with pytest.raises(SystemExit):
        score.session_setting(
            {"a": {"field": 1.5, "air_margin": 3.0, "beam": "7x-fff"}}, "y", tmp_path
        )
    monkeypatch.setattr(score, "HEAD", "unity")
    monkeypatch.setattr(score, "BEAM", "7x-fff")
    infos = {"a": {"field": 1.5, "air_margin": 3.0, "head": "unity", "beam": "7x-fff"}}
    assert score.session_setting(infos, "y", tmp_path) == (1.5, 3.0)


def test_the_engine_gets_the_field_only_when_there_is_one() -> None:
    """0 T: no magnetic field object (the engine as before); 1.5 T: a uniform one along z."""
    import same_optimum_score as score

    assert score.engine_options(0.0) == {"magnetic_field": None, "exterior_air": None}
    options = score.engine_options(1.5)
    assert options["exterior_air"] is None
    assert options["magnetic_field"] is not None


def test_reused_rows_keep_empty_fields() -> None:
    """An empty cell stays empty; numbers parse as before (int, else float)."""
    import same_optimum_score as score

    row = {"plan": "start", "replicate": "2", "loss_inf": "83519.25", "histories_low": "8000000",
           "target_D2": "", "core_V5": "1e-3"}  # fmt: skip
    parsed = score.parse_reused(row)
    assert parsed == {"plan": "start", "replicate": 2, "loss_inf": 83519.25,
                      "histories_low": 8000000, "target_D2": "", "core_V5": 1e-3}  # fmt: skip
