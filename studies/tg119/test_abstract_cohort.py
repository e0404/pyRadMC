"""The abstract's cohort table from each patient's files (``python -m pytest studies/tg119``)."""

import json

import pytest

METRICS = """plan,machine,MU per fraction,delivery (min),undeliverable sectors,mean open area (cm2),leaf travel (cm),small openings,MCS,leaf reversals,arc roughness (cm)
MC DAO, 0 T,generic C-arm,262,0.56,0,23.0,260,0.017,0.493,0.083,0.164
beamlet DAO, 0 T,generic C-arm,263,0.62,0,22.0,387,0.021,0.414,0.102,0.331
"""  # noqa: E501
LOG = """m0_s1 clocks 1860 MHz, 0x0000000000000400
m0_s1 elapsed 93 s
m0_s2 elapsed 91 s
m0_s3 elapsed 97 s
b0 clocks 1860 MHz, 0x0000000000000400
b0   Dij on cuda:0: 6.1 s
b0 elapsed 124 s
DONE
"""


def _summary(in_loss, out_loss, d95_in=59.4, d95_out=59.1):
    return {"final_in_sample": {"loss": in_loss, "target_D95": d95_in},
            "final_out_of_sample": {"loss": out_loss, "target_D95": d95_out},
            "dij": 25.5, "beamlet_build": 1.0, "field_columns": 4.0, "dij_upload": 6.0,
            "dao_wall": 35.0, "dij_histories": 20000, "beamlet_device": True}  # fmt: skip


@pytest.fixture
def results(tmp_path):
    """One patient with the 0 T plans scored and timed; no 1.5 T yet."""
    patient = tmp_path / "1THA210"
    (patient / "abstract_figures").mkdir(parents=True)
    (patient / "abstract_figures" / "metrics.csv").write_text(METRICS)
    (patient / "abstract_plans.log").write_text(LOG)
    (patient / "arc_b0_beamlet_dlg.json").write_text(json.dumps(_summary(14882.0, 16541.0)))
    return tmp_path


def test_elapsed_times_are_read_per_tag():
    """Each ``<tag> elapsed <s> s`` line of the plans log; other lines are ignored."""
    from abstract_cohort import plan_times

    assert plan_times(LOG) == {"m0_s1": 93.0, "m0_s2": 91.0, "m0_s3": 97.0, "b0": 124.0}


def test_the_noise_fit_is_the_independent_matrixs_excess():
    """Out-of-sample over in-sample loss, minus one; the optimization's own seconds summed."""
    from abstract_cohort import noise_fit

    fit = noise_fit(_summary(100.0, 111.0, 59.5, 59.0))
    assert fit["noise_fit"] == pytest.approx(0.11)
    assert fit["d95_shift"] == pytest.approx(-0.5)
    assert fit["optimization_s"] == pytest.approx(25.5 + 1.0 + 4.0 + 6.0 + 35.0)
    assert fit["dij_histories"] == 20000


def test_a_patients_rows_hold_each_arms_metrics_times_and_noise_fit(results):
    """One row per field and arm present; the MC arm's time is the median over its seeds."""
    from abstract_cohort import cohort_rows

    rows = cohort_rows(results, ["1THA210"])
    assert [(r["field"], r["arm"]) for r in rows] == [("0 T", "MC DAO"), ("0 T", "beamlet DAO")]
    mc, conv = rows
    assert mc["arc roughness (cm)"] == pytest.approx(0.164) and mc["MCS"] == pytest.approx(0.493)
    assert mc["elapsed_s"] == pytest.approx(93.0) and "noise_fit" not in mc
    assert conv["elapsed_s"] == pytest.approx(124.0)
    assert conv["noise_fit"] == pytest.approx(16541.0 / 14882.0 - 1.0)
    assert conv["leaf travel (cm)"] == pytest.approx(387.0)


def test_a_patient_without_files_is_reported_not_guessed(results, capsys):
    """A patient not yet scored gives no rows and says so."""
    from abstract_cohort import cohort_rows

    assert cohort_rows(results, ["2THA072"]) == []
    assert "2THA072" in capsys.readouterr().out


def test_the_summary_gives_medians_per_field_and_arm(results):
    """Medians over the patients of each field and arm, with the patient count."""
    from abstract_cohort import cohort_rows, summary

    rows = cohort_rows(results, ["1THA210"])
    table = summary(rows)
    assert table[("0 T", "beamlet DAO")]["n"] == 1
    assert table[("0 T", "MC DAO")]["arc roughness (cm)"] == pytest.approx(0.164)
