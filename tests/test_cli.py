import re

import pytest

from prior_shift_monitor import cli
from prior_shift_monitor.cli import main
from prior_shift_monitor.model import build_source


@pytest.fixture(autouse=True)
def shared_source(bundle, monkeypatch):
    """Commands train the same default-seed source model; reuse the session one."""
    seed = cli.DEFAULT_SEED
    monkeypatch.setattr(cli, "build_source", lambda s: bundle if s == seed else build_source(s))


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    clean = re.sub(r"\x1b\[[0-9;]*m", "", out.out)
    return code, re.sub(r"[ \t]+", " ", clean), out.err


def test_estimate_lists_truth_and_three_estimators(capsys):
    code, out, _ = run(capsys, "estimate", "--site", "clinic_a", "--boot", "20")
    assert code == 0
    assert "site clinic_a: 4000 specimens" in out
    assert "CC BBSE EM" in out
    assert re.search(r"no_growth 0\.850 ", out)


def test_estimate_output_is_stable_across_runs(capsys):
    first = run(capsys, "estimate", "--site", "clinic_a", "--boot", "10")
    second = run(capsys, "estimate", "--site", "clinic_a", "--boot", "10")
    assert first == second


def test_train_reports_calibration(capsys):
    code, out, _ = run(capsys, "train")
    assert code == 0
    assert "temperature" in out and "confusion matrix condition number" in out


def test_correct_refuses_covariate_shift_unless_forced(capsys):
    code, out, err = run(capsys, "correct", "--site", "clinic_cath")
    assert code == 2
    assert "not_label_shift" in out
    assert "refusing to correct" in err


def test_correct_runs_on_a_label_shift_site(capsys):
    code, out, _ = run(capsys, "correct", "--site", "clinic_a")
    assert code == 0
    assert "label_shift_consistent" in out and "predicted PPV" in out


def test_diagnose_prints_a_verdict_per_site(capsys):
    code, out, _ = run(capsys, "diagnose", "--sites", "clinic_a", "clinic_cath")
    assert code == 0
    for site in ("clinic_a", "clinic_cath"):
        assert site in out


def test_monitor_marks_the_alert_week(capsys):
    code, out, _ = run(capsys, "monitor", "--boot", "100")
    assert code == 0
    assert re.search(r"first alert: week (8|9)", out)
    assert out.count("ALERT") == 1


def test_simulate_writes_csv_files(tmp_path, capsys):
    code, out, _ = run(capsys, "simulate", "--out", str(tmp_path))
    assert code == 0
    assert (tmp_path / "clinic_a.csv").exists() and (tmp_path / "weekly_stream.csv").exists()


def test_unknown_site_is_a_usage_error():
    with pytest.raises(SystemExit):
        main(["estimate", "--site", "nowhere"])
