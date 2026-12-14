from src import retrain


def fake_run(codes):
    """Return a replacement for retrain.run that records commands and returns scripted codes."""
    calls = []

    def _run(cmd, dry_run=False):
        calls.append(cmd[-1] if cmd[0] == "dvc" else cmd[-1].split(".")[-1])
        return codes.get(calls[-1], 0)

    return _run, calls


def test_no_drift_does_nothing(monkeypatch):
    run, calls = fake_run({"src.monitor": 0, "monitor": 0})
    monkeypatch.setattr(retrain, "run", run)
    assert retrain.main([]) == 0
    assert calls == ["monitor"]


def test_drift_triggers_train_and_register(monkeypatch):
    run, calls = fake_run({"monitor": 1})
    monkeypatch.setattr(retrain, "run", run)
    assert retrain.main([]) == 0
    assert calls == ["monitor", "repro", "register_model"]


def test_not_enough_data_does_nothing(monkeypatch):
    run, calls = fake_run({"monitor": 2})
    monkeypatch.setattr(retrain, "run", run)
    assert retrain.main(["--force"]) == 0
    assert calls == ["monitor"]


def test_force_retrains_without_drift(monkeypatch):
    run, calls = fake_run({"monitor": 0})
    monkeypatch.setattr(retrain, "run", run)
    assert retrain.main(["--force"]) == 0
    assert calls == ["monitor", "repro", "register_model"]


def test_training_failure_stops_before_register(monkeypatch):
    run, calls = fake_run({"monitor": 1, "repro": 1})
    monkeypatch.setattr(retrain, "run", run)
    assert retrain.main([]) == 1
    assert "register_model" not in calls
