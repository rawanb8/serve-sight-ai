from datetime import datetime, timedelta, timezone

from core.alerts import CleaningAlerts
from core.contracts import AlertState, Status, TableObservation
from services.history_service import History


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def observation(status, seconds, session="video"):
    return TableObservation("T-01", status, NOW + timedelta(seconds=seconds), session,
                            video=session != "image")


def test_dirty_confirmation_and_unknown_break():
    manager = CleaningAlerts(2)
    for seconds, status in enumerate((Status.DIRTY, Status.UNKNOWN, Status.DIRTY)):
        manager.observe(observation(status, seconds))
    assert not manager.alerts
    manager.observe(observation(Status.DIRTY, 3))
    assert manager.alerts[0].state == AlertState.PENDING
    manager.observe(observation(Status.DIRTY, 4))
    assert len(manager.alerts) == 1


def test_manual_acknowledgment_automatic_resolution_and_new_episode():
    manager = CleaningAlerts(1)
    manager.observe(observation(Status.DIRTY, 0))
    alert = manager.alerts[0]
    assert manager.change(alert.alert_id, AlertState.ACKNOWLEDGED, NOW)
    manager.observe(observation(Status.UNKNOWN, 1))
    assert alert.state == AlertState.ACKNOWLEDGED
    manager.observe(observation(Status.AVAILABLE, 2, "image"))
    assert alert.state == AlertState.RESOLVED
    assert alert.events[-1].action.startswith("Automatic")
    assert alert.events[-1].session_id == "image"
    manager.observe(observation(Status.DIRTY, 3))
    assert len(manager.alerts) == 2


def test_manual_resolution_suppresses_the_same_dirty_episode():
    manager = CleaningAlerts(2)
    manager.observe(observation(Status.DIRTY, 0, "image"))
    alert = manager.alerts[0]
    assert manager.change(alert.alert_id, AlertState.RESOLVED, NOW)
    manager.observe(observation(Status.DIRTY, 2, "image"))
    assert len(manager.alerts) == 1
    assert alert.events[-1].action == "Manual"


def test_history_ignores_replayed_observations():
    ledger = History(1)
    ledger.observe_batch([observation(Status.OCCUPIED, 0)])
    ledger.observe_batch([observation(Status.DIRTY, 1)])
    ledger.observe_batch([observation(Status.AVAILABLE, 0)])
    assert ledger.counts[Status.DIRTY] == 1
    assert len(ledger.transitions) == 1
