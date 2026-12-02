from core.contracts import Alert, AlertEvent, AlertState, Status, utc_now


class CleaningAlerts:
    def __init__(self, confirmations=2):
        self.confirmations = confirmations
        self.alerts: list[Alert] = []
        self._streaks: dict[tuple[str, str], int] = {}
        self._episodes: dict[str, Alert] = {}
        self._latest = {}

    def observe(self, observation):
        table = observation.table_id
        if self._latest.get(table) is not None and observation.when <= self._latest[table]:
            return
        self._latest[table] = observation.when
        key = (table, observation.session_id)
        if observation.status != Status.DIRTY:
            self._streaks = {entry: count for entry, count in self._streaks.items()
                             if entry[0] != table}
            if observation.status == Status.AVAILABLE:
                active = self._episodes.pop(table, None)
                if active and active.state != AlertState.RESOLVED:
                    event_time = max(observation.when, active.events[-1].when)
                    active.events.append(AlertEvent(AlertState.RESOLVED, event_time,
                                                    "Automatic · clean observation", observation.session_id))
            return
        self._streaks[key] = self._streaks.get(key, 0) + 1
        required = self.confirmations if observation.video else 1
        if table not in self._episodes and self._streaks[key] >= required:
            alert = Alert(table, observation.session_id, observation.when)
            alert.events.append(AlertEvent(AlertState.PENDING, observation.when,
                                           "Created · dirty observation", observation.session_id))
            self.alerts.append(alert)
            self._episodes[table] = alert

    def change(self, alert_id, state, when=None):
        alert = next((item for item in self.alerts if item.alert_id == alert_id), None)
        allowed = {AlertState.PENDING: {AlertState.ACKNOWLEDGED, AlertState.RESOLVED},
                   AlertState.ACKNOWLEDGED: {AlertState.RESOLVED}, AlertState.RESOLVED: set()}
        if alert and state in allowed[alert.state]:
            event_time = max(when or utc_now(), alert.events[-1].when)
            alert.events.append(AlertEvent(state, event_time, "Manual", alert.session_id))
            return True
        return False
