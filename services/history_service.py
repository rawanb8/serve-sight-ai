"""Keep operational ledgers in memory and scope them by analysis mode."""
from collections import Counter

from core.alerts import CleaningAlerts
from core.contracts import Status, TableObservation, TableTransition


class History:
    def __init__(self, confirmations):
        self.current: dict[str, TableObservation] = {}
        self.transitions: list[TableTransition] = []
        self.changed = {}
        self.occupancy = []
        self.cleaning = CleaningAlerts(confirmations)

    def observe_batch(self, observations):
        accepted = []
        for item in observations:
            previous = self.current.get(item.table_id)
            if previous and item.when <= previous.when:
                continue
            if previous is None or previous.status != item.status:
                self.changed[item.table_id] = item.when
            if previous and previous.status != item.status:
                self.transitions.append(TableTransition(previous.status, item))
            self.current[item.table_id] = item
            self.cleaning.observe(item)
            accepted.append(item.when)
        if accepted:
            timestamp = max(accepted)
            if not self.occupancy or timestamp > self.occupancy[-1][0]:
                self.occupancy.append((timestamp, self.occupancy_rate))
            elif timestamp == self.occupancy[-1][0]:
                self.occupancy[-1] = (timestamp, self.occupancy_rate)

    @property
    def counts(self):
        return Counter(item.status for item in self.current.values())

    @property
    def occupancy_rate(self):
        counts = self.counts
        known = len(self.current) - counts[Status.UNKNOWN]
        return counts[Status.OCCUPIED] / known if known else None
