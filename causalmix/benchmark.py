"""Frozen benchmark cases. Only prompt() output belongs in model context."""
from dataclasses import dataclass
import json

from . import Suite, score

LITE = frozenset(('cancer', 'earthquake', 'asia', 'sachs', 'child'))
CONDITION = ('world', 'labels', 'arm', 'regime', 'encoding')


@dataclass(frozen=True)
class Case:
    suite: Suite
    graph: str
    world: str
    labels: str
    arm: str
    regime: str
    encoding: str
    N: int
    M: int

    @property
    def condition(self):
        return '/'.join(getattr(self, key) for key in CONDITION)

    @property
    def id(self):
        return f'{self.graph}/{self.condition}'

    def prompt(self):
        budget = dict(N=self.N, M=self.M) if self.arm == 'tables' else {}
        return self.suite.prompt(self.graph, self.arm, world=self.world,
                                 labels=self.labels, encoding=self.encoding, **budget)

    def target(self, world=None):
        return self.suite.load(self.graph, 'targets', labels=self.labels,
                               world=self.world if world is None else world)

    def score(self, prediction):
        return score(prediction, self.target())


def cases(suite, *, lite, **filters):
    seen = set()
    for index in ('instances', 'controls', 'single_regime'):
        with (suite.root / 'data' / f'{index}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                arm = row.get('arm', 'tables')
                regime = row.get('regime', 'combined' if arm == 'tables' else 'none')
                case = Case(suite, row['graph'], row['world'], row['labels'], arm,
                            regime, row.get('encoding', 'raw'), row['N'], row['M'])
                if lite and case.graph not in LITE:
                    continue
                if any(v is not None and getattr(case, k) != v for k, v in filters.items()):
                    continue
                if case.id in seen:
                    raise ValueError(f'Duplicate case in snapshot: {case.id}')
                seen.add(case.id)
                yield case
    if not seen:
        raise ValueError('No indexed cases match the filters')
