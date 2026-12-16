"""High-level access to frozen benchmark inputs and seeded simulations."""

from typing import NamedTuple

from . import Suite, anonymize, budgets, encode, messages, score
from .encoding import ENCODINGS
from .engine import sample as draw
import json


class SamplePair(NamedTuple):
    original: dict
    modified: dict


class CausalMix(Suite):
    """Use from_pretrained for frozen data or from_simulator for fresh draws."""

    def __init__(self, root, *, simulate=False):
        super().__init__(root)
        self._fresh = simulate

    @classmethod
    def from_pretrained(cls, root):
        """Load a local snapshot, with its stored evaluation budgets."""
        return cls(root)

    @classmethod
    def from_hub(cls, repo_id='chenyuen0103/causalmixv1', *, revision):
        """Download a Hugging Face dataset snapshot at the specified revision."""
        from huggingface_hub import snapshot_download

        return cls.from_pretrained(snapshot_download(repo_id, repo_type='dataset', revision=revision))

    @classmethod
    def from_simulator(cls, root):
        """Generate fresh data using the mechanisms in a local snapshot."""
        return cls(root, simulate=True)

    def sample(self, graph, *, N=500, M=32, seed=None, labels='original', world='original'):
        """Generate or retrieve a raw table according to the suite mode."""
        self._path(graph, 'tables', 'raw', False, labels, world)
        if not self._fresh:
            if seed is not None:
                raise ValueError('Use from_simulator to draw samples with a seed')
            return self.load(graph, N=N, M=M, labels=labels, world=world)

        seed = 0 if seed is None else seed
        for key, value in [('N', N), ('M', M), ('seed', seed)]:
            if type(value) is not int or value < 0:
                raise ValueError(f'{key} must be a nonnegative integer')
        if N == M == 0:
            return self.load(graph, 'metadata', labels=labels, world=world)
        packet = draw(self.root, graph, N=N, M=M, seed=seed, world=world)
        return anonymize(packet) if labels == 'anonymous' else packet

    def prompt(self, graph, arm='tables', *, encoding='raw', paper=False,
               labels='original', world='original', N=None, M=None, seed=None):
        if not self._fresh:
            if seed is not None:
                raise ValueError('Use from_simulator to draw samples with a seed')
            return super().prompt(graph, arm, encoding=encoding, paper=paper,
                                  labels=labels, world=world, N=N, M=M)
        if paper:
            raise ValueError('Use from_pretrained for archived paper inputs')
        if arm != 'tables':
            if seed is not None:
                raise ValueError('A seed applies only to numerical samples')
            return super().prompt(graph, arm, encoding=encoding, labels=labels,
                                  world=world, N=N, M=M)
        if encoding not in ENCODINGS:
            raise ValueError('Unknown encoding')

        N = 500 if N is None else N
        M = 32 if M is None else M
        packet = self.sample(graph, N=N, M=M, seed=seed, labels=labels, world=world)
        if N == M == 0:
            return super().prompt(graph, 'metadata', labels=labels, world=world)
        key = 'tables' if encoding == 'raw' else encoding
        template = self.load(graph, 'conditions')['prompts'][key]['template']
        system = (self.root / 'prompts' / f'{template}.txt').read_text().removesuffix('\n')
        user = json.dumps(encode(packet, encoding), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return messages(budgets.instructions(system, N, M), user)

    def sample_pair(self, graph, *, N=500, M=32, seed=0, labels='original'):
        """Draw from the packaged original and edited mechanisms with a shared seed."""
        if not self._fresh:
            raise ValueError('Use from_simulator for seeded pairs')
        args = dict(N=N, M=M, seed=seed, labels=labels)
        return SamplePair(self.sample(graph, world='original', **args),
                          self.sample(graph, world='modified', **args))

    def evaluate(self, graph, prediction, *, labels='original', world='original'):
        target = self.load(graph, 'targets', labels=labels, world=world)
        return score(prediction, target)
