"""CausalMix offline CLI."""
import argparse
import json
from pathlib import Path

from . import ENCODINGS, CausalMix, report, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('verify')
    commands.add_parser('paper-results', help='Summarize 31-graph paired scores at model-specific budgets')
    sim = commands.add_parser('simulate')
    sim.add_argument('output', type=Path)
    for name in ['prompt','sample','score','bic']:
        command = commands.add_parser(name)
        command.add_argument('graph')
        command.add_argument('--labels',choices=['original','anonymous'],default='original')
        command.add_argument('--world',choices=['original','modified'],default='original')
        if name in ('prompt','sample','bic'):
            command.add_argument('-N','--N', type=int, help='Number of observational samples')
            command.add_argument('-M','--M', type=int, help='Samples per intervention target')
            command.add_argument('--seed', type=int, help='Draw fresh samples with this seed')
        if name=='prompt':
            command.add_argument('--encoding',choices=ENCODINGS,default='raw')
            command.add_argument('--paper', action='store_true', help='Use archived paper inputs')
            command.add_argument('--arm',choices=['names','tables','metadata'],default='tables')
        elif name=='score':
            command.add_argument('prediction',type=Path)
    args = parser.parse_args()
    fresh = getattr(args, 'seed', None) is not None
    if fresh and (getattr(args,'paper',False) or getattr(args,'arm','tables') != 'tables'):
        parser.error('--seed requires a numerical input outside paper replay')
    if args.action in ('prompt','sample','bic') and not fresh:
        from .budgets import resolve
        try:
            arm, _, _ = resolve(getattr(args,'arm','tables'), getattr(args,'encoding','raw'),
                                getattr(args,'paper',False), args.N, args.M)
        except ValueError as exc:
            parser.error(str(exc))
        if args.action=='bic' and arm=='metadata':
            parser.error('HC-BIC requires at least one numerical sample')
    suite = CausalMix(args.dataset, simulate=fresh)
    if args.action == 'paper-results':
        from .paper import read_archive, summarize
        try:
            print(json.dumps(summarize(read_archive(suite)), indent=2))
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.action=='verify':
        result = suite.verify()
    elif args.action=='simulate':
        manifest = suite.simulate(args.output)
        result = dict(packets=manifest['public_packet_count'],pairs=len(manifest['pairs']))
    elif args.action=='prompt':
        result = suite.prompt(args.graph,args.arm,seed=args.seed,N=args.N,M=args.M,encoding=args.encoding,paper=args.paper,labels=args.labels,world=args.world)
    elif args.action in ('sample','bic'):
        data = suite.sample(args.graph, seed=args.seed, labels=args.labels, world=args.world,
                            N=500 if args.N is None else args.N, M=32 if args.M is None else args.M)
        if args.action=='sample':
            print(json.dumps(data))
            return
        if not data['data'] and not any(data['interventions'].values()):
            parser.error('HC-BIC requires at least one numerical sample')
        from .bic import fit
        fitted = fit(data)
        if fitted['status']!='ok':
            parser.error('HC-BIC unavailable for this input')
        result = report(data['nodes'],fitted['directed_edges'],'HC-BIC')
    else:
        try:
            prediction = json.loads(args.prediction.read_bytes())
        except json.JSONDecodeError:
            prediction = None
        result = score(prediction,suite.load(args.graph,'targets',labels=args.labels,world=args.world))
    print(json.dumps(result))


if __name__=='__main__':
    main()
