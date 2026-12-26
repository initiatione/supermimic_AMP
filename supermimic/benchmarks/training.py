"""Run isolated, single-GPU training benchmarks. Pass train_fast options after --."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys


def summarize(rows, skip, graphs, physics=False, collection=False):
    # Drop whole logging intervals overlapping startup, compilation or capture.
    seen, steady = 0, []
    for row in rows:
        if seen >= skip:
            steady.append(row)
        seen += row['interval_updates']
    if not steady:
        raise ValueError('No steady-state intervals after warmup')
    if graphs and not all(row.get('graph_' + k) == 1 for row in steady for k in ('wm', 'actor', 'critic')):
        raise RuntimeError('Requested graphs were not active throughout the measured intervals')
    if collection and not all(row.get('graph_collect_' + k) == 1 for row in steady for k in ('policy', 'stats')):
        raise RuntimeError('Collection graphs were not active throughout the measured intervals')
    if physics and not all(row.get('graph_physics') == 1 for row in steady):
        raise RuntimeError('Physics graph was not active throughout the measured intervals')
    count = sum(r['interval_updates'] for r in steady)
    elapsed = sum(r['interval_seconds'] for r in steady)
    metrics = {k: median(r[k] for r in steady) for k in steady[0] if k.startswith('time_')}
    metrics.update(updates=count, updates_per_second=count / elapsed, wall_ms=1000 * elapsed / count,
                   peak_allocated_mib=max(r['peak_allocated_mib'] for r in steady),
                   peak_reserved_mib=max(r['peak_reserved_mib'] for r in steady))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError('Non-finite benchmark metric')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip', type=int, default=5)
    parser.add_argument('--measure', type=int, default=20)
    parser.add_argument('--microbatches', nargs='+', type=int, default=[1024, 2048])
    parser.add_argument('train', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.skip < 1 or args.measure < 1:
        parser.error('Use at least one warmup update and one measured update')
    extra = args.train[1:] if args.train[:1] == ['--'] else args.train
    if any(v.split('=')[0] in ('--resume', '--bootstrap-only', '--evaluate', '--actor-warmup-updates') for v in extra):
        parser.error('Use fresh runs with an active actor')
    args.output.mkdir(parents=True, exist_ok=False)
    for size in args.microbatches:
        output = args.output / f'mb{size}'
        cmd = [sys.executable, '-u', '-m', 'supermimic.train_fast', *extra,
               '--actor-microbatch', str(size), '--wm-pretrain-updates', '1',
               '--updates', str(1 + args.skip + args.measure), '--output', str(output),
               '--terminal-format', 'json', '--log-every', '1']
        log = output.with_suffix('.log')
        print(f'Running {output}, log {log}', flush=True)
        with log.open('w') as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"update":')]
        config = json.loads((output / 'config.json').read_text())
        result = summarize(rows, args.skip, config['cuda_graphs'], config.get('physics_graph'), config.get('collection_graphs'))
        if result['updates'] != args.measure:
            raise RuntimeError('Incomplete measurement window')
        result['command'] = cmd
        (output / 'benchmark.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
