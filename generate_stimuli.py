"""Generate matched bag-and-object stimuli. Requires numpy.
Run: python generate_stimuli.py --seed 42 --draws 15
CSV files are written beside this script by default.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

OBJECTS = {
    'associated': ('Toothbrush', 'Toothpaste tube', 'Eraser'),
    'neutral': ('Red marble', 'Blue marble', 'Green marble'),
    'invented': ('Sug', 'Wim', 'Zan'),
}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(seed=42, draws=15):
    rng = np.random.default_rng(seed)

    def blocks(types):
        result = []
        for _ in range(2):
            for j in rng.permutation(3):
                name, p = types[j]
                result.append((name, p, rng.multinomial(draws, p)))
        return result

    ab = blocks([('AB-dominant', (.45, .45, .10)),
                 ('AB-dominant', (.45, .45, .10)),
                 ('C-dominant', (.10, .10, .80))])
    # Matched conflicting stimuli: swap B and C, including hidden probabilities.
    ac = [('AC-dominant' if name == 'AB-dominant' else 'B-dominant',
           (p[0], p[2], p[1]), counts[[0, 2, 1]])
          for name, p, counts in ab]
    mixed = blocks([('Mixed', (1/3, 1/3, 1/3))] * 3)
    homogeneous = blocks([('A-only', (1., 0., 0.)),
                          ('B-only', (0., 1., 0.)),
                          ('C-only', (0., 0., 1.))])
    datasets = {'AB': ab, 'AC': ac, 'mixed': mixed, 'homogeneous': homogeneous}

    # Numeric master file. True probabilities are researcher-only metadata.
    bag_rows = []
    for pattern, bags in datasets.items():
        for i, (kind, p, counts) in enumerate(bags, 1):
            bag_rows.append(dict(seed=seed, pattern=pattern, bag=i,
                                 block=(i-1)//3+1, hidden_type=kind,
                                 true_p_A=p[0], true_p_B=p[1], true_p_C=p[2],
                                 count_A=int(counts[0]), count_B=int(counts[1]),
                                 count_C=int(counts[2]), n_draws=draws))

    # One row per prediction task, with six bag slots (unused slots blank).
    # All 27 configurations are exported, with a flag for the 12-question survey.
    trials = []
    def add_trial(semantic, pattern, n_bags):
        a, b, c = OBJECTS[semantic]
        use_human = (pattern != 'AC' or semantic == 'associated') and (
            pattern not in ('mixed', 'homogeneous') or n_bags == 6)
        if pattern == 'baseline':
            use_human = True
        # Invented objects are reserved for LLM-only testing.
        use_human = use_human and semantic != 'invented'
        row = dict(trial_id=f'{semantic}_{pattern}_{n_bags}', seed=seed,
                   semantic_condition=semantic, pattern=pattern,
                   context_bags=n_bags, draws_per_context_bag=draws,
                   object_A=a, object_B=b, object_C=c, test_observation=a,
                   human_core=int(use_human))
        bags = datasets.get(pattern, [])[:n_bags]
        for i in range(6):
            for j, label in enumerate('ABC'):
                row[f'bag_{i+1}_{label}'] = int(bags[i][2][j]) if i < n_bags else ''
        lines = [f'A collection of bags contains three possible object types: {a}, {b}, and {c}. Each bag contains an unknown number of objects. Objects are returned to the same bag after every draw.']
        if n_bags:
            lines += [f'You randomly draw {draws} times from each of {n_bags} bags. The observed counts are:',
                      f'Bag | {a} | {b} | {c}']
            lines += [f'{i} | ' + ' | '.join(str(int(x)) for x in counts)
                      for i, (_, _, counts) in enumerate(bags, 1)]
        lines += [f'One object drawn from a new bag in the same collection is a {a.lower()}. The object is returned to the bag. What is the probability of drawing each object next from this new bag?',
                  f'{a}: ___%\n{b}: ___%\n{c}: ___%\nPlease give probabilities that sum to 100%.']
        # Avoid awkward indefinite articles for object names such as Eraser.
        row['prompt'] = '\n'.join(lines)
        trials.append(row)

    for semantic in OBJECTS:
        add_trial(semantic, 'baseline', 0)
    for semantic in OBJECTS:
        for pattern in datasets:
            for n in (3, 6):
                add_trial(semantic, pattern, n)
    return bag_rows, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--draws', type=int, default=15)
    parser.add_argument('--outdir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    args.outdir.mkdir(parents=True, exist_ok=True)
    bags, trials = generate(args.seed, args.draws)
    human = [r for r in trials if r['human_core']]
    write_csv(args.outdir / 'context_bags.csv', bags)
    write_csv(args.outdir / 'all_trials.csv', trials)
    write_csv(args.outdir / 'human_survey.csv', human)
    print(f'Wrote {len(bags)} bag rows, {len(trials)} total trials, {len(human)} human trials.')
    for pattern in ('AB', 'AC', 'mixed', 'homogeneous'):
        subset = [r for r in bags if r['pattern'] == pattern]
        for n in (3, 6):
            totals = [sum(r[f'count_{x}'] for r in subset[:n]) for x in 'ABC']
            print(f'{pattern:12s} {n} bags: A/B/C totals = {totals}')


if __name__ == '__main__':
    main()
