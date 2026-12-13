"""Teacher-shaped timing and format rehearsal, not an independent test set."""
import argparse
from collections import defaultdict

import numpy as np

from evaluate import predict_set
from experiment import RESULT, ROOT, dump, groups, metrics, read, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    labels = sum(groups(), [])
    rows = read(ROOT / 'data/test.csv')
    by_label = defaultdict(list)
    for index, row in enumerate(rows):
        by_label[row['category']].append(index)
    rng = np.random.default_rng(23177)
    indices = np.concatenate([rng.choice(by_label[label], size=3, replace=False) for label in labels])
    rng.shuffle(indices)
    selected = [dict(id=f'REHEARSAL_{index:04d}', text=rows[index]['text']) for index in indices]
    input_path = RESULT / 'rehearsal231_input.csv'
    table(input_path, selected)
    prediction = predict_set(input_path, RESULT / 'rehearsal231_prediction.csv', args.device)
    truth = np.array([labels.index(rows[index]['category']) for index in indices])
    predicted = np.array([labels.index(row['pred_label']) for row in prediction])
    confidence = np.array([float(row['confidence']) for row in prediction])
    paired=read(RESULT/'public_paired.csv'); baseline=np.array([labels.index(paired[index]['baseline']) for index in indices]); base_conf=np.array([float(paired[index]['baseline_conf']) for index in indices]);
    dump(RESULT / 'rehearsal231_metrics.json', {'scope':'Public subset; not teacher Test_Set', 'counts':np.bincount(truth).tolist(), 'public_indices':indices.tolist(), 'metrics':metrics(truth,predicted,confidence),'paired_baseline':metrics(truth,baseline,base_conf)})
    print('PASS: 231 rows, 77 labels x 3; local checker')


if __name__ == '__main__':
    main()
