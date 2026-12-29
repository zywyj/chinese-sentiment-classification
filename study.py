"""Secondary analyses on a frozen checkpoint. Never use these to reselect the model."""
import csv
import json
import statistics
import time
from pathlib import Path
import numpy as np
from baselines import make_models, load_split
from compare import classification, compare_rows, read_scores

OUT = Path('output')
DATA = Path('data/grouped')


def timing(predict, batch):
    """Time text-to-score, excluding startup, disk IO and training."""
    predict(batch)
    samples = []
    for _ in range(5):
        begin = time.perf_counter()
        predict(batch)
        samples.append(round((time.perf_counter()-begin)*1000, 3))
    return dict(batch_size=len(batch), ms=samples, median_ms=statistics.median(samples))


def ranked(labels, scores, k):
    if not 0 < k <= len(labels) or len(labels) != len(scores):
        raise ValueError("Check k and score count")
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hits = sum(labels[i] == 0 for i in order[:k])
    return dict(hits=hits, precision=hits/k, recall=hits/labels.count(0),
                boundary_tied=k < len(order) and scores[order[k-1]] == scores[order[k]])


def run():
    train, train_y = load_split(DATA/'train.parquet')
    x, y = load_split(DATA/'test.parquet')
    sample = load_split(DATA/'validation.parquet')[0][:32]
    probabilities, times, params = {}, {}, {}
    ref, refpred = read_scores(OUT/'grouped/test.csv', x, y)
    with (OUT/'baselines.csv').open(encoding='utf-8-sig', newline='') as f:
        base = list(csv.DictReader(f))
    assert [(row['text'],int(row['label'])) for row in base] == list(zip(x,y))
    for key, model in make_models().items():
        print('Fitting',key,flush=True)
        model.fit(train, train_y)
        def score(texts):
            return model.predict_proba(texts)[:,0].tolist()
        times[key] = timing(score, sample)
        probabilities[key] = score(x)
        assert model.predict(x).tolist() == [int(row[key]) for row in base]
        params[key] = int(len(model[0].vocabulary_))

    from inference import Classifier
    import torch
    clf = Classifier()
    sizes = clf.lengths(x)
    params['rbt3'] = sum(p.numel() for p in clf.model.parameters())
    conditions, limits = {}, {}
    for length in (64, 128, 256):
        print('Fixed weights, evaluation length', length, flush=True)
        key = f'rbt{length}'
        times[key] = timing(lambda batch: clf.scores(batch, length), sample)
        scores = clf.scores(x, length)
        probabilities[key] = scores
        pred = [int(p < 0.5) for p in scores]
        if length == 128:
            assert pred == refpred and np.allclose(scores, ref, atol=1e-5)
        limits[key] = dict(truncated=sum(n>length for n in sizes),
                           vs_128=compare_rows(y,refpred,pred), **classification(y,pred))
    # Keep the original 128-token scores for ranking and original labels for ties.
    probabilities['rbt128'] = ref
    for key, values in probabilities.items():
        pred = [int(p < .5) for p in values]
        if key in base[0]:
            pred = [int(row[key]) for row in base]
        groups = {}
        for name, select in [('short',False), ('long',True)]:
            ix = [i for i,n in enumerate(sizes) if (n>128) == select]
            groups[name] = classification([y[i] for i in ix], [pred[i] for i in ix])
        conditions[key] = groups
    budget = {k:{str(n):ranked(y,v,n) for n in (100,500,1000)}
              for k,v in probabilities.items() if k not in ('rbt64','rbt256')}
    with (OUT/'study_rows.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['index','label','tokens',*probabilities])
        for i in range(len(y)):
            w.writerow([i,y[i],sizes[i],*[v[i] for v in probabilities.values()]])
    report = dict(test_size=len(y),lengths=limits,by_length=conditions,top_k=budget,
                  cpu_batch=times, torch_threads=torch.get_num_threads(),
                  vocab_sizes_and_rbt_params=params, rbt_weights_mib=round(
                      sum(p.numel()*p.element_size() for p in clf.model.parameters())/2**20,2))
    (OUT/'study.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Saved output/study.json')


if __name__ == '__main__':
    run()
