from time import perf_counter


def main():
    start = perf_counter()
    import json
    from statistics import median
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (roc_auc_score, precision_recall_curve, auc,
                                 precision_recall_fscore_support, confusion_matrix)
    from threadpoolctl import threadpool_limits
    from features import load, split
    from models import ClickNet, prepare, train, predict
    from rules import score, simulate, benchmark

    torch.set_num_threads(2)
    torch.manual_seed(42)
    df = load()
    a, b = split(df)
    y = df.is_attributed.to_numpy()
    report = {"splits": [dict(rows=len(s), positives=int(s.is_attributed.sum()),
                              first=str(s.click_time.iloc[0]), last=str(s.click_time.iloc[-1]))
                         for s in (df[:a], df[a:b], df[b:])]}
    X, ids, x, encoder, scaler = prepare(df, a)
    val, test = X[a:b], X[b:]

    def evaluate(labels, scores, threshold):
        p, r, f, _ = precision_recall_fscore_support(
            labels, scores >= threshold, average="binary", zero_division=0)
        prec, rec, _ = precision_recall_curve(labels, scores)
        return dict(roc_auc=roc_auc_score(labels, scores), pr_auc=auc(rec, prec),
                    precision=p, recall=r, f1=f, threshold=float(threshold),
                    confusion=confusion_matrix(labels, scores >= threshold).tolist())

    def measure(validation, infer, seconds):
        p, r, thresholds = precision_recall_curve(y[a:b], validation)
        threshold = thresholds[np.argmax((2*p*r/(p+r+1e-15))[:-1])]
        scores = infer()
        times = []
        for _ in range(20):
            tick = perf_counter()
            infer()
            times.append(perf_counter()-tick)
        return dict(**evaluate(y[b:], scores, threshold), train_s=seconds,
                    batch_ms=median(times)*1000, us_per_row=median(times)*1e6/len(scores))

    lr = LogisticRegression(class_weight="balanced", solver="liblinear",
                            max_iter=500, random_state=42)
    with threadpool_limits(2):
        tick = perf_counter()
        lr.fit(X[:a], y[:a])
        elapsed = perf_counter()-tick
        report["Logistic"] = measure(lr.predict_proba(val)[:, 1],
                                     lambda: lr.predict_proba(test)[:, 1], elapsed)
    sizes = [len(c)+1 for c in encoder.categories_]
    net = ClickNet(sizes, x.shape[1])
    tick = perf_counter()
    train(net, ids[:a], x[:a], y[:a])
    elapsed = perf_counter()-tick
    report["Embedding"] = measure(predict(net, ids[a:b], x[a:b]),
                                  lambda: predict(net, ids[b:], x[b:]), elapsed)
    joblib.dump((encoder, scaler, lr), "pipeline.joblib")
    torch.save(dict(state=net.state_dict(), sizes=sizes, width=x.shape[1]), "network.pt")
    rows, labels = simulate()
    report["synthetic"] = dict(rows=len(rows), bots=sum(labels),
                               **evaluate(labels, np.array([v for _, v in score(rows)]), 1))
    seconds = (df.click_time-df.click_time.min()).dt.total_seconds().astype(int)
    report["benchmark"] = benchmark(list(zip(range(len(df)), df.ip, seconds)))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    pos = np.arange(5)
    for name, shift, color in [("Logistic", -.19, "#23568a"), ("Embedding", .19, "#008579")]:
        bars = ax.bar(pos+shift, [report[name][k] for k in
                      ("roc_auc", "pr_auc", "precision", "recall", "f1")],
                      .36, label=name, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(pos, ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.12)
    ax.set_title(f"Conversion prediction  /  {len(y[b:]):,} held-out clicks",
                 loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2)
    fig.savefig("comparison.png", dpi=160)
    report["runtime_s"] = perf_counter()-start
    with open("metrics.json", "w") as file:
        json.dump(report, file, indent=2)
    print(report)


if __name__ == "__main__":
    main()
