import numpy as np


def bootstrap_mae_diff(y_true, pred_a, pred_b, n_boot=1000, seed=42):
    """Парный bootstrap для MAE двух моделей на одной тестовой выборке.

    diff = MAE(A) - MAE(B). Если diff меньше нуля, модель A лучше.
    """
    y_true = np.asarray(y_true)
    err_a = np.abs(y_true - np.asarray(pred_a))
    err_b = np.abs(y_true - np.asarray(pred_b))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    maes_a, maes_b, diffs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)  # одни и те же объекты для обеих моделей
        a = err_a[idx].mean()
        b = err_b[idx].mean()
        maes_a.append(a)
        maes_b.append(b)
        diffs.append(a - b)

    def ci(values):
        return (np.percentile(values, 2.5), np.percentile(values, 97.5))

    diffs = np.array(diffs)
    # двусторонний p-value: как часто разница оказывается по другую сторону от нуля
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "mae_a": err_a.mean(),
        "mae_b": err_b.mean(),
        "ci_a": ci(maes_a),
        "ci_b": ci(maes_b),
        "diff": err_a.mean() - err_b.mean(),
        "ci_diff": ci(diffs),
        "p_value": min(p_value, 1.0),
    }
