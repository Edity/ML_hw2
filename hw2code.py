from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np


def find_best_split(feature_vector, target_vector):
    x = np.asarray(feature_vector, dtype=float).reshape(-1)
    y = np.asarray(target_vector).reshape(-1)
    if x.size != y.size:
        raise ValueError("feature_vector and target_vector must have equal length")
    if x.size < 2:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    positions = np.flatnonzero(xs[:-1] < xs[1:])
    if positions.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None
    thresholds = xs[positions] + (xs[positions + 1] - xs[positions]) / 2.0

    classes, encoded = np.unique(ys, return_inverse=True)
    n_classes = len(classes)
    total_counts = np.bincount(encoded, minlength=n_classes).astype(float)
    prefix = np.zeros((len(xs) + 1, n_classes), dtype=float)
    prefix[1:] = np.cumsum(np.eye(n_classes, dtype=float)[encoded], axis=0)
    left = prefix[positions + 1]
    right = total_counts - left
    n_left = positions + 1
    n_right = len(xs) - n_left
    p_left = left / n_left[:, None]
    p_right = right / n_right[:, None]
    h_left = 1.0 - np.sum(p_left ** 2, axis=1)
    h_right = 1.0 - np.sum(p_right ** 2, axis=1)
    ginis = -(n_left / len(xs) * h_left + n_right / len(xs) * h_right)

    best_idx = int(np.argmax(ginis))
    return thresholds, ginis, float(thresholds[best_idx]), float(ginis[best_idx])


class DecisionTree(ClassifierMixin, BaseEstimator):

    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        if any(t not in ("real", "categorical") for t in feature_types):
            raise ValueError("Feature types must be 'real' or 'categorical'")
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._feature_types = list(feature_types)
        self._max_depth = max_depth
        self._min_samples_split = 2 if min_samples_split is None else int(min_samples_split)
        self._min_samples_leaf = 1 if min_samples_leaf is None else int(min_samples_leaf)
        if self._max_depth is not None and self._max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if self._min_samples_split < 2 or self._min_samples_leaf < 1:
            raise ValueError("min_samples_split must be >= 2 and min_samples_leaf >= 1")
        self._tree = {}
        self.classes_ = None

    @staticmethod
    def _majority_class(y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        majority = self._majority_class(sub_y)
        node["class"] = majority
        if (np.all(sub_y == sub_y[0]) or
            (self._max_depth is not None and depth >= self._max_depth) or
            len(sub_y) < self._min_samples_split):
            node["type"] = "terminal"
            return

        best = None
        n = len(sub_y)
        for feature, feature_type in enumerate(self._feature_types):
            values = sub_X[:, feature]
            categories_map = None
            if feature_type == "real":
                try:
                    feature_vector = np.asarray(values, dtype=float)
                except (TypeError, ValueError):
                    continue
            else:
                cats, inverse = np.unique(values.astype(str), return_inverse=True)
                rates = np.zeros(len(cats), dtype=float)
                for j in range(len(cats)):
                    mask = inverse == j
                    rates[j] = np.mean(sub_y[mask] == self.classes_[-1])
                order = np.argsort(rates, kind="mergesort")
                categories_map = {cats[idx]: rank for rank, idx in enumerate(order)}
                feature_vector = np.array([categories_map[v] for v in values.astype(str)], dtype=float)

            thresholds, scores, threshold, score = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue
            split = feature_vector < threshold
            n_l, n_r = int(split.sum()), int((~split).sum())
            if n_l < self._min_samples_leaf or n_r < self._min_samples_leaf:
                valid = ((np.arange(len(thresholds)) >= 0))
                order = np.argsort(feature_vector, kind="mergesort")
                sorted_x = feature_vector[order]
                pos = np.flatnonzero(sorted_x[:-1] < sorted_x[1:])
                allowed = (pos + 1 >= self._min_samples_leaf) & (n - pos - 1 >= self._min_samples_leaf)
                if not np.any(allowed):
                    continue
                candidate_scores = scores[allowed]
                candidate_thresholds = thresholds[allowed]
                idx = int(np.argmax(candidate_scores))
                threshold, score = float(candidate_thresholds[idx]), float(candidate_scores[idx])
                split = feature_vector < threshold
            if best is None or score > best["score"]:
                best = {"feature": feature, "type": feature_type,
                        "threshold": threshold, "score": score,
                        "split": split, "categories_map": categories_map}

        if best is None:
            node["type"] = "terminal"
            return

        node["type"] = "nonterminal"
        node["feature_split"] = best["feature"]
        if best["type"] == "real":
            node["threshold"] = best["threshold"]
        else:
            node["categories_split"] = [cat for cat, rank in best["categories_map"].items()
                                         if rank < best["threshold"]]
        node["left_child"], node["right_child"] = {}, {}
        split = best["split"]
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = str(x[feature]) in set(map(str, node["categories_split"]))
        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2D and have the same number of rows as y")
        if X.shape[1] != len(self._feature_types):
            raise ValueError("feature_types length must equal number of columns in X")
        if len(y) == 0:
            raise ValueError("Cannot fit on an empty dataset")
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self._feature_types):
            raise ValueError("feature_types length must equal number of columns in X")
        return np.asarray([self._predict_node(x, self._tree) for x in X])
