import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\\frac {|R_l|}{|R|}H(R_l) -\\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=np.float64)
    target_vector = np.asarray(target_vector, dtype=np.float64)

    n = len(feature_vector)
    if n <= 1:
        return np.array([]), np.array([]), None, -np.inf

    order = np.argsort(feature_vector, kind="mergesort")
    x_sorted = feature_vector[order]
    y_sorted = target_vector[order]

    diff_mask = x_sorted[:-1] != x_sorted[1:]
    if not np.any(diff_mask):
        return np.array([]), np.array([]), None, -np.inf

    split_indices = np.flatnonzero(diff_mask)
    thresholds = 0.5 * (x_sorted[split_indices] + x_sorted[split_indices + 1])

    y_cumsum = np.cumsum(y_sorted)
    total_ones = y_cumsum[-1]

    n_left = split_indices + 1
    n_right = n - n_left

    ones_left = y_cumsum[split_indices]
    ones_right = total_ones - ones_left

    p1_left = ones_left / n_left
    p1_right = ones_right / n_right

    h_left = 1.0 - p1_left ** 2 - (1.0 - p1_left) ** 2
    h_right = 1.0 - p1_right ** 2 - (1.0 - p1_right) ** 2

    ginis = -(n_left / n) * h_left - (n_right / n) * h_right

    best_idx = int(np.argmax(ginis))
    threshold_best = float(thresholds[best_idx])
    gini_best = float(ginis[best_idx])
    return thresholds, ginis, threshold_best, gini_best


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        min_split = 2 if self.min_samples_split is None else self.min_samples_split
        if len(sub_y) < min_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        min_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = np.asarray(sub_X[:, feature], dtype=np.float64)
            elif feature_type == "categorical":
                col = sub_X[:, feature]
                counts = Counter(col)
                clicks = Counter(col[sub_y == 1])
                ratio = {key: clicks.get(key, 0) / current_count for key, current_count in counts.items()}
                sorted_categories = [x[0] for x in sorted(ratio.items(), key=lambda x: x[1])]
                categories_map = {cat: idx for idx, cat in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[x] for x in col], dtype=np.float64)
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if len(thresholds) == 0:
                continue

            if min_leaf > 1:
                x_sorted = np.sort(feature_vector)
                n_left = np.searchsorted(x_sorted, thresholds, side="left")
                n_right = len(sub_y) - n_left
                valid = (n_left >= min_leaf) & (n_right >= min_leaf)
                if not np.any(valid):
                    continue
                valid_thresholds = thresholds[valid]
                valid_ginis = ginis[valid]
                best_idx = int(np.argmax(valid_ginis))
                threshold = float(valid_thresholds[best_idx])
                gini = float(valid_ginis[best_idx])

            cand_split = feature_vector < threshold
            if not np.any(cand_split) or np.all(cand_split):
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = cand_split

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = {cat for cat, idx in categories_map.items() if idx < threshold}
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        else:
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._tree = {}
        self._feature_types = self.feature_types
        self._max_depth = self.max_depth
        self._min_samples_split = self.min_samples_split
        self._min_samples_leaf = self.min_samples_leaf
        self.classes_ = np.unique(y)
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
