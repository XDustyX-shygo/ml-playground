"""mlcore —— 一个只用 Python 标准库实现的机器学习核心库。

本文件是《人工智能导论》第五章（机器学习）实验项目的算法内核，和网页端
assets/core.js 一一对应：同一套公式，两种语言的实现。

包含：
    - 数据预处理：StandardScaler、train_test_split、stratified_kfold
    - 监督学习：LinearRegression、LogisticRegression、KNN、DecisionTree、GaussianNB
    - 无监督学习：KMeans
    - 评价指标：accuracy / precision / recall / f1 / confusion_matrix / mse / r2

设计原则：不依赖 numpy，矩阵运算用 list[list[float]] 手写，
这样每一步梯度、每一次分裂都能被直接读懂，而不是被框架藏起来。
"""

import math
import random

# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sigmoid(z):
    # 分正负两支写，避免 exp 溢出
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def argmax(xs):
    best, bi = xs[0], 0
    for i, v in enumerate(xs):
        if v > best:
            best, bi = v, i
    return bi


class StandardScaler:
    """把每一列变成均值 0、标准差 1。梯度下降对尺度非常敏感，必须做。"""

    def fit(self, X):
        n, d = len(X), len(X[0])
        self.mean = [mean([X[i][j] for i in range(n)]) for j in range(d)]
        self.std = [std([X[i][j] for i in range(n)]) or 1.0 for j in range(d)]
        return self

    def transform(self, X):
        return [[(row[j] - self.mean[j]) / self.std[j] for j in range(len(row))]
                for row in X]

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def train_test_split(X, y, test_size=0.3, seed=42, stratify=True):
    """分层留出法：保证训练集/测试集里正负样本比例与原始数据一致。"""
    rng = random.Random(seed)
    n = len(X)
    if stratify:
        groups = {}
        for i, label in enumerate(y):
            groups.setdefault(label, []).append(i)
        test_idx = []
        for label, idx in groups.items():
            idx = idx[:]
            rng.shuffle(idx)
            k = int(round(len(idx) * test_size))
            test_idx.extend(idx[:k])
    else:
        idx = list(range(n))
        rng.shuffle(idx)
        test_idx = idx[:int(round(n * test_size))]
    test_set = set(test_idx)
    train_idx = [i for i in range(n) if i not in test_set]
    rng.shuffle(test_idx)
    return ([X[i] for i in train_idx], [X[i] for i in test_idx],
            [y[i] for i in train_idx], [y[i] for i in test_idx])


def stratified_kfold(y, k=5, seed=7):
    """分层 K 折：返回 [(train_idx, test_idx), ...]。小样本时比单次划分更可信。"""
    rng = random.Random(seed)
    groups = {}
    for i, label in enumerate(y):
        groups.setdefault(label, []).append(i)
    folds = [[] for _ in range(k)]
    for label, idx in groups.items():
        idx = idx[:]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            folds[pos % k].append(i)
    out = []
    for f in range(k):
        test_idx = sorted(folds[f])
        test_set = set(test_idx)
        train_idx = [i for i in range(len(y)) if i not in test_set]
        out.append((train_idx, test_idx))
    return out


# --------------------------------------------------------------------------
# 线性回归
# --------------------------------------------------------------------------


class LinearRegression:
    """最小二乘线性回归。

    fit_normal: 正规方程 w = (XᵀX + λI)⁻¹Xᵀy，用高斯消元解，一步到位。
    fit_gd    : 梯度下降，逐步逼近，可以记录 loss 轨迹（网页端动画用的就是它）。
    """

    def __init__(self, l2=0.0):
        self.l2 = l2
        self.w = []
        self.b = 0.0
        self.loss_history = []

    def fit_normal(self, X, y):
        n, d = len(X), len(X[0])
        # 构造增广设计矩阵 [X, 1]，把截距并入权重向量
        A = [[X[i][j] for j in range(d)] + [1.0] for i in range(n)]
        m = d + 1
        # 正规方程左端 AᵀA + λI，右端 Aᵀy
        ata = [[sum(A[i][p] * A[i][q] for i in range(n)) for q in range(m)]
               for p in range(m)]
        for p in range(m - 1):          # 不惩罚截距
            ata[p][p] += self.l2
        aty = [sum(A[i][p] * y[i] for i in range(n)) for p in range(m)]
        sol = _solve(ata, aty)
        self.w, self.b = sol[:-1], sol[-1]
        return self

    def fit_gd(self, X, y, lr=0.1, epochs=200):
        n, d = len(X), len(X[0])
        self.w, self.b = [0.0] * d, 0.0
        self.loss_history = []
        for _ in range(epochs):
            pred = [dot(self.w, X[i]) + self.b for i in range(n)]
            err = [pred[i] - y[i] for i in range(n)]
            self.loss_history.append(sum(e * e for e in err) / (2 * n))
            gw = [sum(err[i] * X[i][j] for i in range(n)) / n for j in range(d)]
            gb = sum(err) / n
            for j in range(d):
                self.w[j] -= lr * gw[j]
            self.b -= lr * gb
        return self

    def predict(self, X):
        return [dot(self.w, row) + self.b for row in X]


def _solve(A, b):
    """高斯消元（带部分主元）解线性方程组 A x = b。"""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        pv = M[col][col]
        if abs(pv) < 1e-12:
            continue
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col] / pv
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


# --------------------------------------------------------------------------
# 逻辑回归
# --------------------------------------------------------------------------


class LogisticRegression:
    """逻辑回归：线性打分 z = wᵀx + b，再用 sigmoid 压到 (0,1) 当概率。

    损失是交叉熵 L = -1/n Σ[y log p + (1-y) log(1-p)]，
    它对 w 的梯度出奇地干净：(p - y) x。这就是"误差反传"最简单的样子。
    """

    def __init__(self, lr=0.2, epochs=600, l2=0.01):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w, self.b = [], 0.0
        self.loss_history = []

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w, self.b = [0.0] * d, 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            p = [sigmoid(dot(self.w, X[i]) + self.b) for i in range(n)]
            loss = 0.0
            for i in range(n):
                pi = min(max(p[i], 1e-9), 1 - 1e-9)
                loss -= y[i] * math.log(pi) + (1 - y[i]) * math.log(1 - pi)
            loss = loss / n + 0.5 * self.l2 * dot(self.w, self.w)
            self.loss_history.append(loss)
            gw = [sum((p[i] - y[i]) * X[i][j] for i in range(n)) / n
                  + self.l2 * self.w[j] for j in range(d)]
            gb = sum(p[i] - y[i] for i in range(n)) / n
            for j in range(d):
                self.w[j] -= self.lr * gw[j]
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X):
        return [sigmoid(dot(self.w, row) + self.b) for row in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


# --------------------------------------------------------------------------
# K 近邻
# --------------------------------------------------------------------------


class KNN:
    """K 近邻：不训练，只把训练集记下来；预测时找最近的 K 个邻居投票。

    典型"懒惰学习"：fit 是 O(1)，predict 是 O(n·d)。
    距离用欧氏距离，投票按 1/距离 加权，避免平票也避免远邻居乱投票。
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict_one(self, x):
        dists = [(math.dist(x, xi), label) for xi, label in zip(self.X, self.y)]
        dists.sort(key=lambda t: t[0])
        votes = {}
        for dist, label in dists[:self.k]:
            votes[label] = votes.get(label, 0.0) + 1.0 / (dist + 1e-6)
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def predict(self, X):
        return [self.predict_one(x) for x in X]


# --------------------------------------------------------------------------
# 决策树（CART，基尼不纯度）
# --------------------------------------------------------------------------


class DecisionTree:
    """CART 分类树：每次挑一个特征和一个阈值，把数据切成两半，让子节点"更纯"。

    不纯度用基尼系数 G = 1 - Σ p_k²。切分增益 = 父不纯度 - 子不纯度加权和。
    递归到纯节点 / 达到最大深度 / 样本太少为止，预测时取叶子里的多数类。
    """

    def __init__(self, max_depth=4, min_samples_split=8):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.feature_names = None

    def fit(self, X, y, feature_names=None):
        self.feature_names = feature_names or ["x%d" % j for j in range(len(X[0]))]
        self.root = self._build(X, y, 0)
        return self

    @staticmethod
    def _gini(y):
        if not y:
            return 0.0
        p = sum(y) / len(y)
        return 1 - p * p - (1 - p) * (1 - p)

    def _build(self, X, y, depth):
        node = {"n": len(y), "gini": self._gini(y),
                "value": 1 if sum(y) * 2 >= len(y) else 0}
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or node["gini"] == 0.0):
            return node

        best = None
        d = len(X[0])
        for j in range(d):
            values = sorted({X[i][j] for i in range(len(X))})
            # 候选阈值取相邻取值的中点，避免切在同一个值上
            for a, b in zip(values, values[1:]):
                thr = (a + b) / 2
                left = [i for i in range(len(X)) if X[i][j] <= thr]
                if not left or len(left) == len(X):
                    continue
                right = [i for i in range(len(X)) if X[i][j] > thr]
                gl = self._gini([y[i] for i in left])
                gr = self._gini([y[i] for i in right])
                gain = node["gini"] - (len(left) * gl + len(right) * gr) / len(X)
                if best is None or gain > best[0]:
                    best = (gain, j, thr, left, right)
        if best is None or best[0] <= 1e-9:
            return node

        gain, j, thr, left, right = best
        node.update({"feature": j, "threshold": thr, "gain": gain})
        node["left"] = self._build([X[i] for i in left], [y[i] for i in left], depth + 1)
        node["right"] = self._build([X[i] for i in right], [y[i] for i in right], depth + 1)
        return node

    def _walk(self, x, node):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["value"]

    def predict(self, X):
        return [self._walk(x, self.root) for x in X]

    def rules(self, node=None, prefix="if "):
        """把树打印成人能读的 if-else 规则，报告里很好用。"""
        node = node or self.root
        if "feature" not in node:
            return ["%s→ %s（n=%d）" % (prefix, "挂科" if node["value"] else "通过", node["n"])]
        name = self.feature_names[node["feature"]]
        out = []
        out += self.rules(node["left"], "%s%s ≤ %.2f and " % (prefix, name, node["threshold"]))
        out += self.rules(node["right"], "%s%s > %.2f and " % (prefix, name, node["threshold"]))
        return out


# --------------------------------------------------------------------------
# 高斯朴素贝叶斯
# --------------------------------------------------------------------------


class GaussianNB:
    """朴素贝叶斯：假设每个特征在类别内服从正态分布，且特征条件独立。

    P(y|x) ∝ P(y) Π P(x_j|y)。训练就是数先验、算均值方差，快到几乎没有成本。
    它给不出精准概率，但在小样本上经常意外地稳。
    """

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.classes = sorted(set(y))
        self.prior, self.mu, self.var = {}, {}, {}
        for c in self.classes:
            idx = [i for i in range(n) if y[i] == c]
            self.prior[c] = len(idx) / n
            self.mu[c] = [mean([X[i][j] for i in idx]) for j in range(d)]
            self.var[c] = [max(std([X[i][j] for i in idx]) ** 2, 1e-6) for j in range(d)]
        return self

    def predict(self, X):
        out = []
        for x in X:
            scores = []
            for c in self.classes:
                s = math.log(self.prior[c])
                for j, v in enumerate(x):
                    s += (-0.5 * math.log(2 * math.pi * self.var[c][j])
                          - (v - self.mu[c][j]) ** 2 / (2 * self.var[c][j]))
                scores.append(s)
            out.append(self.classes[argmax(scores)])
        return out


# --------------------------------------------------------------------------
# K-Means 聚类
# --------------------------------------------------------------------------


class KMeans:
    """K-Means：反复做两件事——把点分给最近的质心，把质心挪到簇的均值。

    每轮迭代目标函数 J = Σ‖x - μ‖² 都不会上升，所以一定收敛（可能收敛到局部最优，
    因此需要 k-means++ 初始化）。
    """

    def __init__(self, k=3, max_iter=100, seed=42):
        self.k, self.max_iter, self.seed = k, max_iter, seed
        self.inertia_history = []

    def _init_centroids(self, X):
        rng = random.Random(self.seed)
        centroids = [list(X[rng.randrange(len(X))])]
        while len(centroids) < self.k:
            d2 = [min(math.dist(x, c) ** 2 for c in centroids) for x in X]
            total = sum(d2)
            if total == 0:
                centroids.append(list(X[rng.randrange(len(X))]))
                continue
            r = rng.random() * total
            acc = 0.0
            for x, w in zip(X, d2):
                acc += w
                if acc >= r:
                    centroids.append(list(x))
                    break
        return centroids

    def fit(self, X):
        self.centroids = self._init_centroids(X)
        self.inertia_history = []
        for _ in range(self.max_iter):
            labels = [min(range(self.k), key=lambda c: math.dist(x, self.centroids[c]))
                      for x in X]
            inertia = sum(math.dist(X[i], self.centroids[labels[i]]) ** 2
                          for i in range(len(X)))
            self.inertia_history.append(inertia)

            new = []
            for c in range(self.k):
                members = [X[i] for i in range(len(X)) if labels[i] == c]
                if members:
                    new.append([mean([m[j] for m in members]) for j in range(len(X[0]))])
                else:                       # 空簇：重新随机放一个，防止塌缩
                    new.append(list(X[(c * 37 + 11) % len(X)]))
            if all(math.dist(a, b) < 1e-6 for a, b in zip(new, self.centroids)):
                self.centroids = new
                break
            self.centroids = new
        self.labels_ = [min(range(self.k), key=lambda c: math.dist(x, self.centroids[c]))
                        for x in X]
        return self


# --------------------------------------------------------------------------
# 评价指标
# --------------------------------------------------------------------------


def confusion_matrix(y_true, y_pred):
    """返回 ((TN, FP), (FN, TP))。正类是"挂科"，所以 TP = 正确预警到的挂科。"""
    tn = fp = fn = tp = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 0:
            tn += 1
        elif t == 0 and p == 1:
            fp += 1
        else:
            fn += 1
    return (tn, fp), (fn, tp)


def accuracy(y_true, y_pred):
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def precision(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    return tp / (tp + fn) if tp + fn else 0.0


def f1_score(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def mse(y_true, y_pred):
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


def r2(y_true, y_pred):
    m = mean(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - m) ** 2 for t in y_true)
    return 1 - ss_res / ss_tot if ss_tot else 0.0


def summarize(y_true, y_pred):
    return {"accuracy": accuracy(y_true, y_pred),
            "precision": precision(y_true, y_pred),
            "recall": recall(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)}
