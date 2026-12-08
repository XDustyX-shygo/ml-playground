"""test_mlcore.py —— 用已知答案的数据验证每个算法实现是否正确

run:  python -m unittest discover -s tests -v
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import mlcore as M


class TestBasics(unittest.TestCase):
    def test_sigmoid(self):
        self.assertAlmostEqual(M.sigmoid(0), 0.5, places=9)
        self.assertGreater(M.sigmoid(10), 0.9999)     # 不能溢出
        self.assertLess(M.sigmoid(-10), 0.0001)
        self.assertAlmostEqual(M.sigmoid(2) + M.sigmoid(-2), 1.0, places=9)

    def test_scaler(self):
        X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
        Z = M.StandardScaler().fit_transform(X)
        for j in range(2):
            col = [r[j] for r in Z]
            self.assertAlmostEqual(M.mean(col), 0.0, places=9)
            self.assertAlmostEqual(M.std(col), 1.0, places=9)


class TestRegression(unittest.TestCase):
    def test_exact_line(self):
        """y = 3x + 5 上的点，正规方程应该把参数还原出来。"""
        X = [[x] for x in range(-5, 6)]
        y = [3.0 * x[0] + 5.0 for x in X]
        model = M.LinearRegression().fit_normal(X, y)
        self.assertAlmostEqual(model.w[0], 3.0, places=6)
        self.assertAlmostEqual(model.b, 5.0, places=6)
        self.assertAlmostEqual(M.r2(y, model.predict(X)), 1.0, places=9)

    def test_gd_converges(self):
        """梯度下降应该单调地接近最优解，且学习率过大时发散。"""
        X = [[x / 10.0] for x in range(0, 40)]
        y = [2.0 * x[0] + 1.0 for x in X]
        good = M.LinearRegression().fit_gd(X, y, lr=0.1, epochs=300)
        self.assertLess(good.loss_history[-1], 1e-6)
        self.assertGreater(good.loss_history[0], good.loss_history[-1])

        bad = M.LinearRegression().fit_gd(X, y, lr=2.5, epochs=60)
        self.assertGreater(bad.loss_history[-1], bad.loss_history[0] * 10)  # 发散

    def test_r2_of_mean_predictor_is_zero(self):
        y = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(M.r2(y, [2.5] * 4), 0.0, places=9)


class TestClassification(unittest.TestCase):
    def test_logistic_separable(self):
        """两类点分得很开，逻辑回归应该 100% 分开，且概率有明显的两头。"""
        X = [[-2.0], [-1.5], [-1.0], [1.0], [1.5], [2.0]]
        y = [0, 0, 0, 1, 1, 1]
        model = M.LogisticRegression(lr=0.5, epochs=800, l2=0.0).fit(X, y)
        self.assertEqual(model.predict(X), y)
        p = model.predict_proba(X)
        self.assertLess(p[0], 0.1)
        self.assertGreater(p[-1], 0.9)

    def test_knn_toy(self):
        X = [[0.0], [0.1], [1.0], [1.1]]
        y = [0, 0, 1, 1]
        knn = M.KNN(k=3).fit(X, y)
        self.assertEqual(knn.predict([[0.05], [1.05]]), [0, 1])
        self.assertEqual(knn.predict([[0.02]])[0], 0)

    def test_tree_splits_cleanly(self):
        """一个能一刀切干净的数据集，树学到的阈值应该落在空隙里。"""
        X = [[v] for v in [1, 2, 3, 8, 9, 10]]
        y = [0, 0, 0, 1, 1, 1]
        tree = M.DecisionTree(max_depth=2, min_samples_split=2).fit(X, y)
        self.assertEqual(tree.predict([[0], [5], [100]]), [0, 0, 1])
        self.assertTrue(3 < tree.root["threshold"] < 8)

    def test_nb_orders_posterior_correctly(self):
        X = [[1.0], [1.2], [1.4], [5.0], [5.2], [5.4]]
        y = [0, 0, 0, 1, 1, 1]
        nb = M.GaussianNB().fit(X, y)
        self.assertEqual(nb.predict([[1.1], [5.1]]), [0, 1])


class TestClustering(unittest.TestCase):
    def test_kmeans_recovers_blobs(self):
        """三团明显分开的点，K-Means 应该把它们完全分开。"""
        pts = [[0, 0], [0.1, 0.1], [0, 0.1],
               [5, 5], [5.1, 5], [5, 5.1],
               [10, 0], [10.1, 0], [10, 0.1]]
        km = M.KMeans(k=3, seed=3).fit(pts)
        groups = {}
        for p, lab in zip(pts, km.labels_):
            groups.setdefault(lab, set()).add(tuple(p))
        self.assertEqual(len(groups), 3)
        for members in groups.values():
            self.assertEqual(len(members), 3)

    def test_inertia_decreases(self):
        pts = [[math.sin(i * 0.3) * 5 + (i % 3) * 4, math.cos(i * 0.2) * 5] for i in range(60)]
        km = M.KMeans(k=4, seed=1).fit(pts)
        h = km.inertia_history
        self.assertGreater(len(h), 1)
        for a, b in zip(h, h[1:]):
            self.assertLessEqual(b, a + 1e-9)      # 单调不增

    def test_inertia_drops_as_k_grows(self):
        pts = [[i % 7, i % 5] for i in range(80)]
        sse = [M.KMeans(k=k, seed=2).fit(pts).inertia_history[-1] for k in (2, 3, 5)]
        self.assertGreater(sse[0], sse[1])
        self.assertGreater(sse[1], sse[2])


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix(self):
        y_true = [1, 1, 0, 0, 1]
        y_pred = [1, 0, 1, 0, 1]
        (tn, fp), (fn, tp) = M.confusion_matrix(y_true, y_pred)
        self.assertEqual((tn, fp, fn, tp), (1, 1, 1, 2))

    def test_prf(self):
        y_true = [1, 1, 0, 0, 1]
        y_pred = [1, 0, 1, 0, 1]
        self.assertAlmostEqual(M.accuracy(y_true, y_pred), 0.6)
        self.assertAlmostEqual(M.precision(y_true, y_pred), 2 / 3)
        self.assertAlmostEqual(M.recall(y_true, y_pred), 2 / 3)
        self.assertAlmostEqual(M.f1_score(y_true, y_pred), 2 / 3)

    def test_split_is_stratified(self):
        y = [0] * 70 + [1] * 30
        X = [[i] for i in range(100)]
        Xtr, Xte, ytr, yte = M.train_test_split(X, y, 0.3, seed=1)
        self.assertEqual(len(yte), 30)
        self.assertAlmostEqual(sum(yte) / len(yte), 0.3, places=9)
        self.assertEqual(len(Xtr), 70)

    def test_kfold_partitions_cover_all(self):
        y = [0, 1] * 25
        folds = M.stratified_kfold(y, k=5)
        seen = sorted(i for _, te in folds for i in te)
        self.assertEqual(seen, list(range(50)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
