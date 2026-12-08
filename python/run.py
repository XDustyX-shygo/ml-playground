"""run.py —— 命令行复现全部实验，并输出可直接贴进报告的结果表。

用法：
    python python/run.py all          # 跑完整流程（默认）
    python python/run.py regression   # 只用线性回归预测期末成绩
    python python/run.py compare      # 四个分类器横向对比 + 5 折交叉验证
    python python/run.py threshold     # 预警阈值扫描（召回率/精确率权衡）
    python python/run.py kmeans        # 学生分群
    python python/run.py tree          # 打印决策树规则
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlcore as M

FEATURES = ["weekly_study_hours", "attendance_rate", "homework_rate", "midterm_score"]
CN = {
    "weekly_study_hours": "周自习时长",
    "attendance_rate": "出勤率",
    "homework_rate": "作业提交率",
    "midterm_score": "期中成绩",
}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "students.csv")


def hr(title=""):
    if title:
        print("\n" + "=" * 62)
        print("  " + title)
        print("=" * 62)
    else:
        print("-" * 62)


def load():
    with open(DATA, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = [[float(r[k]) for k in FEATURES] for r in rows]
    y = [int(r["fail"]) for r in rows]
    score = [float(r["final_score"]) for r in rows]
    return rows, X, y, score


# ---------------------------------------------------------------- 任务一：回归
def task_regression(X, score, quiet=False):
    hr("实验一 · 线性回归：用行为数据预测期末成绩")
    scaler = M.StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xte, ytr, yte = M.train_test_split(Xs, score, test_size=0.3, seed=42, stratify=False)

    model = M.LinearRegression(l2=1e-3).fit_normal(Xtr, ytr)
    pred = model.predict(Xte)
    print("训练集 %d 条，测试集 %d 条" % (len(Xtr), len(Xte)))
    print("模型：final_score = b + Σ wⱼ·xⱼ（特征已标准化）")
    print("截距 b = %.3f" % model.b)
    hr()
    print("%-14s %10s %10s %10s" % ("特征", "权重w", "|w|排序", "相关系数r"))
    order = sorted(range(len(FEATURES)), key=lambda j: -abs(model.w[j]))
    rank = {j: i + 1 for i, j in enumerate(order)}
    for j, name in enumerate(FEATURES):
        col = [row[j] for row in X]
        r = _pearson(col, score)
        print("%-14s %10.3f %10d %10.3f" % (CN[name], model.w[j], rank[j], r))
    print()
    print("测试集 MSE  = %6.2f（分²）" % M.mse(yte, pred))
    print("测试集 RMSE = %6.2f（分）  ← 预测误差的平均量级" % (M.mse(yte, pred) ** 0.5))
    print("测试集 R²   = %6.3f        ← 解释了成绩方差的百分比" % M.r2(yte, pred))

    # 梯度下降版：对期中成绩做一元回归，记录 loss 轨迹，验证"学习率"的影响
    hr("对照实验：一元回归（期中成绩 → 期末成绩）与学习率")
    x1 = [[row[3]] for row in X]
    s1 = M.StandardScaler().fit(x1)
    x1s = s1.transform(x1)
    x1tr, x1te, y1tr, y1te = M.train_test_split(x1s, score, 0.3, 42, stratify=False)
    for lr in (0.01, 0.1, 1.5, 2.1):
        gd = M.LinearRegression().fit_gd(x1tr, y1tr, lr=lr, epochs=60)
        loss = gd.loss_history[-1]
        tag = {0.01: "太小：60 步还没走到", 0.1: "合适：稳定收敛",
               1.5: "偏大：来回跳但还能收", 2.1: "过大：直接发散"}[lr]
        print("学习率 %.2f → 第60步训练损失 %14.2f，测试 R² %7.3f   %s"
              % (lr, loss, M.r2(y1te, gd.predict(x1te)), tag))
    print("梯度下降的步长不是越大越好：步子小于最优点就前进，跨过最优点就会反复横跳，")
    print("再大就会每一步都离最优点更远，损失指数级爆炸。")
    return {"mse": M.mse(yte, pred), "rmse": M.mse(yte, pred) ** 0.5,
            "r2": M.r2(yte, pred), "weights": dict(zip(FEATURES, model.w)),
            "intercept": model.b}


def _pearson(a, b):
    ma, mb = M.mean(a), M.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) ** 0.5) * (sum((y - mb) ** 2 for y in b) ** 0.5)
    return num / den if den else 0.0


# ------------------------------------------------------- 任务二：分类器对比
def _models():
    return [
        ("逻辑回归", lambda: M.LogisticRegression(lr=0.3, epochs=800, l2=0.01), True),
        ("K 近邻(k=15)", lambda: M.KNN(k=15), True),
        ("决策树(depth=4)", lambda: M.DecisionTree(max_depth=4, min_samples_split=8), False),
        ("朴素贝叶斯", lambda: M.GaussianNB(), True),
    ]


def task_compare(X, y, quiet=False):
    hr("实验二 · 四个分类器的横向对比（任务：预测是否会挂科）")
    scaler = M.StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xte, ytr, yte = M.train_test_split(Xs, y, 0.3, seed=42)
    print("分层留出法：训练 %d 条 / 测试 %d 条（正类=挂科，占 %.1f%%）"
          % (len(Xtr), len(Xte), 100.0 * sum(y) / len(y)))
    hr()
    print("%-16s %8s %8s %8s %8s %10s" % ("模型", "准确率", "精确率", "召回率", "F1", "5折CV"))
    results = {}
    for name, build, needs_scale in _models():
        model = build().fit(Xtr, ytr)
        pred = model.predict(Xte)
        s = M.summarize(yte, pred)
        cvs = []
        for tr, te in M.stratified_kfold(y, 5):
            fold_model = build().fit([Xs[i] for i in tr], [y[i] for i in tr])
            cvs.append(M.accuracy([y[i] for i in te], fold_model.predict([Xs[i] for i in te])))
        cv = M.mean(cvs)
        results[name] = dict(s, cv=cv)
        print("%-16s %8.3f %8.3f %8.3f %8.3f %10.3f" %
              (name, s["accuracy"], s["precision"], s["recall"], s["f1"], cv))
    print("\n注：召回率 = 真正会被预警到的挂科学生比例，是学业预警场景最该看的指标。")
    return results, (Xtr, Xte, ytr, yte)


# ------------------------------------------------------------ 任务三：阈值
def task_threshold(X, y):
    hr("实验三 · 预警阈值扫描：为什么不直接用 0.5")
    scaler = M.StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xte, ytr, yte = M.train_test_split(Xs, y, 0.3, seed=42)
    model = M.LogisticRegression(lr=0.3, epochs=800).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)
    print("%8s %10s %10s %10s %10s" % ("阈值", "预警人数", "精确率", "召回率", "F1"))
    rows = []
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        pred = [1 if p >= t else 0 for p in proba]
        s = M.summarize(yte, pred)
        rows.append(dict(threshold=t, flagged=sum(pred), **s))
        print("%8.1f %10d %10.3f %10.3f %10.3f" %
              (t, sum(pred), s["precision"], s["recall"], s["f1"]))
    print("\n阈值调低 → 抓得更全但误报变多；调高 → 只说很有把握的话，但会漏人。")
    print("教务场景通常宁可多提醒几个，也不愿漏掉一个可能挂科的学生。")
    return rows


def task_tree(X, y):
    hr("实验四 · 决策树学到的规则（用原始单位，无需标准化）")
    # 决策树只看大小顺序，对量纲不敏感，所以直接用原始数值，规则更好读
    tree = M.DecisionTree(max_depth=4, min_samples_split=8).fit(X, y, FEATURES)
    importances = {}

    def walk(node):
        if "feature" in node:
            name = FEATURES[node["feature"]]
            importances[name] = importances.get(name, 0.0) + node["gain"] * node["n"] / len(y)
            walk(node["left"])
            walk(node["right"])

    walk(tree.root)
    for j, line in enumerate(tree.rules(), 1):
        line = line.replace("and →", "→")
        for k in FEATURES:
            line = line.replace(k, CN[k])
        print("R%d. %s" % (j, line))
    hr()
    print("%-14s %10s" % ("特征", "重要性%"))
    total = sum(importances.values()) or 1.0
    for k, v in sorted(importances.items(), key=lambda kv: -kv[1]):
        print("%-14s %10.1f" % (CN[k], 100.0 * v / total))
    return {CN[k]: round(100.0 * v / total, 1) for k, v in importances.items()}


def task_kmeans(X, rows):
    hr("实验五 · K-Means：把学生分成几类（无监督，不用成绩标签）")
    # 只用两个可解释的二维特征：出勤率、周自习时长
    raw = [[float(r["attendance_rate"]), float(r["weekly_study_hours"])] for r in rows]
    pts = M.StandardScaler().fit_transform(raw)   # 两个特征量纲差很大，必须先标准化
    print("%6s %14s" % ("K", "簇内平方和 SSE"))
    inertia = {}
    for k in range(2, 7):
        km = M.KMeans(k=k, seed=7).fit(pts)
        inertia[k] = km.inertia_history[-1]
        print("%6d %14.1f" % (k, km.inertia_history[-1]))
    print("\n肘部法则：K 从 2 到 3 下降最快，3 之后收益明显变小 → 选 K=3。")

    km = M.KMeans(k=3, seed=7).fit(pts)
    # 用每簇的平均期末成绩给簇起名字（成绩只用于事后解读，不参与聚类）
    hr("K=3 的簇画像")
    print("%6s %8s %14s %14s %14s" % ("簇", "人数", "平均出勤率", "平均自习时长", "平均期末分"))
    for c in range(3):
        idx = [i for i, l in enumerate(km.labels_) if l == c]
        print("%6d %8d %14.1f %14.1f %14.1f" % (
            c, len(idx),
            M.mean([raw[i][0] for i in idx]),
            M.mean([raw[i][1] for i in idx]),
            M.mean([float(rows[i]["final_score"]) for i in idx])))
    print("\n聚类完全没看成绩，却把'高投入—高产出''低投入—高风险'的人分开了：")
    print("这说明行为特征本身就携带了学业风险的信号。")
    return {str(k): round(v, 1) for k, v in inertia.items()}


def task_confusion(X, y):
    hr("实验六 · 逻辑回归的混淆矩阵（阈值 0.5）")
    scaler = M.StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xte, ytr, yte = M.train_test_split(Xs, y, 0.3, seed=42)
    model = M.LogisticRegression(lr=0.3, epochs=800).fit(Xtr, ytr)
    pred = model.predict(Xte)
    (tn, fp), (fn, tp) = M.confusion_matrix(yte, pred)
    print("                      预测：通过   预测：挂科")
    print("  实际：通过           %6d      %6d" % (tn, fp))
    print("  实际：挂科           %6d      %6d" % (fn, tp))
    print("\n  正确 %d 人，错误 %d 人；漏报（FN）%d 人，误报（FP）%d 人。"
          % (tn + tp, fp + fn, fn, fp))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def task_stats(rows, X, y, score):
    hr("数据集概览")
    print("样本 %d 条，特征 %d 个，正类（挂科）%d 条（%.1f%%）"
          % (len(rows), len(FEATURES), sum(y), 100.0 * sum(y) / len(y)))
    print("%-14s %8s %8s %8s %8s" % ("特征", "最小", "均值", "最大", "标准差"))
    for j, name in enumerate(FEATURES):
        col = [r[j] for r in X]
        print("%-14s %8.1f %8.1f %8.1f %8.1f" % (CN[name], min(col), M.mean(col), max(col), M.std(col)))
    print("\n标签分布：通过 %d / 挂科 %d，属于轻度不平衡数据。" % (len(y) - sum(y), sum(y)))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    rows, X, y, score = load()
    out = {}
    if cmd in ("all", "stats"):
        task_stats(rows, X, y, score)
    if cmd in ("all", "regression"):
        out["regression"] = task_regression(X, score)
    if cmd in ("all", "compare"):
        res, _ = task_compare(X, y)
        out["compare"] = res
    if cmd in ("all", "confusion"):
        out["confusion"] = task_confusion(X, y)
    if cmd in ("all", "threshold"):
        out["threshold"] = task_threshold(X, y)
    if cmd in ("all", "tree"):
        out["tree"] = task_tree(X, y)
    if cmd in ("all", "kmeans"):
        out["kmeans"] = task_kmeans(X, rows)
    if cmd == "all":
        with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("\n结果已写入 python/results.json")


if __name__ == "__main__":
    main()
