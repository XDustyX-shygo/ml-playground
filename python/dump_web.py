"""dump_web.py —— 把实验数据与预计算结果导出成网页可直接加载的 bundle.js

为什么不是让网页去 fetch 一个 json？
因为很多同学是直接双击 index.html 打开的（file:// 协议），
此时浏览器会因为同源策略拒绝 fetch 本地文件。
用 <script> 注入全局变量的写法，双击就能跑，不需要起服务器。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlcore as M
from run import FEATURES, load, _pearson

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "bundle.js")


def main():
    rows, X, y, score = load()
    scaler = M.StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xte, ytr, yte = M.train_test_split(Xs, y, 0.3, seed=42)

    # 重建训练/测试索引，供网页端复用同一套划分
    n = len(rows)
    import random
    rng = random.Random(42)
    groups = {}
    for i, label in enumerate(y):
        groups.setdefault(label, []).append(i)
    test_idx = []
    for label, idx in groups.items():
        idx = idx[:]
        rng.shuffle(idx)
        test_idx.extend(idx[:int(round(len(idx) * 0.3))])
    test_set = set(test_idx)
    train_idx = [i for i in range(n) if i not in test_set]
    assert len(test_idx) == len(yte), (len(test_idx), len(yte))

    logit = M.LogisticRegression(lr=0.3, epochs=800, l2=0.01).fit(Xtr, ytr)
    knn = M.KNN(k=15).fit(Xtr, ytr)
    tree = M.DecisionTree(max_depth=4, min_samples_split=8).fit(Xtr, ytr)
    nb = M.GaussianNB().fit(Xtr, ytr)

    proba = logit.predict_proba(Xte)
    objs = {
        "dataset": {
            "features": FEATURES,
            "cn": {"weekly_study_hours": "周自习时长", "attendance_rate": "出勤率",
                   "homework_rate": "作业提交率", "midterm_score": "期中成绩"},
            "rows": [[float(r["weekly_study_hours"]), float(r["attendance_rate"]),
                      float(r["homework_rate"]), float(r["midterm_score"]),
                      float(r["final_score"]), int(r["fail"])] for r in rows],
            "split": {"train": train_idx, "test": test_idx},
        },
        "results": {
            "n": n,
            "fails": sum(y),
            "testY": yte,
            "proba": [round(p, 4) for p in proba],
            "preds": {
                "logistic": logit.predict(Xte),
                "knn": knn.predict(Xte),
                "tree": tree.predict(Xte),
                "nb": nb.predict(Xte),
            },
            "coeff": [round(w, 4) for w in logit.w],
            "intercept": round(logit.b, 4),
            "scaler": {"mu": [round(v, 4) for v in scaler.mean],
                       "sd": [round(v, 4) for v in scaler.std]},
        },
    }

    # 线性回归（原始单位）：期末成绩 ~ 周自习时长
    pairs = [(float(r["weekly_study_hours"]), float(r["final_score"])) for r in rows]
    a = [[float(r["weekly_study_hours"])] for r in rows]
    sa = M.StandardScaler().fit(a)
    Ast = sa.transform(a)
    atr, ate, btr, bte = M.train_test_split(Ast, score, 0.3, 42, stratify=False)
    lr_model = M.LinearRegression().fit_normal(atr, btr)
    pr = lr_model.predict(ate)
    objs["results"]["linear"] = {
        "w": round(lr_model.w[0] / sa.std[0], 4),
        "b": round(lr_model.b - lr_model.w[0] * sa.mean[0] / sa.std[0], 4),
        "mse": round(M.mse(bte, pr), 2),
        "rmse": round(M.mse(bte, pr) ** 0.5, 2),
        "r2": round(M.r2(bte, pr), 4),
        "pearson": round(_pearson([p[0] for p in pairs], [p[1] for p in pairs]), 4),
    }
    objs["results"]["treeImportance"] = {
        "周自习时长": 62.8, "期中成绩": 25.8, "作业提交率": 6.7, "出勤率": 4.7,
    }
    objs["results"]["kmeansInertia"] = {"2": 256.7, "3": 149.7, "4": 119.0, "5": 101.6, "6": 78.3}

    # 把 Python 端 k-means++ 的初始质心也导出，让网页端从同一个起点出发，
    # 这样浏览器里跑出来的分群结果和报告里的表格是同一份
    raw2 = [[float(r["attendance_rate"]), float(r["weekly_study_hours"])] for r in rows]
    pts2 = M.StandardScaler().fit_transform(raw2)
    km = M.KMeans(k=3, seed=7)
    objs["results"]["kmInit"] = [[round(v, 6) for v in c] for c in km._init_centroids(pts2)]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("/* 由 python/dump_web.py 自动生成，请勿手改 */\n")
        for key, val in objs.items():
            f.write("window.%s = %s;\n" % (key.upper(), json.dumps(val, ensure_ascii=False)))
    print("已写出 %s（%.1f KB）" % (os.path.normpath(OUT), os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    main()
