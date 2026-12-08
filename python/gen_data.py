"""生成实验数据集：高校学生学业预警样本（合成数据，可复现）

数据来源说明
------------
本实验不涉及真实学生隐私数据。样本由潜在变量模型合成：
  - 每个学生先抽一个"学习投入度" d 与"基础能力" a（标准正态）
  - 出勤率、作业提交率、每周自习时长、期中成绩由 d、a 线性生成并加噪声
  - 期末成绩由期中成绩与行为特征线性决定，再叠加噪声
潜在变量 d、a 是模型看不到的"真实原因"，我们只能观察到它们的外在表现，
这正是机器学习要解决的反问题。

运行：python python/gen_data.py
"""
import csv
import random
import os

SEED = 20241208
N = 320
random.seed(SEED)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def gauss():
    return random.gauss(0, 1)


rows = []
for i in range(1, N + 1):
    d = gauss()                      # 学习投入度（潜在变量，不可观测）
    a = gauss()                      # 基础能力（潜在变量，不可观测）

    attendance = clamp(72 + 9 * d + 4.5 * a + random.gauss(0, 5), 42, 100)
    homework = clamp(68 + 15 * d + 6 * a + random.gauss(0, 8), 25, 100)
    study = clamp(12 + 7.5 * d + 2.2 * a + random.gauss(0, 3), 1, 34)
    midterm = clamp(56 + 11 * a + 7 * d + random.gauss(0, 9), 12, 99)

    final = (0.52 * midterm + 1.15 * study + 0.22 * attendance
             + 0.24 * homework + 6.0 + random.gauss(0, 6.5))
    final = clamp(final, 5, 100)

    rows.append({
        "student_id": "S%04d" % i,
        "weekly_study_hours": round(study, 1),
        "attendance_rate": round(attendance, 1),
        "homework_rate": round(homework, 1),
        "midterm_score": round(midterm, 1),
        "final_score": round(final, 1),
        "fail": 1 if final < 60 else 0,
    })

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "data", "students.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

fails = sum(r["fail"] for r in rows)
avg = sum(r["final_score"] for r in rows) / len(rows)
print("写入 %s" % os.path.normpath(out))
print("样本数 %d，挂科 %d 人（%.1f%%），期末均分 %.1f" % (N, fails, 100.0 * fails / N, avg))
