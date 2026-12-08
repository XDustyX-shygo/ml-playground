/* ==========================================================================
   core.js —— 网页端机器学习内核
   与 python/mlcore.py 一一对应：同一个公式，两种语言。
   这里不引用任何框架，所有模型都是几十行手写实现，
   目的是让"算法"这个东西从黑箱变回可以被读完的代码。
   ========================================================================== */
const ML = (function () {
  const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
  const std = a => {
    const m = mean(a);
    return Math.sqrt(mean(a.map(v => (v - m) * (v - m)))) || 1;
  };
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  /* 可复现的伪随机数：同样的 seed 永远得到同样的图，
     这样截图和报告里的数字才对得上。 */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /* 标准化：把每列变成均值 0、方差 1。
     梯度下降对量纲极其敏感，这是最容易被忽略、又最影响结果的一步。 */
  class Scaler {
    fit(X) {
      const d = X[0].length;
      this.mu = Array.from({ length: d }, (_, j) => mean(X.map(r => r[j])));
      this.sd = Array.from({ length: d }, (_, j) => std(X.map(r => r[j])));
      return this;
    }
    transform(X) {
      return X.map(r => r.map((v, j) => (v - this.mu[j]) / this.sd[j]));
    }
    fitTransform(X) { return this.fit(X).transform(X); }
  }

  /* ---------------------------------------------------------------- 线性回归
     最小化 MSE/2，梯度就是 (ŷ-y)·x。两步：算误差 → 沿反方向挪一小步。 */
  function fitLinearGD(pairs, lr = 0.08, steps = 40) {
    const xs = pairs.map(p => p[0]), ys = pairs.map(p => p[1]);
    const mx = mean(xs), sx = std(xs), my = mean(ys), sy = std(ys);
    const n = pairs.length;
    let w = 0, b = 0;
    const losses = [], snapshots = [];
    for (let s = 0; s <= steps; s++) {
      let gw = 0, gb = 0, loss = 0;
      for (const [x, y] of pairs) {
        const xn = (x - mx) / sx, yn = (y - my) / sy;
        const err = w * xn + b - yn;
        loss += err * err;
        gw += err * xn;
        gb += err;
      }
      loss /= 2 * n;
      losses.push(loss);
      snapshots.push({ w, b });
      w -= lr * (gw / n);
      b -= lr * (gb / n);
    }
    const at = k => {
      const s = snapshots[Math.min(k, snapshots.length - 1)];
      return x => (s.w * ((x - mx) / sx) + s.b) * sy + my;
    };
    return { predict: at(steps), snapshot: at, losses, steps: steps + 1 };
  }

  /* ---------------------------------------------------------------- 逻辑回归
     交叉熵损失对权重的梯度干净得可爱：(p - y)·x。
     这就是"误差反传"最初的样子。 */
  function fitLogistic(X, y, { lr = 0.3, epochs = 260, l2 = 0.01 } = {}) {
    const n = X.length, d = X[0].length;
    let w = new Array(d).fill(0), b = 0;
    const losses = [];
    for (let e = 0; e < epochs; e++) {
      const gw = new Array(d).fill(0);
      let gb = 0, loss = 0;
      for (let i = 0; i < n; i++) {
        const p = sigmoid(dot(w, X[i]) + b);
        const err = p - y[i];
        loss += -(y[i] * Math.log(clamp(p, 1e-9, 1 - 1e-9)) +
          (1 - y[i]) * Math.log(clamp(1 - p, 1e-9, 1)));
        gb += err;
        for (let j = 0; j < d; j++) gw[j] += err * X[i][j];
      }
      for (let j = 0; j < d; j++) w[j] -= lr * (gw[j] / n + l2 * w[j]);
      b -= lr * (gb / n);
      losses.push(loss / n);
    }
    return {
      w, b, losses,
      proba: x => sigmoid(dot(w, x) + b),
    };
  }

  /* ------------------------------------------------------------------- KNN
     不训练，只记住；预测时找最近的 K 个邻居按 1/距离 投票。 */
  function knnPredict(train, p, k) {
    const ds = train.map(t => ({
      d: Math.hypot(t.x[0] - p[0], t.x[1] - p[1]),
      y: t.y, pt: t,
    })).sort((a, b) => a.d - b.d);
    const near = ds.slice(0, k);
    const votes = {};
    near.forEach(o => { votes[o.y] = (votes[o.y] || 0) + 1 / (o.d + 1e-6); });
    const label = Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0];
    return { label: +label, neighbors: near, k };
  }

  /* ---------------------------------------------------------------- 决策树
     CART：遍历每个特征的每个候选阈值，挑"基尼不纯度下降最多"的那一刀。 */
  function gini(ys) {
    if (!ys.length) return 0;
    const p = mean(ys);
    return 1 - p * p - (1 - p) * (1 - p);
  }
  function buildTree(X, y, { maxDepth = 3, minSamples = 12 } = {}) {
    const build = (idx, depth) => {
      const ys = idx.map(i => y[i]);
      const node = { n: idx.length, gini: gini(ys), value: mean(ys) >= 0.5 ? 1 : 0 };
      if (depth >= maxDepth || idx.length < minSamples || node.gini < 1e-9) return node;

      let best = null;
      for (let j = 0; j < X[0].length; j++) {
        const vals = [...new Set(idx.map(i => X[i][j]))].sort((a, b) => a - b);
        // 逐个候选阈值扫过去。224 个样本、2 个特征，即使暴力搜也只有几十万次比较，
        // 这比你想象中便宜；一旦为了省时间抽样候选点，就可能选错分裂特征。
        for (let s = 0; s + 1 < vals.length; s++) {
          const thr = (vals[s] + vals[s + 1]) / 2;
          const L = [], R = [];
          idx.forEach(i => (X[i][j] <= thr ? L : R).push(i));
          if (!L.length || !R.length) continue;
          const gL = gini(L.map(i => y[i])), gR = gini(R.map(i => y[i]));
          const gain = node.gini - (L.length * gL + R.length * gR) / idx.length;
          if (!best || gain > best.gain) best = { gain, j, thr, L, R };
        }
      }
      if (!best || best.gain <= 1e-9) return node;
      node.j = best.j; node.thr = best.thr; node.gain = best.gain;
      node.left = build(best.L, depth + 1);
      node.right = build(best.R, depth + 1);
      return node;
    };
    return build(X.map((_, i) => i), 0);
  }
  const treePredict = (node, x) => {
    while (node.j !== undefined) node = x[node.j] <= node.thr ? node.left : node.right;
    return node.value;
  };

  /* -------------------------------------------------------------- K-Means
     两步循环：分配（谁离谁近）→ 更新（质心挪到簇中心）。
     目标函数 J 单调不增，所以一定收敛。 */
  function kmeans(points, k, { seed = 7, maxIter = 40 } = {}) {
    const rng = mulberry32(seed);
    // k-means++ 初始化：第一个质心随机，之后每个质心按"离已有质心越远越可能被选中"
    let cents = [points[Math.floor(rng() * points.length)].slice()];
    while (cents.length < k) {
      const d2 = points.map(p => Math.min(...cents.map(c => (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2)));
      const total = d2.reduce((a, b) => a + b, 0);
      if (total === 0) { cents.push(points[Math.floor(rng() * points.length)].slice()); continue; }
      let r = rng() * total, pick = 0;
      for (let i = 0; i < d2.length; i++) { r -= d2[i]; if (r <= 0) { pick = i; break; } }
      cents.push(points[pick].slice());
    }

    const history = [];
    let labels = [];
    for (let it = 0; it < maxIter; it++) {
      labels = points.map(p => {
        let bi = 0, bd = Infinity;
        cents.forEach((c, ci) => {
          const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
          if (d < bd) { bd = d; bi = ci; }
        });
        return bi;
      });
      const inertia = points.reduce((s, p, i) => s + (p[0] - cents[labels[i]][0]) ** 2 + (p[1] - cents[labels[i]][1]) ** 2, 0);
      history.push({ cents: cents.map(c => [...c]), labels: [...labels], inertia });

      const next = cents.map((c, ci) => {
        const m = points.filter((_, i) => labels[i] === ci);
        if (!m.length) return c.slice();
        return [mean(m.map(p => p[0])), mean(m.map(p => p[1]))];
      });
      const moved = Math.max(...next.map((c, i) => Math.hypot(c[0] - cents[i][0], c[1] - cents[i][1])));
      cents = next;
      if (moved < 1e-4) break;
    }
    return { cents, labels, history };
  }

  /* -------------------------------------------------------------- 评价指标 */
  const accuracy = (t, p) => t.filter((v, i) => v === p[i]).length / t.length;
  function confusion(t, p) {
    let tn = 0, fp = 0, fn = 0, tp = 0;
    t.forEach((v, i) => {
      if (v === 1 && p[i] === 1) tp++;
      else if (v === 0 && p[i] === 0) tn++;
      else if (v === 0 && p[i] === 1) fp++;
      else fn++;
    });
    return { tn, fp, fn, tp };
  }
  function prf(t, p) {
    const c = confusion(t, p);
    const precision = c.tp + c.fp ? c.tp / (c.tp + c.fp) : 0;
    const recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
    return { ...c, precision, recall, f1, accuracy: (c.tp + c.tn) / t.length };
  }

  return {
    mean, std, dot, sigmoid, clamp, mulberry32, gauss,
    Scaler, fitLinearGD, fitLogistic, knnPredict,
    buildTree, treePredict, kmeans, accuracy, confusion, prf, gini,
  };
})();
