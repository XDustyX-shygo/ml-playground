/* ==========================================================================
   app.js —— 交互与可视化
   每个实验都是"实时算出来的"：改一个参数就重新训练、重新画，
   没有预先渲染好的图片，也没有写死的数字。
   ========================================================================== */
(function () {
  'use strict';

  if (/[?&](shot|static)/.test(location.search)) {
    document.documentElement.classList.add('no-anim');
    if (/[?&]shot/.test(location.search)) document.documentElement.classList.add('shot');
  }

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const D = window.DATASET;
  const R = window.RESULTS;
  const ROWS = D.rows;                       // [自习, 出勤, 作业, 期中, 期末, 挂科]

  const C = {
    ink: '#1b2a24', ink2: '#46564f', muted: '#7d8a83',
    line: '#e4dfd3', grid: '#eee9dd', accent: '#20695a', accent2: '#2f8a72',
    pass: '#2f7a68', fail: '#b23b2e', warn: '#b8622c',
  };
  const PALETTE = ['#20695a', '#b8622c', '#3b6ea5', '#8a5a9b', '#6d8a3a', '#a0522d'];
  // 二维散点图统一用 [出勤率, 期中成绩] 两个特征，避免每个实验解释坐标时口径不一
  const FEAT2 = ['出勤率', '期中成绩'];

  /* ---------------------------------------------------------------- 画布 */
  function setupCanvas(cv) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = cv.getBoundingClientRect();
    const W = Math.max(rect.width, 260);
    const H = Math.max(rect.height, 120);
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    return { ctx, W, H, dpr };
  }

  function niceTicks(a, b, count) {
    const span = b - a;
    const raw = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm >= 7 ? 10 : norm >= 3 ? 5 : norm >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(6));
    return out;
  }

  /* 把"数据坐标"包成"屏幕坐标"的小绘图器，主要是为了不让每个实验里
     都重复写一遍 4 个换算公式。 */
  function makePlot(cv, dom, opts) {
    opts = opts || {};
    const { ctx, W, H, dpr } = setupCanvas(cv);
    const pad = opts.pad || { l: 58, r: 22, t: 18, b: 44 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const X = v => pad.l + (v - dom[0]) / (dom[1] - dom[0]) * iw;
    const Y = v => pad.t + ih - (v - dom[2]) / (dom[3] - dom[2]) * ih;
    const iX = px => dom[0] + (px - pad.l) / iw * (dom[1] - dom[0]);
    const iY = py => dom[2] + (pad.t + ih - py) / ih * (dom[3] - dom[2]);

    ctx.fillStyle = '#fffdf9';
    ctx.fillRect(0, 0, W, H);

    // 网格
    const xt = opts.xTicks || niceTicks(dom[0], dom[1], 6);
    const yt = opts.yTicks || niceTicks(dom[2], dom[3], 5);
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    ctx.font = '11px ui-monospace, Consolas, monospace';
    ctx.fillStyle = C.muted;
    xt.forEach(v => {
      ctx.beginPath(); ctx.moveTo(X(v), pad.t); ctx.lineTo(X(v), pad.t + ih); ctx.stroke();
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText(opts.xFmt ? opts.xFmt(v) : v, X(v), pad.t + ih + 8);
    });
    yt.forEach(v => {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(pad.l + iw, Y(v)); ctx.stroke();
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(opts.yFmt ? opts.yFmt(v) : v, pad.l - 8, Y(v));
    });

    // 坐标轴标题
    ctx.fillStyle = C.ink2;
    ctx.font = '12px "Segoe UI", "Microsoft YaHei", sans-serif';
    if (opts.xLabel) {
      ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
      ctx.fillText(opts.xLabel, pad.l + iw, H - 6);
    }
    if (opts.yLabel) {
      ctx.save();
      ctx.translate(13, pad.t);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'right'; ctx.textBaseline = 'top';
      ctx.fillText(opts.yLabel, 0, 0);
      ctx.restore();
    }

    const p = { ctx, W, H, dpr, pad, iw, ih, dom, X, Y, iX, iY };
    p.clip = fn => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, iw, ih);
      ctx.clip();
      fn();
      ctx.restore();
    };
    p.dot = (x, y, o) => {
      o = o || {};
      ctx.beginPath();
      ctx.arc(X(x), Y(y), o.r || 3.2, 0, Math.PI * 2);
      if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); }
      if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.lw || 1.4; ctx.stroke(); }
    };
    p.seg = (x1, y1, x2, y2, o) => {
      o = o || {};
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash(o.dash || []);
      ctx.strokeStyle = o.color || C.ink;
      ctx.lineWidth = o.lw || 1;
      ctx.moveTo(X(x1), Y(y1));
      ctx.lineTo(X(x2), Y(y2));
      ctx.stroke();
      ctx.restore();
    };
    p.rectData = (x0, x1, y0, y1, o) => {
      o = o || {};
      const sx = X(Math.min(x0, x1)), sy = Y(Math.max(y0, y1));
      const w = Math.abs(X(x1) - X(x0)), h = Math.abs(Y(y1) - Y(y0));
      if (o.fill) { ctx.fillStyle = o.fill; ctx.fillRect(sx, sy, w, h); }
      if (o.stroke) {
        ctx.strokeStyle = o.stroke;
        ctx.lineWidth = o.lw || 1;
        ctx.strokeRect(sx, sy, w, h);
      }
    };
    p.label = (x, y, text, o) => {
      o = o || {};
      ctx.font = o.font || '12px "Segoe UI", "Microsoft YaHei", sans-serif';
      ctx.fillStyle = o.color || C.ink;
      ctx.textAlign = o.align || 'left';
      ctx.textBaseline = o.baseline || 'bottom';
      ctx.fillText(text, X(x), Y(y));
    };
    return p;
  }

  /* ------------------------------------------------------------- 数据切分 */
  const TRAIN = D.split.train.map(i => ROWS[i]);
  const TEST = D.split.test.map(i => ROWS[i]);

  /* ====================================================================== */
  /* ① 线性回归                                                             */
  /* ====================================================================== */
  const linState = { lr: 0.08, step: 30, playing: false, extra: [] };
  let linPlot = null;

  function linData() {
    const pairs = TRAIN.concat(linState.extra).map(r => [r[0], r[4]]);
    return pairs;
  }

  function linFit() {
    return ML.fitLinearGD(linData(), linState.lr, 120);
  }

  function drawLinear() {
    const cv = $('#cv-linear');
    if (!cv || !cv.offsetParent) return;
    const p = makePlot(cv, [0, 36, 30, 100], {
      xLabel: '每周自习时长（小时）', yLabel: '期末成绩（分）',
      xTicks: [0, 6, 12, 18, 24, 30, 36], yTicks: [30, 40, 50, 60, 70, 80, 90, 100],
    });
    linPlot = p;
    const fit = linFit();
    const predict = fit.snapshot(Math.min(linState.step, 120));

    // 画出"当前直线"在每个训练点上的残差（竖直虚线），直观展示误差
    p.clip(() => {
      const step = Math.min(linState.step, 120);
      if (step > 6) {
        TRAIN.slice(0, 60).forEach(r => {
          p.seg(r[0], r[4], r[0], predict(r[0]), { color: 'rgba(184,98,44,.18)', lw: 1 });
        });
      }
      // 测试点：空心
      TEST.forEach(r => p.dot(r[0], r[4], { r: 3.4, stroke: 'rgba(184,98,44,.85)', lw: 1.4 }));
      // 训练点：实心
      TRAIN.forEach(r => p.dot(r[0], r[4], { r: 2.9, fill: 'rgba(47,122,104,.72)' }));
      linState.extra.forEach(r => p.dot(r[0], r[4], { r: 4, fill: C.warn, stroke: '#fff', lw: 1.2 }));
      // 拟合直线
      p.seg(0.5, predict(0.5), 35.5, predict(35.5), { color: C.accent, lw: 2.4 });
      // 及格线
      p.seg(0, 60, 36, 60, { color: 'rgba(178,59,46,.35)', dash: [5, 5], lw: 1 });
    });
    p.label(35.2, 61.2, '及格线 60', { color: 'rgba(178,59,46,.75)', align: 'right', font: '11px ui-monospace, monospace' });

    // 指标
    const mse = pairsMSE(TRAIN.concat(linState.extra), predict);
    const r2 = r2Score(TEST, predict);
    $('#lin-mse').textContent = mse.toFixed(2);
    $('#lin-r2').textContent = r2.toFixed(3);
    const slope = (predict(20) - predict(10)) / 10;
    const base = predict(0);
    $('#lin-w').textContent = slope.toFixed(2);
    $('#lin-b').textContent = base.toFixed(1);
    $('#lin-step-out').textContent = linState.step;

    drawLossCurve(fit);
  }

  function pairsMSE(rows, predict) {
    return rows.reduce((s, r) => s + (predict(r[0]) - r[4]) ** 2, 0) / rows.length;
  }
  function r2Score(rows, predict) {
    const ys = rows.map(r => r[4]);
    const m = ML.mean(ys);
    const ssRes = rows.reduce((s, r) => s + (r[4] - predict(r[0])) ** 2, 0);
    const ssTot = ys.reduce((s, y) => s + (y - m) ** 2, 0);
    return ssTot ? 1 - ssRes / ssTot : 0;
  }

  function drawLossCurve(fit) {
    const cv = $('#cv-loss');
    if (!cv || !cv.offsetParent) return;
    const { ctx, W, H } = setupCanvas(cv);
    const losses = fit.losses.map(v => (Number.isFinite(v) ? Math.min(Math.max(v, 1e-7), 1e12) : 1e12));
    const lo = Math.log10(Math.min(...losses));
    const hi = Math.log10(Math.max(...losses));
    const pad = { l: 42, r: 14, t: 12, b: 22 };
    const X = i => pad.l + i / (losses.length - 1) * (W - pad.l - pad.r);
    const Y = v => pad.t + (1 - (Math.log10(v) - lo) / (hi - lo || 1)) * (H - pad.t - pad.b);

    ctx.strokeStyle = C.grid;
    ctx.strokeRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);
    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(hi.toFixed(1), pad.l - 5, pad.t + 5);
    ctx.fillText(lo.toFixed(1), pad.l - 5, H - pad.b - 5);
    ctx.textAlign = 'left';
    ctx.fillText('log₁₀(L)', 4, pad.t + 4);

    // 完整曲线（淡）
    ctx.beginPath();
    losses.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.strokeStyle = 'rgba(32,105,90,.25)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // 已走过的部分（实）
    const k = Math.min(linState.step, losses.length - 1);
    ctx.beginPath();
    for (let i = 0; i <= k; i++) (i ? ctx.lineTo(X(i), Y(losses[i])) : ctx.moveTo(X(i), Y(losses[i])));
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(X(k), Y(losses[k]), 3.4, 0, Math.PI * 2);
    ctx.fillStyle = C.warn;
    ctx.fill();
  }

  function initLinear() {
    const lr = $('#lin-lr'), st = $('#lin-step');
    const sync = el => {
      const pct = (el.value - el.min) / (el.max - el.min) * 100;
      el.style.setProperty('--fill', pct + '%');
    };
    lr.addEventListener('input', () => {
      linState.lr = +lr.value;
      $('#lin-lr-out').textContent = linState.lr.toFixed(2);
      sync(lr);
      drawLinear();
    });
    st.addEventListener('input', () => {
      linState.step = +st.value;
      sync(st);
      drawLinear();
    });
    $('#lin-reset').addEventListener('click', () => {
      linState.step = 0; st.value = 0; sync(st); drawLinear();
    });
    $('#lin-play').addEventListener('click', () => {
      if (linState.playing) return;
      linState.playing = true;
      linState.step = 0;
      const tick = () => {
        linState.step += 2;
        st.value = Math.min(linState.step, 120);
        sync(st);
        drawLinear();
        if (linState.step < 120) requestAnimationFrame(() => setTimeout(tick, 16));
        else linState.playing = false;
      };
      tick();
    });
    $('#cv-linear').addEventListener('click', e => {
      if (!linPlot) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const x = ML.clamp(linPlot.iX(e.clientX - rect.left), 1, 35);
      const y = ML.clamp(linPlot.iY(e.clientY - rect.top), 32, 99);
      // 手动加一个点，立刻能看到直线被这一点"拽"过去
      linState.extra.push([x, y, 0, 0, y, 0]);
      if (linState.extra.length > 6) linState.extra.shift();
      drawLinear();
    });
    sync(lr); sync(st);
    drawLinear();
  }

  /* ====================================================================== */
  /* ② 逻辑回归                                                             */
  /* ====================================================================== */
  const lgState = { lr: 0.4, epochs: 200, field: true, model: null, scaler: null };

  function xy2(rows) { return rows.map(r => [r[1], r[3]]); }   // 出勤率, 期中成绩

  function trainLogistic() {
    const scaler = new ML.Scaler().fit(xy2(TRAIN));
    const Xtr = scaler.transform(xy2(TRAIN));
    const ytr = TRAIN.map(r => r[5]);
    const model = ML.fitLogistic(Xtr, ytr, { lr: lgState.lr, epochs: lgState.epochs });
    lgState.model = model;
    lgState.scaler = scaler;
    return model;
  }

  function drawLogistic() {
    const cv = $('#cv-logistic');
    if (!cv || !cv.offsetParent) return;
    const model = lgState.model || trainLogistic();
    const scaler = lgState.scaler;
    const p = makePlot(cv, [40, 100, 10, 100], {
      xLabel: '出勤率（%）', yLabel: '期中成绩（分）',
      xTicks: [40, 50, 60, 70, 80, 90, 100], yTicks: [10, 25, 40, 55, 70, 85, 100],
    });

    // 概率场：把画布切成小格，每格算一次挂科概率，颜色越深越确信
    if (lgState.field) {
      p.clip(() => {
        const cell = 6;
        for (let sx = p.pad.l; sx < p.pad.l + p.iw; sx += cell) {
          for (let sy = p.pad.t; sy < p.pad.t + p.ih; sy += cell) {
            const x = p.iX(sx + cell / 2), y = p.iY(sy + cell / 2);
            const z = scaler.transform([[x, y]])[0];
            const pr = model.proba(z);
            if (pr > 0.5) {
              p.ctx.fillStyle = `rgba(178,59,46,${(pr - 0.5) * 0.62})`;
            } else {
              p.ctx.fillStyle = `rgba(47,122,104,${(0.5 - pr) * 0.34})`;
            }
            p.ctx.fillRect(sx, sy, cell + 0.5, cell + 0.5);
          }
        }
      });
    }

    // 决策边界：w0*z0 + w1*z1 + b = 0，解出 y(x)，是一条直线
    const [w0, w1] = model.w;
    if (Math.abs(w1) > 1e-6) {
      const pts = [];
      for (let x = 40; x <= 100; x += 1) {
        const z0 = (x - scaler.mu[0]) / scaler.sd[0];
        const z1 = -(model.b + w0 * z0) / w1;
        const y = z1 * scaler.sd[1] + scaler.mu[1];
        if (y > 5 && y < 105) pts.push([x, y]);
      }
      p.clip(() => {
        for (let i = 1; i < pts.length; i++) {
          p.seg(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1], { color: '#12241e', lw: 2.4 });
        }
      });
    }

    p.clip(() => {
      TEST.forEach(r => p.dot(r[1], r[3], { r: 3.2, stroke: r[5] ? C.fail : C.pass, lw: 1.5 }));
      TRAIN.forEach(r => p.dot(r[1], r[3], { r: 3, fill: r[5] ? 'rgba(178,59,46,.85)' : 'rgba(47,122,104,.85)' }));
    });

    // 指标
    const trPred = model.w ? xy2(TRAIN).map(x => (model.proba(scaler.transform([x])[0]) >= 0.5 ? 1 : 0)) : [];
    const tePred = xy2(TEST).map(x => (model.proba(scaler.transform([x])[0]) >= 0.5 ? 1 : 0));
    const trAcc = ML.accuracy(TRAIN.map(r => r[5]), trPred);
    const tePrf = ML.prf(TEST.map(r => r[5]), tePred);
    $('#lg-acc-tr').textContent = (trAcc * 100).toFixed(1) + '%';
    $('#lg-acc-te').textContent = (tePrf.accuracy * 100).toFixed(1) + '%';
    $('#lg-recall').textContent = (tePrf.recall * 100).toFixed(1) + '%';
    $('#lg-loss').textContent = model.losses[model.losses.length - 1].toFixed(3);

    // 权重条
    const names = ['出勤率', '期中成绩'];
    const maxW = Math.max(...model.w.map(Math.abs)) || 1;
    $('#lg-bars').innerHTML = model.w.map((w, i) =>
      `<div class="bar-row"><span>${names[i]}</span>
        <div class="bar"><i style="width:${Math.abs(w) / maxW * 100}%"></i></div>
        <span class="val">${w.toFixed(2)}</span></div>`).join('') +
      `<div class="bar-row"><span>偏置 b</span>
        <div class="bar"><i style="width:${Math.min(100, Math.abs(model.b) / maxW * 100)}%;background:#b8622c"></i></div>
        <span class="val">${model.b.toFixed(2)}</span></div>`;
  }

  function initLogistic() {
    const lr = $('#lg-lr'), ep = $('#lg-ep');
    const sync = el => el.style.setProperty('--fill', (el.value - el.min) / (el.max - el.min) * 100 + '%');
    lr.addEventListener('input', () => {
      lgState.lr = +lr.value;
      $('#lg-lr-out').textContent = lgState.lr.toFixed(2);
      sync(lr); trainLogistic(); drawLogistic();
    });
    ep.addEventListener('input', () => {
      lgState.epochs = +ep.value;
      $('#lg-ep-out').textContent = lgState.epochs;
      sync(ep); trainLogistic(); drawLogistic();
    });
    $('#lg-train').addEventListener('click', () => { trainLogistic(); drawLogistic(); });
    $('#lg-field').addEventListener('click', e => {
      lgState.field = !lgState.field;
      e.currentTarget.textContent = lgState.field ? '隐藏概率场' : '显示概率场';
      e.currentTarget.classList.toggle('on', !lgState.field);
      drawLogistic();
    });
    sync(lr); sync(ep);
    trainLogistic();
    drawLogistic();
  }

  /* ====================================================================== */
  /* ③ K 近邻                                                               */
  /* ====================================================================== */
  const knnState = { k: 15, query: null, bg: null, bgK: -1 };
  let knnPlot = null;

  function knnTrain() {
    return TRAIN.map((r, i) => ({ x: [r[1], r[3]], y: r[5], pt: r }));
  }

  function knnBg(p) {
    // 决策区域缓存：K 不变就不重算，否则拖滑块会卡
    if (knnState.bg && knnState.bgK === knnState.k) return knnState.bg;
    const bg = document.createElement('canvas');
    bg.width = p.W * p.dpr; bg.height = p.H * p.dpr;
    const bctx = bg.getContext('2d');
    bctx.setTransform(p.dpr, 0, 0, p.dpr, 0, 0);
    const train = knnTrain();
    const cell = 5;
    for (let sx = p.pad.l; sx < p.pad.l + p.iw; sx += cell) {
      for (let sy = p.pad.t; sy < p.pad.t + p.ih; sy += cell) {
        const x = [p.iX(sx + cell / 2), p.iY(sy + cell / 2)];
        const res = ML.knnPredict(train, x, knnState.k);
        bctx.fillStyle = res.label === 1 ? 'rgba(178,59,46,.15)' : 'rgba(47,122,104,.13)';
        bctx.fillRect(sx, sy, cell + 0.5, cell + 0.5);
      }
    }
    knnState.bg = bg; knnState.bgK = knnState.k;
    return bg;
  }

  function drawKNN() {
    const cv = $('#cv-knn');
    if (!cv || !cv.offsetParent) return;
    const p = makePlot(cv, [40, 100, 10, 100], {
      xLabel: '出勤率（%）', yLabel: '期中成绩（分）',
      xTicks: [40, 50, 60, 70, 80, 90, 100], yTicks: [10, 25, 40, 55, 70, 85, 100],
    });
    knnPlot = p;
    const bg = knnBg(p);
    p.ctx.drawImage(bg, 0, 0, p.W, p.H);

    const train = knnTrain();
    p.clip(() => {
      TEST.forEach(r => p.dot(r[1], r[3], { r: 3.2, stroke: r[5] ? C.fail : C.pass, lw: 1.5 }));
      TRAIN.forEach(r => p.dot(r[1], r[3], { r: 3, fill: r[5] ? 'rgba(178,59,46,.85)' : 'rgba(47,122,104,.85)' }));
      if (knnState.query) {
        const res = ML.knnPredict(train, knnState.query, knnState.k);
        res.neighbors.forEach(o => {
          p.seg(knnState.query[0], knnState.query[1], o.x[0], o.x[1],
            { color: o.y ? 'rgba(178,59,46,.45)' : 'rgba(47,122,104,.45)', lw: 1.2, dash: [3, 3] });
          p.dot(o.x[0], o.x[1], { r: 4.6, stroke: o.y ? C.fail : C.pass, lw: 1.8 });
        });
        const qx = knnState.query[0], qy = knnState.query[1];
        p.ctx.save();
        p.ctx.beginPath();
        p.ctx.arc(p.X(qx), p.Y(qy), 6, 0, Math.PI * 2);
        p.ctx.fillStyle = res.label ? C.fail : C.pass;
        p.ctx.fill();
        p.ctx.lineWidth = 2;
        p.ctx.strokeStyle = '#fff';
        p.ctx.stroke();
        p.ctx.restore();
        $('#knn-query').textContent = res.label ? '挂科' : '通过';
        $('#knn-query').style.color = res.label ? C.fail : C.pass;
        const votes = res.neighbors.filter(o => o.y === 1).length;
        $('#knn-votes').textContent = votes + ' / ' + knnState.k;
      } else {
        $('#knn-query').textContent = '未放置';
        $('#knn-query').style.color = C.ink;
        $('#knn-votes').textContent = '–';
      }
    });

    const pred = TEST.map(r => ML.knnPredict(train, [r[1], r[3]], knnState.k).label);
    $('#knn-acc').textContent = (ML.accuracy(TEST.map(r => r[5]), pred) * 100).toFixed(1) + '%';
    $('#knn-smooth').textContent = knnState.k <= 3 ? '锯齿状' : knnState.k <= 15 ? '折线状' : '平滑';
    $('#knn-k-out').textContent = knnState.k;

    drawKnnCurve(train);
  }

  let knnCurveCache = null;
  function drawKnnCurve(train) {
    const cv = $('#cv-knn-curve');
    if (!cv || !cv.offsetParent) return;
    if (!knnCurveCache) {
      knnCurveCache = [];
      for (let k = 1; k <= 41; k += 2) {
        const pred = TEST.map(r => ML.knnPredict(train, [r[1], r[3]], k).label);
        knnCurveCache.push({ k, acc: ML.accuracy(TEST.map(r => r[5]), pred) });
      }
    }
    const { ctx, W, H } = setupCanvas(cv);
    const pad = { l: 44, r: 14, t: 12, b: 26 };
    const min = 0.7, max = 1;
    const X = k => pad.l + (k - 1) / 40 * (W - pad.l - pad.r);
    const Y = a => pad.t + (1 - (a - min) / (max - min)) * (H - pad.t - pad.b);
    ctx.strokeStyle = C.grid;
    ctx.strokeRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);
    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    [0.7, 0.8, 0.9, 1].forEach(v => ctx.fillText(v.toFixed(1), pad.l - 5, Y(v)));

    ctx.beginPath();
    knnCurveCache.forEach((d, i) => (i ? ctx.lineTo(X(d.k), Y(d.acc)) : ctx.moveTo(X(d.k), Y(d.acc))));
    ctx.strokeStyle = 'rgba(32,105,90,.55)';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    const cur = knnCurveCache.find(d => d.k === knnState.k);
    if (cur) {
      ctx.beginPath();
      ctx.arc(X(cur.k), Y(cur.acc), 4, 0, Math.PI * 2);
      ctx.fillStyle = C.warn;
      ctx.fill();
      ctx.fillStyle = C.ink;
      ctx.textAlign = 'center';
      ctx.fillText('K=' + cur.k, X(cur.k), Y(cur.acc) - 12);
    }
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'center';
    ctx.fillText('K', W - pad.r + 2, H - 8);
  }

  function initKNN() {
    const k = $('#knn-k');
    k.style.setProperty('--fill', '35%');
    k.addEventListener('input', () => {
      knnState.k = +k.value;
      k.style.setProperty('--fill', (k.value - k.min) / (k.max - k.min) * 100 + '%');
      drawKNN();
    });
    $('#cv-knn').addEventListener('click', e => {
      if (!knnPlot) return;
      const rect = e.currentTarget.getBoundingClientRect();
      knnState.query = [
        ML.clamp(knnPlot.iX(e.clientX - rect.left), 40, 100),
        ML.clamp(knnPlot.iY(e.clientY - rect.top), 10, 100),
      ];
      drawKNN();
    });
    drawKNN();
  }

  /* ====================================================================== */
  /* ④ 决策树                                                               */
  /* ====================================================================== */
  const treeState = { depth: 3, tree: null };

  function drawTree() {
    const cv = $('#cv-tree');
    if (!cv || !cv.offsetParent) return;
    const p = makePlot(cv, [40, 100, 10, 100], {
      xLabel: '出勤率（%）', yLabel: '期中成绩（分）',
      xTicks: [40, 50, 60, 70, 80, 90, 100], yTicks: [10, 25, 40, 55, 70, 85, 100],
    });
    const X = xy2(TRAIN);
    const y = TRAIN.map(r => r[5]);
    const tree = ML.buildTree(X, y, { maxDepth: treeState.depth, minSamples: 12 });
    treeState.tree = tree;

    const leaves = [];
    let leafIdx = 0;
    // 递归时把"走过的条件"一起带下去，规则就不用再从几何位置上反推了
    const walk = (node, x0, x1, y0, y1, depth, conds) => {
      if (node.j === undefined) {
        // 同一类别的相邻叶子颜色一样会糊成一片，所以交替用两档透明度
        const alpha = node.value === 1 ? (leafIdx++ % 2 ? 0.15 : 0.22) : (leafIdx++ % 2 ? 0.10 : 0.17);
        p.rectData(x0, x1, y0, y1, {
          fill: node.value === 1 ? `rgba(178,59,46,${alpha})` : `rgba(47,122,104,${alpha})`,
          stroke: 'rgba(27,42,36,.22)', lw: 1,
        });
        leaves.push({ node, x0, x1, y0, y1, conds });
        return;
      }
      const nm = FEAT2[node.j];
      const t = node.thr;
      if (node.j === 0) {
        walk(node.left, x0, Math.min(t, x1), y0, y1, depth + 1, conds.concat([nm + ' ≤ ' + t.toFixed(0) + '%']));
        walk(node.right, Math.max(t, x0), x1, y0, y1, depth + 1, conds.concat([nm + ' > ' + t.toFixed(0) + '%']));
        p.seg(t, y0, t, y1, { color: 'rgba(27,42,36,.38)', lw: 1.2, dash: depth ? [4, 3] : [] });
        if (depth === 0) p.label(t, y1, ' 出勤 ' + t.toFixed(0) + '%', { color: C.ink2, font: '11px ui-monospace, monospace' });
      } else {
        walk(node.left, x0, x1, y0, Math.min(t, y1), depth + 1, conds.concat([nm + ' ≤ ' + t.toFixed(0)]));
        walk(node.right, x0, x1, Math.max(t, y0), y1, depth + 1, conds.concat([nm + ' > ' + t.toFixed(0)]));
        p.seg(x0, t, x1, t, { color: 'rgba(27,42,36,.38)', lw: 1.2, dash: depth ? [4, 3] : [] });
        if (depth === 0) p.label(x0 + 1, t - 1, '期中 ' + t.toFixed(0), { color: C.ink2, font: '11px ui-monospace, monospace' });
      }
    };

    p.clip(() => walk(tree, 40, 100, 10, 100, 0, []));
    p.clip(() => {
      TEST.forEach(r => p.dot(r[1], r[3], { r: 3.2, stroke: r[5] ? C.fail : C.pass, lw: 1.5 }));
      TRAIN.forEach(r => p.dot(r[1], r[3], { r: 2.8, fill: r[5] ? 'rgba(178,59,46,.8)' : 'rgba(47,122,104,.8)' }));
    });

    const trPred = X.map(x => ML.treePredict(tree, x));
    const tePred = xy2(TEST).map(x => ML.treePredict(tree, x));
    $('#tree-acc-tr').textContent = (ML.accuracy(y, trPred) * 100).toFixed(1) + '%';
    $('#tree-acc-te').textContent = (ML.accuracy(TEST.map(r => r[5]), tePred) * 100).toFixed(1) + '%';
    $('#tree-leaves').textContent = leaves.length;
    $('#tree-first').textContent = FEAT2[tree.j] || '—（已是叶子）';

    // 规则：按覆盖人数取前三片叶子
    const rules = leaves
      .filter(l => l.node.n >= 6)
      .sort((a, b) => b.node.n - a.node.n)
      .slice(0, 3);
    $('#tree-rules').innerHTML = rules.map((r, i) =>
      `<div style="margin-bottom:8px"><span style="color:#7d8a83">R${i + 1}.</span> ${r.conds.join(' 且 ')}
        <span style="color:${r.node.value ? C.fail : C.pass};font-weight:600">→ ${r.node.value ? '挂科' : '通过'}</span>
        <span style="color:#7d8a83">（${r.node.n} 人）</span></div>`).join('');
  }

  function initTree() {
    const d = $('#tree-d');
    d.style.setProperty('--fill', '40%');
    d.addEventListener('input', () => {
      treeState.depth = +d.value;
      $('#tree-d-out').textContent = treeState.depth;
      d.style.setProperty('--fill', (d.value - d.min) / (d.max - d.min) * 100 + '%');
      drawTree();
    });
    $('#tree-d-out').textContent = treeState.depth;
    drawTree();
  }

  /* ====================================================================== */
  /* ⑤ K-Means                                                              */
  /* ====================================================================== */
  const KM_RAW = ROWS.map(r => [r[1], r[0]]);        // [出勤率, 每周自习时长]
  // 两个特征量纲差一个数量级（42–100 对 1–34）。不做标准化的话，
  // 距离几乎完全由出勤率决定，"自习时长"这个维度等于白给。
  const KM_SCALER = new ML.Scaler().fit(KM_RAW);
  const KM_PTS = KM_SCALER.transform(KM_RAW);
  const kmToRaw = c => [c[0] * KM_SCALER.sd[0] + KM_SCALER.mu[0],
                        c[1] * KM_SCALER.sd[1] + KM_SCALER.mu[1]];

  const kmState = { k: 3, cents: [], labels: [], iter: 0, moved: Infinity, seedOffset: 1 };
  const AUTO_ITER = (() => {
    const m = /[?&]iter=(\d+)/.exec(location.search);
    return m ? +m[1] : 0;
  })();

  function kmInit() {
    // 第一次初始化直接用 Python 端算好的 k-means++ 质心，
    // 保证网页和报告是同一份结果；点"重新初始化"才会换一组随机起点
    if (kmState.seedOffset === 1 && R.kmInit && R.kmInit.length === kmState.k) {
      kmState.cents = R.kmInit.map(c => c.slice());
      kmState.iter = 0;
      kmState.moved = Infinity;
      kmAssign();
      return;
    }
    const rng = ML.mulberry32(11 + kmState.seedOffset * 97);
    kmState.cents = [];
    let guard = 0;
    while (kmState.cents.length < kmState.k && guard++ < 4000) {
      const cand = KM_PTS[Math.floor(rng() * KM_PTS.length)];
      if (kmState.cents.every(c => Math.hypot(c[0] - cand[0], c[1] - cand[1]) > 0.35)) {
        kmState.cents.push([cand[0], cand[1]]);
      }
    }
    kmState.iter = 0;
    kmState.moved = Infinity;
    kmAssign();
  }

  function kmAssign() {
    kmState.labels = KM_PTS.map(q => {
      let bi = 0, bd = Infinity;
      kmState.cents.forEach((c, i) => {
        const d = (q[0] - c[0]) ** 2 + (q[1] - c[1]) ** 2;
        if (d < bd) { bd = d; bi = i; }
      });
      return bi;
    });
  }

  function kmStep(silent) {
    kmAssign();
    const next = kmState.cents.map((c, i) => {
      const m = KM_PTS.filter((_, j) => kmState.labels[j] === i);
      if (!m.length) return c;
      return [ML.mean(m.map(q => q[0])), ML.mean(m.map(q => q[1]))];
    });
    kmState.moved = Math.max(...next.map((c, i) => Math.hypot(c[0] - kmState.cents[i][0], c[1] - kmState.cents[i][1])));
    kmState.cents = next;
    kmState.iter++;
    kmAssign();
    if (!silent) drawKMeans();
  }

  function drawKMeans() {
    const cv = $('#cv-kmeans');
    if (!cv || !cv.offsetParent) return;
    const p = makePlot(cv, [40, 100, 0, 36], {
      xLabel: '出勤率（%）', yLabel: '每周自习时长（小时）',
      xTicks: [40, 50, 60, 70, 80, 90, 100], yTicks: [0, 6, 12, 18, 24, 30, 36],
    });

    p.clip(() => {
      // 背景：每个小格按"最近的质心"上色，画出 Voronoi 划分
      const cell = 7;
      for (let sx = p.pad.l; sx < p.pad.l + p.iw; sx += cell) {
        for (let sy = p.pad.t; sy < p.pad.t + p.ih; sy += cell) {
          const raw = [p.iX(sx + cell / 2), p.iY(sy + cell / 2)];
          const z = KM_SCALER.transform([raw])[0];
          let bi = 0, bd = Infinity;
          kmState.cents.forEach((c, i) => {
            const d = (z[0] - c[0]) ** 2 + (z[1] - c[1]) ** 2;
            if (d < bd) { bd = d; bi = i; }
          });
          p.ctx.fillStyle = PALETTE[bi] + '14';
          p.ctx.fillRect(sx, sy, cell + 0.5, cell + 0.5);
        }
      }
      KM_RAW.forEach((q, i) => {
        p.ctx.beginPath();
        p.ctx.arc(p.X(q[0]), p.Y(q[1]), 3.1, 0, Math.PI * 2);
        p.ctx.fillStyle = PALETTE[kmState.labels[i]] + 'cc';
        p.ctx.fill();
      });
      // 质心画成菱形，位置换算回原始坐标
      kmState.cents.forEach((c, i) => {
        const rc = kmToRaw(c);
        const sx = p.X(rc[0]), sy = p.Y(rc[1]);
        p.ctx.save();
        p.ctx.translate(sx, sy);
        p.ctx.rotate(Math.PI / 4);
        p.ctx.fillStyle = PALETTE[i];
        p.ctx.fillRect(-6, -6, 12, 12);
        p.ctx.restore();
        p.ctx.beginPath();
        p.ctx.arc(sx, sy, 11, 0, Math.PI * 2);
        p.ctx.strokeStyle = PALETTE[i];
        p.ctx.lineWidth = 1.4;
        p.ctx.stroke();
      });
    });

    // SSE 在标准化空间里算，才和 Python 端肘部图的数对得上
    const sse = KM_PTS.reduce((s, q, i) => {
      const c = kmState.cents[kmState.labels[i]];
      return s + (q[0] - c[0]) ** 2 + (q[1] - c[1]) ** 2;
    }, 0);
    const sizes = kmState.cents.map((_, i) => kmState.labels.filter(l => l === i).length);
    $('#km-iter').textContent = kmState.iter;
    $('#km-sse').textContent = sse.toFixed(1);
    $('#km-size').textContent = Math.max(...sizes) + ' / ' + Math.min(...sizes);
    $('#km-move').textContent = kmState.moved === Infinity ? '初始' : kmState.moved < 0.02 ? '已收敛' : kmState.moved.toFixed(2);
    $('#km-k-out').textContent = kmState.k;

    $('#km-legend').innerHTML = kmState.cents.map((c, i) =>
      `<span><i style="background:${PALETTE[i]}"></i>簇 ${String.fromCharCode(65 + i)} · ${sizes[i]} 人</span>`).join('');
  }

  function initKMeans() {
    const k = $('#km-k');
    k.addEventListener('input', () => {
      kmState.k = +k.value;
      k.style.setProperty('--fill', (k.value - k.min) / (k.max - k.min) * 100 + '%');
      kmInit();
      drawKMeans();
    });
    $('#km-step').addEventListener('click', kmStep);
    $('#km-auto').addEventListener('click', () => {
      let n = 0;
      const tick = () => {
        kmStep();
        if (++n < 12 && kmState.moved > 0.02) setTimeout(tick, 260);
      };
      tick();
    });
    $('#km-reset').addEventListener('click', () => {
      kmState.seedOffset++;
      kmInit();
      drawKMeans();
    });
    k.style.setProperty('--fill', '25%');

    // 肘部图（数字来自 python/run.py kmeans，同样是标准化后的 SSE）
    const inn = R.kmeansInertia;
    const max = Math.max(...Object.values(inn));
    $('#km-elbow').innerHTML = Object.keys(inn).map(key =>
      `<div class="bar-row"><span>K = ${key}</span>
        <div class="bar"><i style="width:${inn[key] / max * 100}%;background:${key === '3' ? '#20695a' : '#8fb3a6'}"></i></div>
        <span class="val">${inn[key].toFixed(0)}</span></div>`).join('');

    kmInit();
    // 深链接参数 ?iter=N：直接从收敛状态开始看（截图和分享用）
    for (let i = 0; i < AUTO_ITER; i++) {
      kmStep(true);
      if (kmState.moved < 1e-4) break;   // 质心真的不再动了才算收敛
    }
    drawKMeans();
  }

  /* ====================================================================== */
  /* ⑥ 学业预警实验                                                         */
  /* ====================================================================== */
  const labState = { model: 'logistic', thr: 0.5 };

  const MODEL_META = {
    logistic: { name: '逻辑回归', preds: R.preds.logistic, proba: R.proba },
    knn: { name: 'K 近邻 (k=15)', preds: R.preds.knn },
    tree: { name: '决策树 (depth=4)', preds: R.preds.tree },
    nb: { name: '朴素贝叶斯', preds: R.preds.nb },
  };

  function drawLab() {
    const y = R.testY;

    // 对比表
    const rowsHtml = Object.keys(MODEL_META).map(key => {
      const meta = MODEL_META[key];
      const m = ML.prf(y, meta.preds);
      const best = key === 'logistic';
      return `<tr class="${best ? 'best' : ''}" data-model="${key}" style="cursor:pointer">
        <td>${meta.name}</td>
        <td class="num">${(m.accuracy * 100).toFixed(1)}%</td>
        <td class="num">${(m.precision * 100).toFixed(1)}%</td>
        <td class="num">${(m.recall * 100).toFixed(1)}%</td>
        <td class="num">${m.f1.toFixed(3)}</td></tr>`;
    }).join('');
    $('#lab-table').innerHTML =
      '<tr><th>模型</th><th>准确率</th><th>精确率</th><th>召回率</th><th>F1</th></tr>' + rowsHtml;
    $$('#lab-table tr[data-model]').forEach(tr => {
      tr.addEventListener('click', () => {
        labState.model = tr.dataset.model;
        drawLab();
      });
    });

    // 当前模型的预测与混淆矩阵
    const meta = MODEL_META[labState.model];
    let pred;
    if (labState.model === 'logistic') {
      pred = R.proba.map(p => (p >= labState.thr ? 1 : 0));
    } else {
      pred = meta.preds;
    }
    const m = ML.prf(y, pred);

    $('#lab-cm-sub').textContent = meta.name + (labState.model === 'logistic' ? ` · 阈值 ${labState.thr.toFixed(2)}` : ' · 阈值 0.5');
    $('#lab-confusion').innerHTML = `
      <div></div><div class="h">预测：通过</div><div class="h">预测：挂科</div>
      <div class="rlabel">实际：通过</div>
      <div class="cell tn"><b>${m.tn}</b><small>真阴性 TN</small></div>
      <div class="cell fp"><b>${m.fp}</b><small>误报 FP</small></div>
      <div class="rlabel">实际：挂科</div>
      <div class="cell fn"><b>${m.fn}</b><small>漏报 FN</small></div>
      <div class="cell tp"><b>${m.tp}</b><small>真阳性 TP</small></div>`;
    $('#lab-p').textContent = (m.precision * 100).toFixed(1) + '%';
    $('#lab-r').textContent = (m.recall * 100).toFixed(1) + '%';
    $('#lab-flag').textContent = pred.filter(v => v === 1).length;
    $('#lab-f1').textContent = m.f1.toFixed(3);

    const slider = $('#lab-t');
    const isLogit = labState.model === 'logistic';
    slider.disabled = !isLogit;
    slider.style.opacity = isLogit ? 1 : .4;
    $('#lab-t-out').textContent = isLogit ? labState.thr.toFixed(2) : '—';
    $('#lab-note').innerHTML = isLogit
      ? (m.fn > m.fp
        ? `当前阈值下漏报 <b>${m.fn}</b> 人、误报 <b>${m.fp}</b> 人。降低阈值能救回漏掉的人，代价是打扰几个本来能及格的学生。`
        : `当前阈值下误报 <b>${m.fp}</b> 人、漏报 <b>${m.fn}</b> 人。继续调高阈值，精确率会更好看，但漏报会开始增加。`)
      : `只有逻辑回归输出概率，阈值滑块对它才有意义。已切换为<b>${meta.name}</b>在 0.5 判定下的结果。`;

    drawProbaHist();
  }

  function drawProbaHist() {
    const cv = $('#cv-proba');
    if (!cv || !cv.offsetParent) return;
    const { ctx, W, H } = setupCanvas(cv);
    const y = R.testY, proba = R.proba;
    const pad = { l: 34, r: 14, t: 14, b: 30 };
    const bins = 20;
    const hPass = new Array(bins).fill(0), hFail = new Array(bins).fill(0);
    proba.forEach((p, i) => {
      const b = Math.min(bins - 1, Math.floor(p * bins));
      (y[i] ? hFail : hPass)[b]++;
    });
    const maxC = Math.max(...hPass, ...hFail) || 1;
    const bw = (W - pad.l - pad.r) / bins;
    const X = b => pad.l + b * bw;
    const Y = c => H - pad.b - c / maxC * (H - pad.t - pad.b);

    ctx.strokeStyle = C.grid;
    ctx.beginPath();
    ctx.moveTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b);
    ctx.stroke();

    for (let b = 0; b < bins; b++) {
      if (hPass[b]) {
        ctx.fillStyle = 'rgba(47,122,104,.55)';
        ctx.fillRect(X(b) + 1, Y(hPass[b]), bw - 2, H - pad.b - Y(hPass[b]));
      }
      if (hFail[b]) {
        ctx.fillStyle = 'rgba(178,59,46,.85)';
        const h = hFail[b] / maxC * (H - pad.t - pad.b);
        ctx.fillRect(X(b) + 1, H - pad.b - h, bw - 2, h);
      }
    }

    // 阈值线
    const tx = pad.l + labState.thr * (W - pad.l - pad.r);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(tx, pad.t); ctx.lineTo(tx, H - pad.b);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = C.ink;
    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('阈值 ' + labState.thr.toFixed(2), tx, pad.t + 8);

    ctx.fillStyle = C.muted;
    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      ctx.fillText(v.toFixed(2), pad.l + v * (W - pad.l - pad.r), H - pad.b + 14);
    });
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(maxC), pad.l - 6, pad.t + 4);
    ctx.fillText('0', pad.l - 6, H - pad.b - 2);
    ctx.save();
    ctx.translate(10, pad.t);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'left';
    ctx.fillText('人数', 0, 0);
    ctx.restore();
  }

  function initLab() {
    const t = $('#lab-t');
    t.addEventListener('input', () => {
      labState.thr = +t.value;
      t.style.setProperty('--fill', (t.value - t.min) / (t.max - t.min) * 100 + '%');
      drawLab();
    });
    t.style.setProperty('--fill', '50%');
    drawLab();
  }

  /* ====================================================================== */
  /* 标签页与重绘调度                                                       */
  /* ====================================================================== */
  const REDRAW = {
    linear: () => drawLinear(),
    logistic: () => { drawLogistic(); },
    knn: () => { knnState.bgK = -1; drawKNN(); },
    tree: () => drawTree(),
    kmeans: () => drawKMeans(),
    lab: () => drawLab(),
  };

  let current = 'overview';

  function activate(name) {
    current = name;
    $$('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.panel === name));
    $$('.panel').forEach(p => p.classList.toggle('active', p.id === 'panel-' + name));
    if (REDRAW[name]) { REDRAW[name](); requestAnimationFrame(() => REDRAW[name]()); }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (REDRAW[current]) REDRAW[current]();
    }, 120);
  });

  document.addEventListener('DOMContentLoaded', () => {
    $$('#tabs button').forEach(b => {
      b.addEventListener('click', () => {
        try {
          if (location.hash !== '#' + b.dataset.panel) history.replaceState(null, '', '#' + b.dataset.panel);
        } catch (err) { /* file:// 下个别浏览器不允许改 history，忽略即可 */ }
        activate(b.dataset.panel);
      });
    });
    initLinear();
    initLogistic();
    initKNN();
    initTree();
    initKMeans();
    initLab();

    const hash = (location.hash || '').replace('#', '');
    if (hash && $('#panel-' + hash)) activate(hash);
  });

  // 供截图脚本调用：按 hash 激活对应面板
  window.__activate = activate;
})();
