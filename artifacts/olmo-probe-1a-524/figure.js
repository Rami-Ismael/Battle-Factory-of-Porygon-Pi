/* figure.js: chart builders shared by index.html and storyboard.html (inlined by build.py). Reads window.PROBE_DATA. */
const FIG = (() => {
  const D = window.PROBE_DATA;
  const MODEL = Object.fromEntries(D.models.map(m => [m.id, m]));
  const ORDER = D.models.map(m => m.id);
  const CORPUS = Object.fromEntries(D.corpora.map(c => [c.id, c]));
  const CK = D.checkpoints;
  const S2 = Object.fromEntries(D.stage2.map(r => [r.model, r]));
  const SUP = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};

  function themeName() {
    const t = document.documentElement.getAttribute("data-theme");
    if (t === "dark" || t === "light") return t;
    return matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  function colors() {
    const t = themeName();
    const css = getComputedStyle(document.documentElement);
    const g = n => css.getPropertyValue(n).trim();
    return {
      theme: t, ink: g("--ink"), ink2: g("--ink-2"), muted: g("--muted"), rule: g("--rule"), ruleStrong: g("--rule-strong"),
      paper: g("--paper"), surface: g("--surface"), accent: g("--accent"), o3: g("--o3"), invert: g("--invert-tint"),
      model: Object.fromEntries(D.models.map(m => [m.id, t === "dark" ? m.dark : m.light])),
      font: g("--sans") || "system-ui, sans-serif", mono: g("--mono") || "ui-monospace, monospace",
    };
  }

  const f3 = v => v.toFixed(3), f4 = v => v.toFixed(4);
  const signed = (v, d = 3) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
  function fmtTokens(b) { return b === 0 ? "0B" : `${b.toLocaleString("en-US", {maximumFractionDigits: 0})}B`; }
  function fmtFlops(f) {
    if (f === 0) return "0";
    const e = Math.floor(Math.log10(f)), m = f / 10 ** e;
    return `${m.toFixed(m < 9.95 ? 1 : 0)}×10${String(e).split("").map(ch => SUP[ch]).join("")}`;
  }
  function pow10(v) {
    const e = Math.round(Math.log10(v));
    return Math.abs(v - 10 ** e) / 10 ** e < 1e-6 ? e : null;
  }
  function val(c, corpus, metric) {
    const r = c.c[corpus];
    return metric === "ppl" ? {y: r.ppl, lo: r.plo, hi: r.phi} : {y: r.bpb, lo: r.lo, hi: r.hi};
  }
  const xOf = (c, xaxis) => xaxis === "compute" ? c.x_flops : c.x_tokens;
  const metricName = metric => metric === "ppl" ? "Perplexity (log scale)" : "Bits per byte";
  const fmtVal = (v, metric) => metric === "ppl" ? (v >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(2)) : f3(v);
  const fmtTick = v => v >= 1000 ? `${(v / 1000).toLocaleString("en-US")}k` : `${+v.toPrecision(3)}`;
  const revealedOf = (model, reveal) => CK.filter(c => c.model === model && c.i < reveal);
  const latest = (model, reveal) => { const r = revealedOf(model, reveal); return r.length ? r[r.length - 1] : null; };

  function symbolFor(c, compact) {
    if (c.kind === "anneal") return {symbol: "diamond", symbolSize: compact ? 9 : 11};
    if (c.kind === "final") return {symbol: "rect", symbolSize: compact ? 7 : 9};
    return {symbol: "circle", symbolSize: compact ? 5 : 7};
  }

  function xAxis(xaxis, zoom, k, opts = {}) {
    const anchor = xaxis === "compute" ? D.anchors.flops : D.anchors.tokens;
    const detailMin = xaxis === "compute" ? D.detail.flops_min : D.detail.tokens_min;
    const max = xaxis === "compute" ? 1e25 : 1e4;
    return {
      type: "log", logBase: 10, min: zoom === "detail" ? detailMin : anchor, max,
      name: opts.noName ? "" : (xaxis === "compute" ? "Training compute 6ND (FLOPs)" : "Cumulative training tokens"),
      nameLocation: "middle", nameGap: 30, nameTextStyle: {color: k.muted, fontSize: 12, fontFamily: k.font},
      axisLine: {lineStyle: {color: k.ruleStrong}}, axisTick: {lineStyle: {color: k.ruleStrong}},
      splitLine: {show: true, lineStyle: {color: k.rule, type: "dashed", opacity: 0.7}},
      minorTick: {show: false}, minorSplitLine: {show: false},
      axisLabel: {
        color: k.muted, fontSize: opts.compact ? 11 : 12, fontFamily: k.font, hideOverlap: true, showMinLabel: true,
        formatter: v => {
          if (Math.abs(v - anchor) / anchor < 1e-6) return xaxis === "compute" ? "0" : "0B";
          if (zoom === "detail" && Math.abs(v - detailMin) / detailMin < 1e-6) return xaxis === "compute" ? fmtFlops(v).replace("1.0×", "") : fmtTokens(v);
          const e = pow10(v);
          if (e === null) return "";
          if (xaxis === "compute") return `10${String(e).split("").map(ch => SUP[ch]).join("")}`;
          return fmtTokens(10 ** e);
        },
      },
    };
  }
  function yAxis(metric, zoom, k, opts = {}) {
    const ax = {
      type: metric === "ppl" ? "log" : "value", name: opts.noName ? "" : metricName(metric), nameLocation: "middle",
      nameGap: opts.compact ? 38 : 46, nameTextStyle: {color: k.muted, fontSize: 12, fontFamily: k.font},
      axisLine: {show: false}, axisTick: {show: false}, scale: true,
      splitLine: {lineStyle: {color: k.rule, opacity: 0.8}},
      axisLabel: {color: k.muted, fontSize: opts.compact ? 11 : 12, fontFamily: k.font,
                  formatter: v => metric === "ppl" ? (v >= 1000 ? `${(v / 1000).toLocaleString("en-US")}k` : `${+v.toPrecision(3)}`) : v.toFixed(2)},
    };
    if (zoom === "detail") {
      const [lo, hi] = metric === "ppl" ? D.detail.ppl : D.detail.bpb;
      Object.assign(ax, {min: lo, max: hi});
      if (metric !== "ppl") ax.interval = 0.1;
    } else if (metric !== "ppl") {
      Object.assign(ax, {min: 0, max: 7, interval: 1});
    } else {
      Object.assign(ax, {min: 1, max: 1e6});
    }
    return ax;
  }

  function tooltipHtml(idxs, corpus, metric, k) {
    const seen = new Set(), rows = [];
    for (const i of idxs) {
      const c = CK[i];
      for (const s of CK.filter(o => o.model === c.model && o.tokens === c.tokens)) if (!seen.has(s.i)) { seen.add(s.i); rows.push(s); }
    }
    rows.sort((a, b) => ORDER.indexOf(a.model) - ORDER.indexOf(b.model) || a.i - b.i);
    const r0 = rows[0];
    const head = r0 ? `<div style="font-weight:600;margin-bottom:4px">${CORPUS[corpus].name}</div>` : "";
    return head + rows.map(c => {
      const r = c.c[corpus];
      const stage = c.kind === "final" ? "final main" : c.kind === "anneal" ? "Stage 2 mid-anneal" : "Stage 1";
      return `<div style="display:flex;gap:8px;align-items:baseline;margin-top:4px">` +
        `<span style="width:9px;height:9px;border-radius:50%;background:${k.model[c.model]};flex:none;align-self:center"></span>` +
        `<div><b>${MODEL[c.model].name}</b> <span style="opacity:.75">${stage} · ${fmtTokens(c.tokens)} tokens · ${fmtFlops(c.flops)} FLOPs</span><br>` +
        `BPB <b>${f4(r.bpb)}</b> [${f4(r.lo)}, ${f4(r.hi)}] · PPL <b>${r.ppl.toFixed(2)}</b> [${r.plo.toFixed(2)}, ${r.phi.toFixed(2)}]<br>` +
        `<span style="opacity:.7;font-family:${k.mono};font-size:11px">${c.revision}</span></div></div>`;
    }).join("");
  }
  function tooltip(k, corpus, metric, trigger = "axis") {
    return {
      trigger, confine: true, backgroundColor: k.surface, borderColor: k.ruleStrong, borderWidth: 1, padding: [8, 10],
      textStyle: {color: k.ink, fontSize: 12, fontFamily: k.font}, extraCssText: "max-width:340px;white-space:normal;line-height:1.45",
      axisPointer: {type: "line", lineStyle: {color: k.muted, type: "dashed"}},
      formatter: ps => {
        const list = (Array.isArray(ps) ? ps : [ps]).filter(p => p.value && p.value[2] !== undefined && /^(s1|s2|gap)-/.test(p.seriesId));
        return list.length ? tooltipHtml(list.map(p => p.value[2]), corpus, metric, k) : "";
      },
    };
  }

  function label(k, text, position, extra = {}) {
    return Object.assign({show: true, formatter: text, position, color: k.ink, fontSize: 12, fontWeight: 600, fontFamily: k.font,
                          backgroundColor: k.paper, borderColor: k.accent, borderWidth: 1, borderRadius: 4, padding: [3, 6]}, extra);
  }

  /* Panel 1: every model's trajectory with 95% bootstrap ribbons, revealed up to snapshot `reveal`. */
  function trajectory(s) {
    const k = s.colors, compact = !!s.compact, series = [];
    for (const m of ORDER) {
      const pts = revealedOf(m, s.reveal), col = k.model[m];
      const s1 = pts.filter(c => c.kind === "stage1"), s2 = pts.filter(c => c.kind !== "stage1");
      const item = c => ({value: [xOf(c, s.xaxis), val(c, s.corpus, s.metric).y, c.i], ...symbolFor(c, compact),
                          itemStyle: {color: c.kind === "stage1" ? col : k.paper, borderColor: col, borderWidth: c.kind === "stage1" ? 0 : 2}});
      const path = [...s1, ...s2];
      if (s.ci) {
        series.push({id: `blo-${m}`, name: MODEL[m].name, type: "line", stack: `band-${m}`, silent: true, symbol: "none",
                     lineStyle: {opacity: 0}, data: path.map(c => [xOf(c, s.xaxis), val(c, s.corpus, s.metric).lo]), z: 1, tooltip: {show: false}});
        series.push({id: `bhi-${m}`, name: MODEL[m].name, type: "line", stack: `band-${m}`, silent: true, symbol: "none",
                     lineStyle: {opacity: 0}, areaStyle: {color: col, opacity: k.theme === "dark" ? 0.28 : 0.2},
                     data: path.map(c => { const v = val(c, s.corpus, s.metric); return [xOf(c, s.xaxis), v.hi - v.lo]; }), z: 1, tooltip: {show: false}});
      }
      const isO3 = m === "olmo3_7b", s2row = S2[m];
      const s1Series = {id: `s1-${m}`, name: MODEL[m].name, type: "line", data: s1.map(item), showAllSymbol: true,
                        lineStyle: {width: isO3 ? 3 : 2.2, color: col}, itemStyle: {color: col}, emphasis: {focus: "series"}, z: isO3 ? 5 : 3};
      const s2Path = s2.length ? [...(s1.length && s2row && s2row.stage1 !== null && s1[s1.length - 1].i === s2row.stage1 ? [s1[s1.length - 1]] : []), ...s2] : [];
      const s2Series = {id: `s2-${m}`, name: MODEL[m].name, type: "line", data: s2Path.map(item), showAllSymbol: true,
                        lineStyle: {width: isO3 ? 3 : 2.2, color: col, type: [6, 4]}, itemStyle: {color: col}, emphasis: {focus: "series"}, z: isO3 ? 6 : 4};
      if (s.annotate !== false) {
        const peak = CK[D.p2.peak], fin = CK[D.p2.o3];
        if (isO3 && peak.i < s.reveal) {
          const v = val(peak, s.corpus, s.metric).y;
          s1Series.markPoint = {symbol: "circle", symbolSize: 1, silent: true, animation: !s.static,
                                data: [{coord: [xOf(peak, s.xaxis), v], label: label(k, `Stage 1 peak ${fmtVal(v, s.metric)}`, "left", {distance: 12})}]};
        }
        if (isO3 && fin.i < s.reveal) {
          const a = val(peak, s.corpus, s.metric).y, b = val(fin, s.corpus, s.metric).y;
          const d = s.metric === "ppl" ? `${signed(b - a, 2)} PPL` : `${signed(b - a)}`;
          s2Series.markPoint = {symbol: "circle", symbolSize: 1, silent: true,
                                data: [{coord: [xOf(fin, s.xaxis), b], label: label(k, `Stage 2 ${d}`, compact ? "top" : "right", {distance: 10})}]};
        }
        const late = CK[D.late13.late], early = CK[D.late13.early];
        if (m === "olmo2_13b" && late.i < s.reveal && !compact && s.zoom === "detail" && !s.storyboard) {
          const v = val(late, s.corpus, s.metric).y;
          s1Series.markPoint = {symbol: "circle", symbolSize: 1, silent: true,
                                data: [{coord: [xOf(late, s.xaxis), v], label: label(k, `13B drops late: ${fmtVal(val(early, s.corpus, s.metric).y, s.metric)} at ${fmtTokens(early.tokens)}`, "top", {distance: 40, borderColor: col})}]};
        }
      }
      series.push(s1Series, s2Series);
    }
    if (s.annotate !== false && s.reveal >= D.milestones[5].reveal) {
      const ref = CK[D.p2.o2_32], v = val(ref, s.corpus, s.metric).y;
      series.push({id: "ref-32b", name: MODEL.olmo2_32b.name, type: "line", data: [], silent: true,
                   markLine: {silent: true, symbol: "none", animation: !s.static,
                              lineStyle: {color: k.model.olmo2_32b, type: "dotted", width: 1.5},
                              label: {formatter: `${compact ? "32B" : "OLMo 2 32B"} final ${fmtVal(v, s.metric)}`, position: "insideStartTop", color: k.model.olmo2_32b, fontSize: 11, fontWeight: 600, fontFamily: k.font},
                              data: [{yAxis: v}]}});
    }
    const option = {
      backgroundColor: "transparent", animation: !s.static,
      animationDuration: s.static ? 0 : 600, animationDurationUpdate: s.static ? 0 : s.duration || 700, animationEasingUpdate: "cubicInOut",
      textStyle: {fontFamily: k.font},
      grid: s.grid || {left: compact ? 50 : 64, right: compact ? 16 : 110, top: s.legend === false ? 16 : (compact ? 64 : 44), bottom: s.dataZoom ? 80 : 48},
      legend: s.legend === false ? undefined : {top: 0, left: compact ? 0 : "center", itemWidth: 14, itemHeight: 8, itemGap: compact ? 10 : 18,
               textStyle: {color: k.ink2, fontSize: compact ? 11 : 12, fontFamily: k.font}, data: D.models.map(m => ({name: m.name, icon: "roundRect", itemStyle: {color: k.model[m.id]}}))},
      tooltip: tooltip(k, s.corpus, s.metric),
      xAxis: xAxis(s.xaxis, s.zoom, k, {compact}), yAxis: yAxis(s.metric, s.zoom, k, {compact}),
      series,
    };
    if (s.zoom === "detail" && !s.storyboard) {
      const [lo, hi] = s.metric === "ppl" ? D.detail.ppl : D.detail.bpb, xmin = s.xaxis === "compute" ? D.detail.flops_min : D.detail.tokens_min;
      const shown = CK.filter(c => c.i < s.reveal).some(c => { const y = val(c, s.corpus, s.metric).y; return y >= lo && y <= hi && xOf(c, s.xaxis) >= xmin; });
      if (!shown) {
        const top = Math.min(...CK.filter(c => c.i < s.reveal).map(c => val(c, s.corpus, s.metric).y));
        option.graphic = [{type: "text", left: "center", top: "middle", silent: true, style: {
          text: `Every snapshot so far sits above this window (lowest ${fmtVal(top, s.metric)}).\nChoose Full trajectory to see step 0, or press Play.`,
          fill: k.muted, font: `500 ${compact ? 12 : 14}px ${k.font}`, align: "center", lineHeight: compact ? 18 : 22}}];
      } else option.graphic = [];
    }
    if (s.dataZoom) option.dataZoom = [
      {type: "inside", xAxisIndex: 0, filterMode: "none"},
      {type: "slider", xAxisIndex: 0, filterMode: "none", height: 18, bottom: 8, borderColor: k.rule, backgroundColor: "transparent",
       fillerColor: k.theme === "dark" ? "rgba(148,163,184,0.18)" : "rgba(71,85,105,0.12)", handleStyle: {color: k.surface, borderColor: k.muted},
       moveHandleStyle: {color: k.muted}, textStyle: {color: k.muted, fontSize: 11}, labelFormatter: () => "", dataBackground: {lineStyle: {color: k.ruleStrong}, areaStyle: {color: k.rule}}},
    ];
    return option;
  }

  /* Panel 2: the Regulation F EV minus Regulation M-B (or minus Tera-stripped) gap over training. */
  function gap(s) {
    const k = s.colors, compact = !!s.compact, key = s.gap === "tera" ? "gap_tera" : "gap_mb", series = [];
    for (const m of ORDER) {
      const pts = revealedOf(m, s.reveal), col = k.model[m], isO3 = m === "olmo3_7b";
      const item = c => ({value: [xOf(c, s.xaxis), c[key], c.i], ...symbolFor(c, compact),
                          itemStyle: {color: c.kind === "stage1" ? col : k.paper, borderColor: col, borderWidth: c.kind === "stage1" ? 0 : 2}});
      const ser = {id: `gap-${m}`, name: MODEL[m].name, type: "line", data: pts.map(item), showAllSymbol: true,
                   lineStyle: {width: isO3 ? 3 : 2, color: col, opacity: isO3 ? 1 : 0.85}, itemStyle: {color: col}, emphasis: {focus: "series"}, z: isO3 ? 5 : 3};
      if (isO3 && key === "gap_mb" && s.annotate !== false) {
        const inv = D.inverted.filter(i => i < s.reveal).map(i => CK[i]);
        if (inv.length) {
          const low = inv.reduce((a, b) => (b.gap_mb < a.gap_mb ? b : a));
          ser.markPoint = {symbol: "circle", symbolSize: 1, silent: true,
                           data: [{coord: [xOf(low, s.xaxis), low.gap_mb], label: label(k, `${signed(low.gap_mb)} at ${fmtTokens(low.tokens)}`, "left", {distance: 12})}]};
        }
      }
      series.push(ser);
    }
    series.push({id: "zero", type: "line", data: [], silent: true,
                 markLine: {silent: true, symbol: "none", lineStyle: {color: k.ink2, width: 1.2}, label: {show: false}, data: [{yAxis: 0}]},
                 markArea: {silent: true, itemStyle: {color: k.invert}, label: {show: !s.noAreaLabel, position: "insideBottomLeft", color: k.ink2, fontSize: 11, fontFamily: k.font,
                            formatter: key === "gap_mb" ? "Reg F EV easier than Reg M-B" : "Easier with Tera lines kept"},
                            data: [[{yAxis: -1}, {yAxis: 0}]]}});
    const vals = CK.filter(c => c.tokens > 0 || s.zoom !== "detail").filter(c => s.zoom !== "detail" || c.c.regf_ev.bpb <= D.detail.bpb[1]).map(c => c[key]);
    const lo = Math.min(...vals, 0), hi = Math.max(...vals, 0), pad = (hi - lo) * 0.12;
    return {
      backgroundColor: "transparent", animation: !s.static, animationDurationUpdate: s.static ? 0 : s.duration || 700, animationEasingUpdate: "cubicInOut",
      textStyle: {fontFamily: k.font},
      grid: s.grid || {left: compact ? 52 : 62, right: 18, top: s.legend === false ? 14 : (compact ? 58 : 40), bottom: 48},
      legend: s.legend === false ? undefined : {top: 0, itemWidth: 14, itemHeight: 8, itemGap: 12, textStyle: {color: k.ink2, fontSize: 11, fontFamily: k.font},
               data: D.models.map(m => ({name: m.name, icon: "roundRect", itemStyle: {color: k.model[m.id]}}))},
      tooltip: tooltip(k, s.gap === "tera" ? "regf_notera" : "regmb_control", "bpb"),
      xAxis: xAxis(s.xaxis, s.zoom, k, {compact, noName: s.noXName}),
      yAxis: {type: "value", min: +(lo - pad).toFixed(2), max: +(hi + pad).toFixed(2), name: s.noYName ? "" : (key === "gap_mb" ? "Reg F EV − Reg M-B (bits per byte)" : "Reg F EV − Tera-stripped (bits per byte)"),
              nameLocation: "middle", nameGap: compact ? 40 : 48, nameTextStyle: {color: k.muted, fontSize: 12, fontFamily: k.font},
              splitLine: {lineStyle: {color: k.rule, opacity: 0.8}}, axisLabel: {color: k.muted, fontSize: compact ? 11 : 12, fontFamily: k.font, formatter: v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2)}},
      series,
    };
  }

  /* Error-bar custom series: points [{x, lo, hi, color, dx}] on a category or value axis (vertical bars). */
  function errorBars(id, points, horizontal = false) {
    return {
      id, type: "custom", silent: true, z: 2, data: points.map(p => [p.x, p.lo, p.hi]),
      encode: horizontal ? {y: 0, x: [1, 2]} : {x: 0, y: [1, 2]},
      renderItem: (params, api) => {
        const p = points[params.dataIndex];
        const a = horizontal ? api.coord([api.value(1), api.value(0)]) : api.coord([api.value(0), api.value(1)]);
        const b = horizontal ? api.coord([api.value(2), api.value(0)]) : api.coord([api.value(0), api.value(2)]);
        const off = p.dx || 0, cap = 4;
        const style = {stroke: p.color, lineWidth: 1.6};
        const line = (x1, y1, x2, y2) => ({type: "line", shape: {x1, y1, x2, y2}, style});
        return {type: "group", children: horizontal
          ? [line(a[0], a[1] + off, b[0], b[1] + off), line(a[0], a[1] + off - cap, a[0], a[1] + off + cap), line(b[0], b[1] + off - cap, b[0], b[1] + off + cap)]
          : [line(a[0] + off, a[1], b[0] + off, b[1]), line(a[0] + off - cap, a[1], a[0] + off + cap, a[1]), line(b[0] + off - cap, b[1], b[0] + off + cap, b[1])]};
      },
    };
  }

  /* Panel 3: Stage 1 final -> mid-anneal -> final main for the selected corpus, with 95% intervals. */
  const STAGES = ["Stage 1 final", "Stage 2 mid-anneal", "Final main"];
  function slope(s) {
    const k = s.colors, compact = !!s.compact, series = [], bars = [];
    const models = ORDER.filter(m => S2[m]);
    models.forEach((m, mi) => {
      const r = S2[m], col = k.model[m], dx = (mi - (models.length - 1) / 2) * (compact ? 3 : 5);
      const pts = [r.stage1, r.anneal, r.final].map((i, xi) => i === null ? null : {i, xi});
      const data = pts.filter(Boolean).map(p => ({value: [p.xi, val(CK[p.i], s.corpus, s.metric).y, p.i]}));
      pts.forEach(p => { if (p) { const v = val(CK[p.i], s.corpus, s.metric); bars.push({x: p.xi, lo: v.lo, hi: v.hi, color: col, dx}); } });
      const ser = {id: `s2-slope-${m}`, name: MODEL[m].name, type: "line", data, connectNulls: true, symbol: m === "olmo2_32b" ? "rect" : "circle",
                   symbolSize: m === "olmo3_7b" ? 9 : 7, lineStyle: {width: m === "olmo3_7b" ? 3 : 2, color: col}, itemStyle: {color: col}, emphasis: {focus: "series"}, z: m === "olmo3_7b" ? 5 : 3};
      if (r.delta && s.annotate !== false && (m === "olmo3_7b" || (!compact && m === "olmo2_1b"))) {
        const a = val(CK[r.stage1], s.corpus, s.metric).y, b = val(CK[r.final], s.corpus, s.metric).y;
        const d = s.metric === "ppl" ? `${signed(b - a, 2)} PPL` : signed(b - a);
        ser.markPoint = {symbol: "circle", symbolSize: 1, silent: true, data: [{coord: [2, b], label: label(k, `${MODEL[m].name} ${d}`, "right", {distance: 10, borderColor: col, fontSize: 11})}]};
      }
      series.push(ser);
    });
    series.push(errorBars("slope-ci", bars));
    return {
      backgroundColor: "transparent", animation: !s.static, animationDurationUpdate: s.static ? 0 : 600, textStyle: {fontFamily: k.font},
      grid: s.grid || {left: compact ? 48 : 60, right: compact ? 112 : 112, top: s.legend === false ? 14 : (compact ? 60 : 44), bottom: 36},
      legend: s.legend === false ? undefined : {top: 0, itemWidth: 14, itemHeight: 8, itemGap: 12, textStyle: {color: k.ink2, fontSize: 11, fontFamily: k.font},
               data: models.map(m => ({name: MODEL[m].name, icon: "roundRect", itemStyle: {color: k.model[m]}}))},
      tooltip: {...tooltip(k, s.corpus, s.metric, "item"), formatter: p => p.value && p.value[2] !== undefined ? tooltipHtml([p.value[2]], s.corpus, s.metric, k) : ""},
      xAxis: {type: "category", data: compact ? ["Stage 1 end", "Mid-anneal", "Final"] : STAGES, boundaryGap: true,
              axisLine: {lineStyle: {color: k.ruleStrong}}, axisTick: {show: false}, axisLabel: {color: k.ink2, fontSize: compact ? 11 : 12, fontFamily: k.font, interval: 0}},
      yAxis: {type: s.metric === "ppl" ? "log" : "value", scale: true, name: s.noYName ? "" : metricName(s.metric), nameLocation: "middle", nameGap: compact ? 38 : 46,
              nameTextStyle: {color: k.muted, fontSize: 12, fontFamily: k.font}, splitLine: {lineStyle: {color: k.rule, opacity: 0.8}},
              axisLabel: {color: k.muted, fontSize: compact ? 11 : 12, fontFamily: k.font, formatter: v => s.metric === "ppl" ? `${+v.toPrecision(3)}` : v.toFixed(2)}},
      series,
    };
  }

  return {D, MODEL, ORDER, CORPUS, CK, S2, colors, themeName, trajectory, gap, slope, errorBars, val, xOf, latest, revealedOf,
          fmtTokens, fmtFlops, fmtVal, fmtTick, f3, f4, signed, symbolFor, tooltipHtml, tooltip, label, metricName};
})();
