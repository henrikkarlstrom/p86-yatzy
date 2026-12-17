// P86 Yatzy in the browser: runs the engine (engine.wasm) in Web Workers and does what the Python
// server used to do. Used by index.html (window.P86) and engine-worker.js (P86Data).
"use strict";

const P86Data = {
  // download with progress: onProgress(bytesSoFar, totalBytes)
  async fetchWithProgress(url, onProgress) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Kunne ikke laste ned ${url} (${r.status}).`);
    const total = Number(r.headers.get("Content-Length")) || 0;
    if (!r.body || !r.body.getReader) { const b = await r.arrayBuffer(); if (onProgress) onProgress(b.byteLength, b.byteLength); return b; }
    const reader = r.body.getReader(), chunks = [];
    let got = 0;
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      if (onProgress) onProgress(got, total);
    }
    const out = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out.buffer;
  },
  // gunzip with the browser's own decompressor; data that is not gzip is returned as it is
  async gunzip(buf) {
    const u = new Uint8Array(buf);
    if (!(u[0] === 0x1f && u[1] === 0x8b)) return buf;
    const stream = new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"));
    return await new Response(stream).arrayBuffer();
  },
};
self.P86Data = P86Data;

if (typeof window !== "undefined") {

  // Stand-in for a Web Worker that sends engine calls to tools/preview.py (native engine), for testing
  // the page before engine.wasm exists: open the page with ?native
  class BridgeWorker {
    constructor() { this.onmessage = null; }
    postMessage(msg) {
      const body = {type: msg.type, args: msg.args, scoring: msg.scoring};
      fetch("__engine", {method: "POST", body: JSON.stringify(body)}).then(r => r.text())
        .then(t => this.onmessage({data: {id: msg.id, result: t}}))
        .catch(e => this.onmessage({data: {id: msg.id, result: JSON.stringify({error: String(e)})}}));
    }
    terminate() {}
  }

  const CHUNK_GAMES = 50, CHUNK_MATCHES = 20;

  class P86Backend {
    constructor() {
      this.native = new URLSearchParams(location.search).has("native");
      this.cfg = null; this.workers = []; this.files = {}; this.nextId = 1;
      this.queue = Promise.resolve(); this.cancelled = false; this.onStatus = () => {};
      this.memo = new Map();
    }
    status(text) { this.statusText = text; this.onStatus(text); }

    async init() {
      if (this.ready) return this.ready;
      this.ready = (async () => {
        this.cfg = await (await fetch("data/config.json", {cache: "no-cache"})).json();
        const cores = navigator.hardwareConcurrency || 2;
        let n = Math.max(1, Math.min(this.cfg.max_workers || 4, Math.floor(cores / 2)));
        if (navigator.deviceMemory && navigator.deviceMemory <= 4) n = 1;   // phones and small laptops
        if (this.native) n = 2;
        this.status("Laster spillmotoren …");
        if (!this.native) {
          const probe = await fetch("engine.wasm", {method: "HEAD"}).catch(() => null);
          if (!probe || !probe.ok) throw new Error("Spillmotoren mangler (engine.wasm). Kjør GitHub-arbeidsflyten som bygger den.");
        }
        const model = await (await fetch("data/model.bin")).arrayBuffer();
        const spread = this.cfg.spread ? await (await fetch("data/spread.bin")).arrayBuffer() : null;
        for (let i = 0; i < n; i++) {
          const w = this.native ? new BridgeWorker() : new Worker("engine-worker.js");
          const slot = {w, pending: new Map(), loaded: null};
          w.onmessage = (e) => { const p = slot.pending.get(e.data.id); if (p) { slot.pending.delete(e.data.id); p(e.data.result); } };
          this.workers.push(slot);
        }
        await Promise.all(this.workers.map(s => this.rpc(s, {type: "init", model, spread})));
        this.status("Spillmotoren er klar");
      })();
      return this.ready;
    }
    rpc(slot, msg) {
      const id = this.nextId++;
      return new Promise(resolve => {
        slot.pending.set(id, (text) => {
          let r; try { r = JSON.parse(text); } catch (e) { r = {error: "Ugyldig svar fra spillmotoren: " + String(text).slice(0, 200)}; }
          resolve(r);
        });
        slot.w.postMessage({...msg, id});
      });
    }
    scoring(id) {
      const sc = this.cfg.scorings.find(s => s.id === (id || this.cfg.scorings[0].id));
      if (!sc) throw new Error(`Ukjent skåring (${id}).`);
      return sc;
    }
    baseArgs(sc) {
      const a = ["--tables", `/data/${sc.id}`, "--bonus", String(sc.bonus), "--maxi", String(sc.maxi),
                 "--model", "/data/model.bin", "--default_trust", String(this.cfg.trust)];
      return this.cfg.spread ? a.concat(["--spread", "/data/spread.bin"]) : a;
    }
    // make sure every worker has this scoring's tables loaded (downloads them the first time)
    async ensureScoring(sc) {
      if (this.workers.every(s => s.loaded === sc.id)) return;
      if (!this.files[sc.id]) {
        const total = sc.bytes || 0, got = {};
        const show = () => {
          const mb = Object.values(got).reduce((a, b) => a + b, 0) / 1e6;
          const downloaded = mb.toLocaleString("nb-NO", {maximumFractionDigits: 1});
          this.status(`Laster ned tabeller for «${sc.label}» (${downloaded}${total ? ` av ${Math.round(total / 1e6)}` : ""} MB)`);
        };
        const [free, col6] = await Promise.all(["free", "col6"].map(name =>
          P86Data.fetchWithProgress(`data/${sc.id}/${name}.p86t.gz`, (b) => { got[name] = b; show(); })));
        if (this.native) {   // check the download and decompression code; the preview server reads its own copy
          const size = (await P86Data.gunzip(free)).byteLength;
          if (size < 1e6) throw new Error("Kunne ikke pakke ut tabellene.");
        }
        this.files[sc.id] = {free, col6};
      }
      this.status(`Klargjør tabellene for «${sc.label}» …`);
      const res = await Promise.all(this.workers.map(s => s.loaded === sc.id ? {ok: true} :
        this.rpc(s, {type: "load", scoring: sc.id, files: this.files[sc.id], args: this.baseArgs(sc)})
          .then(r => { if (!r.error) s.loaded = sc.id; return r; })));
      const bad = res.find(r => r.error);
      if (bad) throw new Error(bad.error);
      this.status(`Spillmotoren er klar · ${sc.label}`);
    }
    // one job at a time (simulations, positions), so table loading never interleaves with calls
    job(fn) {
      const run = this.queue.then(async () => { await this.init(); return fn(); });
      this.queue = run.catch(() => {});
      return run;
    }
    cancel() { this.cancelled = true; }
    // run tasks [{args, n}] on all workers; onProgress(done, total)
    async chunks(tasks, onProgress) {
      const results = new Array(tasks.length), total = tasks.reduce((a, t) => a + t.n, 0);
      let next = 0, done = 0;
      const worker = async (slot) => {
        while (next < tasks.length && !this.cancelled) {
          const i = next++;
          const r = await this.rpc(slot, {type: "call", args: tasks[i].args});
          if (r.error) throw new Error(r.error);
          results[i] = r; done += tasks[i].n;
          if (onProgress) onProgress(done, total);
        }
      };
      await Promise.all(this.workers.map(worker));
      if (this.cancelled) throw new Error("Simuleringen ble avbrutt.");
      return results;
    }
    static split(n, size, make) {
      const t = [];
      for (let first = 0; first < n; first += size) t.push({n: Math.min(size, n - first), args: make(first, Math.min(size, n - first))});
      return t;
    }
    static mergeSim(parts) {
      const n = parts.reduce((a, p) => a + p.games, 0), w = p => p.games / n;
      const wavg = (k) => parts.reduce((a, p) => a + w(p) * p[k], 0);
      const warr = (k) => parts[0][k].map((_, i) => parts.reduce((a, p) => a + w(p) * p[k][i], 0));
      const r = {games: n, seed: parts[0].seed, totals: parts.flatMap(p => p.totals),
        col_raw: warr("col_raw"), col_bonus_rate: warr("col_bonus_rate"), cell_mean: warr("cell_mean"),
        col5_open_turn: wavg("col5_open_turn"), col5_maxi_rate: wavg("col5_maxi_rate"),
        col6_after_rethrow: wavg("col6_after_rethrow"), throws_per_turn: wavg("throws_per_turn")};
      if ("p_target" in parts[0]) { r.target = parts[0].target; r.p_target = wavg("p_target"); }
      return r;
    }
    static mergeMatch(parts) {
      const n = parts.reduce((a, p) => a + p.matches, 0);
      const players = parts[0].players.map((_, i) => {
        const ps = parts.map(p => p.players[i]), w = (k) => ps.reduce((a, p, j) => a + p[k] * parts[j].matches, 0) / n;
        const totals = ps.flatMap(p => p.totals), mean = totals.reduce((a, b) => a + b, 0) / totals.length;
        const sd = Math.sqrt(totals.reduce((a, t) => a + (t - mean) ** 2, 0) / Math.max(1, totals.length - 1));
        const wr = w("win_rate");
        return {win_rate: wr, win_se: Math.sqrt(wr * (1 - wr) / n), mean, sd, catchup_share: w("catchup_share"), cruise_share: w("cruise_share"), totals};
      });
      return {matches: n, players};
    }
    static summarize(d) {
      const t = [...d.totals].sort((a, b) => a - b), n = t.length, mean = t.reduce((a, b) => a + b, 0) / n;
      const sd = Math.sqrt(t.reduce((a, x) => a + (x - mean) ** 2, 0) / Math.max(1, n - 1)), q = p => t[Math.min(n - 1, Math.floor(p * n))];
      return {mean, sd, se: sd / Math.sqrt(n), p05: q(.05), p25: q(.25), p50: q(.5), p75: q(.75), p95: q(.95)};
    }
    strategyArgs(s, prefix = "--") {
      const out = [];
      for (const [k, v] of Object.entries(s || {})) {
        if (v === null || v === undefined || v === "") continue;
        out.push(prefix + k, String(typeof v === "boolean" ? Number(v) : v));
      }
      return out;
    }
    cached(key, compute) {   // results are kept for the session; default-player runs also in localStorage
      if (this.memo.has(key)) return this.memo.get(key);
      const p = compute(); this.memo.set(key, p); p.catch(() => this.memo.delete(key)); return p;
    }

    // ---------------------------------------------------------------- the API used by the page
    async info() {
      try { await this.init(); } catch (e) {
        return {problems: [String(e.message || e)], scorings: [], reports: (this.cfg || {}).reports || [], trust: 0.55, spread: false, default_games: 1000, model: "–"};
      }
      const c = this.cfg;
      return {model: c.model, trust: c.trust, spread: c.spread, reports: c.reports, default_games: c.default_games, default_matches: c.default_matches,
              limits: {games: c.max_games, matches: c.max_matches}, problems: [],
              scorings: c.scorings.map(s => ({id: s.id, label: s.label, bonus: s.bonus, maxi: s.maxi, available: true, mb: Math.round((s.bytes || 0) / 1e6)}))};
    }
    simulate(req, onProgress) {
      return this.job(async () => {
        this.cancelled = false;
        const sc = this.scoring(req.scoring), games = Number(req.games), seed = Number(req.seed || 4242);
        if (!(games >= 1 && games <= this.cfg.max_games)) throw new Error(`Antall spill må være mellom 1 og ${this.cfg.max_games}.`);
        await this.ensureScoring(sc);
        const base = ["simulate", ...this.baseArgs(sc), "--seed", String(seed)];
        const tasks = (extra) => P86Backend.split(games, CHUNK_GAMES, (first, n) => base.concat(["--games", String(n), "--first", String(first)], extra));
        const runArgs = this.strategyArgs(req.settings);
        const bkey = `p86-base|${this.cfg.model}|${this.cfg.trust}|${sc.id}|${games}|${seed}`;
        let baseRes = this.memo.get(bkey) || JSON.parse(localStorage.getItem(bkey) || "null");
        const todo = tasks(runArgs), btodo = baseRes ? [] : tasks([]);
        const all = await this.chunks(btodo.concat(todo), onProgress);
        if (!baseRes) {
          baseRes = P86Backend.mergeSim(all.slice(0, btodo.length));
          this.memo.set(bkey, baseRes);
          try { localStorage.setItem(bkey, JSON.stringify(baseRes)); } catch (e) { /* storage full */ }
        }
        const run = P86Backend.mergeSim(all.slice(btodo.length));
        const diff = run.totals.map((t, i) => t - baseRes.totals[i]);
        const md = diff.reduce((a, b) => a + b, 0) / diff.length;
        const sdd = Math.sqrt(diff.reduce((a, x) => a + (x - md) ** 2, 0) / Math.max(1, diff.length - 1));
        return {run, base: baseRes, run_summary: P86Backend.summarize(run), base_summary: P86Backend.summarize(baseRes),
                diff: md, diff_se: sdd / Math.sqrt(diff.length), games, seed};
      });
    }
    match(req, onProgress) {
      return this.job(async () => {
        this.cancelled = false;
        const sc = this.scoring(req.scoring), players = req.players || [], n = Number(req.matches), seed = Number(req.seed || 99);
        if (players.length < 2 || players.length > 6) throw new Error("En kamp må ha mellom 2 og 6 spillere.");
        if (!(n >= 1 && n <= this.cfg.max_matches)) throw new Error(`Antall kamper må være mellom 1 og ${this.cfg.max_matches}.`);
        await this.ensureScoring(sc);
        const pargs = players.flatMap((p, i) => this.strategyArgs(p, `--p${i + 1}.`));
        const base = ["match", ...this.baseArgs(sc), "--players", String(players.length), "--seed", String(seed)].concat(pargs);
        const parts = await this.chunks(P86Backend.split(n, CHUNK_MATCHES, (first, k) => base.concat(["--matches", String(k), "--first", String(first)])), onProgress);
        return P86Backend.mergeMatch(parts);
      });
    }
    position(req) {
      return this.job(async () => {
        const sc = this.scoring(); await this.ensureScoring(sc);
        const ranges = {early: [0, 39], middle: [40, 79], late: [80, 119], any: [0, 119]};
        const [t0, t1] = ranges[req.phase] || ranges.any;
        const seed = req.seed || Math.floor(Math.random() * 2 ** 31);
        const args = ["position", ...this.baseArgs(sc), "--seed", String(seed), "--turn-min", String(t0), "--turn-max", String(t1)];
        if (req.throw) args.push("--throw", String(req.throw));
        const r = await this.rpc(this.workers[0], {type: "call", args});
        r.seed = seed;
        return r;
      });
    }
    analyze(req) {
      return this.job(async () => {
        const sc = this.scoring(); await this.ensureScoring(sc);
        return this.rpc(this.workers[0], {type: "call", args: ["analyze", ...this.baseArgs(sc), "--card", req.card,
          "--dice", req.dice.map(d => String(Number(d))).join(","), "--throw", String(Number(req.throw)), "--allsix", req.allsix ? "1" : "0"]});
      });
    }
    // start downloading the default tables in the background
    preload() { return this.job(async () => this.ensureScoring(this.scoring())).catch(() => {}); }
  }
  window.P86 = new P86Backend();
}
