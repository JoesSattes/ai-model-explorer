// How to serve a model with vLLM or vLLM-Omni: which stages it splits into, what crosses each edge between stages and
// how large it is, where each stage sits on the GPUs, and which stage everyone waits on.
// Size decides placement; loop count decides who waits.
// Shared by the website (app.js) and the Python package (run in QuickJS), so both give the same numbers.
// plan(I, shapes, cfg, opt) -> {pipeline, stages[], edges[], checks[], export}. Needs Plan (plan.js) and SERVE_REGISTRY.
// Every number carries a provenance tag: meas (measured from the weights), cfg (read from config.json), src (vLLM-Omni
// source, docs or a paper), user (your input), est (estimated by this tool).
const Serve = (() => {
  const R = typeof SERVE_REGISTRY !== "undefined" ? SERVE_REGISTRY : require("./serve_registry.js");
  const P = typeof Plan !== "undefined" ? Plan : require("./plan.js");
  const prod = s => s.reduce((a, b) => a * b, 1);
  const get = (o, path) => path.split(".").reduce((a, k) => a && typeof a === "object" ? a[k] : undefined, o);
  const num = v => Array.isArray(v) ? (v.length && v.every(x => typeof x === "number") ? Math.max(...v) : null) : typeof v === "number" && isFinite(v) ? v : null;   // per-layer lists (Hunyuan's top-k) → the largest
  const r2 = x => Math.round(x * 100) / 100;
  const GB = 1e9, MB = 1e6;
  const fmtB = b => b >= 1e12 ? (b / 1e12).toFixed(2) + " TB" : b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(1) + " MB" : b >= 1e3 ? (b / 1e3).toFixed(1) + " KB" : Math.round(b) + " B";
  const fmtP = p => p >= 1e9 ? (p / 1e9).toFixed(2) + "B" : p >= 1e6 ? (p / 1e6).toFixed(1) + "M" : String(Math.round(p));

  // GPU memory as sold (GB = 1e9 bytes; the usable amount is a little lower, so plans err on the safe side)
  const GPUS = {"H100-80GB": 80, "H200-141GB": 141, "B200-180GB": 180, "A100-80GB": 80, "A100-40GB": 40, "L40S-48GB": 48, "RTX-4090-24GB": 24, "RTX-5090-32GB": 32};
  const PREC = {bf16: 2, fp16: 2, fp8: 1, int4: 0.5};
  const DTYPE = {activations: 2, float32: 4, int64: 8};
  const DEF = {gpu: "H100-80GB", gpus: 2, nodes: 1, ctx: 8192, concurrency: 8, precision: "stored", util: 0.9, prompt: 1024, out: 256, steps: 50, pd: false};

  const tcfg = c => (c && (c.text_config || c.language_config || c.llm_config)) || c || {};
  const kOfE = c => {   // routed experts read per token, from config.json
    const E = num(c.num_experts) || num(c.n_routed_experts) || num(c.num_local_experts) || num(c.moe_num_experts);
    const k = num(c.num_experts_per_tok) || num(c.moe_topk) || num(c.moe_top_k) || num(c.num_selected_experts) || num(c.moe_k) || num(c.top_k);
    return E && k && k <= E ? {E, k} : null;
  };

  // ------------------------------------------------------------------ which pipeline
  function family(cfg) {
    if (!cfg) return null;
    const mt = cfg.model_type, ar = cfg.architectures || [];
    return R.FAMILIES.find(f => f.model_type.includes(mt) || ar.some(a => f.arch.includes(a))) || null;
  }
  const top = n => n.split(".")[0];

  // stages read off the weights when vLLM-Omni has no pipeline for the model
  function estimatedStages(I, shapes) {
    const groups = {};
    for (const c of I.comps || []) { const g = c.path ? top(c.path) : "(root)"; (groups[g] = groups[g] || []).push(c); }
    const keys = Object.keys(groups);
    const stageLike = keys.filter(g => groups[g].some(c => (c.stacks || []).length));
    if (stageLike.length < 2 || !stageLike.some(g => /talker|code2wav|token2wav|dit|vocoder|codec|speech_gen/i.test(g))) return null;
    // what each group does: a token loop (attention + an output head over a vocabulary), an encoder that runs once
    // over its input, or a non-autoregressive generator (codec, vocoder, DiT)
    const T = I.tensors || {}, kindOf = g => {
      const ids = new Set(groups[g].map(c => c.id)), ts = Object.values(T).filter(t => ids.has(t.comp));
      const kv = ts.some(t => t.kind === "attn"), head = ts.some(t => t.kind === "head" && t.role === "logits");
      const gen = /vocoder|code2wav|token2wav|codec|dac|wav|dit|vae|unet/i.test(g), cross = ts.some(t => t.kind === "cross");
      if (kv && !gen && (head || cross || /decoder|semantic|coarse|fine|language|lm|talker|thinker/i.test(g)) && !/encoder|tower|vision|visual/i.test(g)) return "AR";
      if (!gen && (/encoder|tower|vision|visual|audio/i.test(g) || groups[g].every(c => c.role === "encoder" || c.role === "adapter"))) return "encoder";
      return "generation"; };
    const kinds = {}; keys.forEach(g => kinds[g] = kindOf(g));
    // usual order of speech / omni pipelines when the weights show no edge: encoders, the main token loop, finer loops, units, codec
    const hint = g => { const w = ["encoder", "thinker", "semantic", "decoder", "talker", "coarse", "fine", "t2u", "code_predictor", "codec", "vocoder", "wav"]; const i = w.findIndex(x => g.toLowerCase().includes(x)); return i < 0 ? 5 : i; };
    const rank = g => (kinds[g] === "encoder" ? 0 : kinds[g] === "AR" ? 100 : 200) + hint(g);
    // data-flow order: follow edges between groups where the weights show them, else encoders → token loops → generators
    const order = keys.slice().sort((a, b) => {
      const ea = (I.edges || []).some(e => top(e.from) === a && top(e.to) === b), eb = (I.edges || []).some(e => top(e.from) === b && top(e.to) === a);
      return ea ? -1 : eb ? 1 : rank(a) - rank(b) || a.localeCompare(b); });
    // tensors outside every group (a root-level lm_head, a shared embedding) go to the largest token loop
    const size = g => groups[g].reduce((a, c) => a + (c.params || 0), 0), main = order.filter(g => kinds[g] === "AR").sort((a, b) => size(b) - size(a))[0] || order.slice().sort((a, b) => size(b) - size(a))[0];
    return order.map((g, i) => ({id: i, catchall: g === main, name: g, model_stage: g, engine: kinds[g], exec: kinds[g] === "AR" ? "llm_ar" : kinds[g] === "encoder" ? "encoder" : "llm_generation",
      weights: "^" + g.replace(/[.()]/g, "\\$&") + "(\\.|$)", output: kinds[g] === "AR" ? "tokens" : "output"}));
  }

  // ------------------------------------------------------------------ the plan
  function plan(I, shapes, cfg, opt = {}) {
    cfg = cfg || {};
    const o = Object.assign({}, DEF, opt), prov = {};
    for (const k of Object.keys(DEF)) prov[k] = opt[k] != null ? "user" : "user-default";
    const gpuMem = num(o.gpu_mem_gb) || GPUS[o.gpu] || 80, perNode = Math.max(1, Math.floor(o.gpus / Math.max(1, o.nodes)));
    // "stored": as the checkpoint stores its weights (FP8 DeepSeek-V3 reads 1 byte per weight, not 2)
    const storedBpp = I.totals && I.totals.params ? I.totals.bytes / I.totals.params : 2;
    const bpp = o.precision === "stored" ? storedBpp : PREC[o.precision] || 2, util = Math.min(1, Math.max(0.05, o.util));
    const budget = gpuMem * GB * util;
    let fam = family(cfg), kind = fam ? "registry" : null, stagesDef, edgesDef = [], presets = [];
    if (fam && fam.thinker_only_if && cfg[fam.thinker_only_if.cfg] === fam.thinker_only_if.equals) {
      stagesDef = fam.stages.slice(0, 1); kind = "registry-thinker-only";
    } else if (fam) { stagesDef = fam.stages; edgesDef = fam.edges; presets = fam.presets || []; }
    if (!stagesDef) { const est = estimatedStages(I, shapes); if (est) { stagesDef = est; kind = "estimated";
      edgesDef = est.slice(1).map(s => ({from: s.id - 1, to: s.id, kind: "hidden states", streamable: false, per: "token", vectors: 1, width: {stage: s.id - 1}, dtype: "activations",
        what: "the previous stage's output vectors (assumed: one per token)", source: null})); } }
    const diffusion = !stagesDef && (I.family === "diffusion" || (I.comps || []).some(c => /(^|\.)(vae|unet|transformer)(\.|$)/i.test(c.id || "")) && I.family !== "decoder");
    if (!stagesDef) {
      if (diffusion) { kind = "diffusion"; stagesDef = [{id: 0, name: "Diffusion", model_stage: "diffusion", engine: "generation", exec: "diffusion", weights: "", output: "image / video"}]; }
      else if (o.pd && I.family !== "encoder") { kind = "llm-pd";
        stagesDef = [{id: 0, name: "Prefill", model_stage: "prefill", engine: "AR", exec: "prefill", weights: "", all: true, output: "KV cache"},
                     {id: 1, name: "Decode", model_stage: "decode", engine: "AR", exec: "decode", weights: "", all: true, output: "text"}];
        edgesDef = [{from: 0, to: 1, kind: "KV blocks", streamable: false, per: "token", kv: 0, what: "the prompt's KV cache, handed to the decode instance",
          source: R.FACTS.pd_throughput.source}]; }
      else { kind = I.family === "encoder" ? "encoder" : "llm";
        stagesDef = [{id: 0, name: I.family === "encoder" ? "Encoder" : "LLM", model_stage: "llm", engine: I.family === "encoder" ? "encoder" : "AR", exec: "llm_ar", weights: "", output: "text"}]; }
    }

    // ---- weights per stage: every tensor goes to exactly one stage
    const rx = stagesDef.map(s => s.weights ? new RegExp(s.weights) : null), rest = stagesDef.findIndex(s => !s.weights || s.catchall);
    const st = stagesDef.map(s => ({def: s, params: 0, expert: 0, router: 0, comps: {}, inner: 0, tensors: 0}));
    let unassigned = 0, total = 0;
    const T = I.tensors || {};
    for (const n of Object.keys(shapes)) {
      const s = shapes[n]; if (!s) continue; const p = prod(s); total += p;
      let i = stagesDef.findIndex((d, k) => rx[k] && !d.all && rx[k].test(n)); if (i < 0) i = rest;
      const hits = stagesDef.filter(d => d.all).map(d => d.id);
      const targets = hits.length ? hits : i >= 0 ? [i] : [];
      if (!targets.length) { unassigned += p; continue; }
      for (const j of targets) { const x = st[j]; x.params += p; x.tensors++;
        const t = T[n]; if (t && t.role === "expert") x.expert += p;
        if (t && t.comp) x.comps[t.comp] = (x.comps[t.comp] || 0) + p;
        if (x.def.inner && new RegExp(x.def.inner.weights).test(n)) x.inner += p; }
    }
    const sumStages = st.filter(x => !x.def.all).reduce((a, x) => a + x.params, 0) + (st.some(x => x.def.all) ? st[0].params : 0);

    // ---- per-stage numbers
    const stages = st.map(x => {
      const d = x.def, sc = d.text_config ? get(cfg, d.text_config) || {} : d.hf_config ? tcfg(get(cfg, d.hf_config)) : stagesDef.length === 1 || d.all ? tcfg(cfg) : {};
      const pv = {};
      const ke = kOfE(sc);
      // looped models: the recurrent block runs k times per token on the same weights
      const scL = opt.loop_cache ? Object.assign({}, sc, {recurrent_kv_cache_mode: opt.loop_cache}) : sc, loopsOpt = num(opt.loops);
      const lp = d.engine === "AR" ? P.loopOf(scL, loopsOpt) : null;
      let loop = null;
      if (lp) { let recP = 0; for (const n of Object.keys(shapes)) { const m = n.match(/(?:layers?|blocks?|h)\.(\d+)\./); if (m && +m[1] >= lp.in && +m[1] < lp.in + lp.rec && (!x.comps || (T[n] && x.comps[T[n].comp]))) recP += prod(shapes[n]); }
        loop = {k: lp.k, in: lp.in, rec: lp.rec, out: lp.out, depth: lp.depth, cache: lp.mode, keys: lp.keys, rec_params: recP, k_from: loopsOpt ? "user" : "cfg",
          note: `${lp.in} input layers once, ${lp.rec} recurrent layers × ${lp.k}, ${lp.out} output layers once = depth ${lp.depth}; ${lp.mode === "last_loop" ? "one KV cache per recurrent layer, overwritten each loop" : "a KV cache per loop for each recurrent attention layer"}`}; }
      const active = ke ? x.params - x.expert + x.expert * ke.k / ke.E : x.params;
      pv.params = "meas"; pv.active = ke && x.expert ? "cfg" : "meas";
      const comp = pickLM(I, x, d);
      let kv = null;
      if (d.engine === "AR" && comp) {
        const mla = num(sc.kv_lora_rank) && num(sc.qk_rope_head_dim);
        if (mla) {
          const L = num(sc.num_hidden_layers) || comp.layers || 0;
          kv = {per_token: L * (sc.kv_lora_rank + sc.qk_rope_head_dim) * 2, layers: L, basis: "mla", prov: "cfg",
                note: `latent attention: ${L} layers × (kv_lora_rank ${sc.kv_lora_rank} + qk_rope_head_dim ${sc.qk_rope_head_dim}) × 2 bytes`, source: R.FACTS.mla.source};
        } else {
          let K = null; try { K = P.kvProfile(I, shapes, scL, 16, comp.id, loopsOpt); } catch (e) { K = null; }
          if (K) kv = {per_token: K.per_token, sliding_per_token: K.sliding_per_token, window: K.window, layers: K.cached, basis: "kv widths", prov: "meas",
                       note: `${K.cached} layers keep K and V` + (K.shared ? `, ${K.shared} share an earlier layer's` : "") + (K.sliding ? `, ${K.sliding} slide over ${K.window} tokens` : "") + "; bf16 cache"};
          else if (comp.role === "backbone" && I.hp && num(I.hp.kv_bytes_per_token_bf16)) kv = {per_token: I.hp.kv_bytes_per_token_bf16, layers: comp.layers, basis: "engine", prov: "meas", note: "bf16 cache"};
          else {   // projections all square (q, k, v alike) or fused: K and V of d each per self-attention layer, or config's kv heads × head_dim
            const blocks = new Set(Object.values(I.tensors || {}).filter(t => t.comp === comp.id && t.kind === "attn" && !/cross|encoder_attn/i.test(t.region || "")).map(t => t.stack + "#" + t.block));
            const kvw = num(sc.num_key_value_heads) && num(sc.head_dim) ? sc.num_key_value_heads * sc.head_dim : comp.d;
            kv = blocks.size && kvw ? {per_token: blocks.size * 2 * kvw * 2, layers: blocks.size, basis: "estimate", prov: "est",
                   note: `${blocks.size} self-attention layers × K and V of ${kvw} (${num(sc.num_key_value_heads) ? "kv heads × head_dim from config.json" : "full width: the projections do not show shared heads"}) × 2 bytes`}
              : {per_token: null, basis: "unknown", prov: "est", note: "cannot be computed: no attention layers found in this stage"};
          }
        }
      }
      return {id: d.id, name: d.name, model_stage: d.model_stage, engine: d.engine, exec: d.exec, output: d.output, lm: comp ? comp.id : null, loop,
        comps: Object.keys(x.comps).sort((a, b) => x.comps[b] - x.comps[a]), params: x.params, active_params: Math.round(active),
        active_basis: ke && x.expert ? `routed experts × ${ke.k}/${ke.E} (config.json)` : x.expert ? "all experts counted (no top-k in config.json)" : "dense",
        inner: d.inner ? {what: d.inner.what, params: x.inner, steps: Math.max(0, (num(get(cfg, d.inner.steps_cfg)) || 0) - (d.inner.minus || 0)), note: d.inner.note, note_th: d.inner.note_th || null, source: d.inner.source} : null,
        weight_bytes: x.params * bpp, kv, heads: num(sc.num_attention_heads), prov: pv, _cfg: sc};
    });

    // ---- workload: tokens per stage (user input or preset), context each AR stage holds
    const pid = opt.preset === undefined ? (presets[0] || {}).id : opt.preset;   // a pipeline with a cited workload opens on it
    const preset = presets.find(p => p.id === pid) || null;
    const tok = {}, off = new Set(preset && preset.off || []);
    stages.forEach(s => { const u = opt.tokens && opt.tokens[s.id] != null ? opt.tokens[s.id] : preset && preset.tokens[s.id] != null ? preset.tokens[s.id] : null;
      tok[s.id] = u != null ? u : s.engine === "AR" ? (kind === "llm-pd" && s.id === 0 ? 0 : o.out) : null;
      s.prov.tokens = u != null ? (opt.tokens && opt.tokens[s.id] != null ? "user" : "src") : "user-default"; });
    if (opt.off) opt.off.forEach(i => off.add(i));
    const up = id => edgesDef.find(e => e.to === id);
    stages.forEach(s => {
      s.off = off.has(s.id) || (up(s.id) && off.has(up(s.id).from));
      if (s.off) { s.tokens = 0; s.steps = 0; s.ctx_tokens = 0; return; }
      const e = up(s.id), src = e ? stages[e.from] : null;
      const inTok = !e ? o.prompt : (src.ctx_tokens || 0);
      if (s.engine === "AR") { s.tokens = tok[s.id]; s.steps = kind === "llm-pd" && s.id === 0 ? 1 : s.tokens; s.ctx_tokens = inTok + s.tokens; s.prov.steps = s.prov.tokens; }
      else if (s.engine === "encoder") { s.tokens = 0; s.steps = 1; s.ctx_tokens = inTok; }
      else {   // non-AR: forward passes. Code2Wav: one per chunk of frames when streaming, else one; DiT: denoising steps
        const frames = src ? src.tokens || 0 : 0, ch = e && e.chunk;
        s.frames = frames;
        s.steps = s.exec === "diffusion" ? (opt.tokens && opt.tokens[s.id] != null ? opt.tokens[s.id] : o.steps) : frames ? (stream(e) && ch ? Math.ceil(frames / ch.frames) : 1) : 1;
        s.prov.steps = s.exec === "diffusion" ? (opt.tokens && opt.tokens[s.id] != null ? "user" : "user-default") : ch && stream(e) ? "src" : "est";
        s.tokens = 0; s.ctx_tokens = 0; }
    });
    function stream(e) { if (!e || !e.streamable) return false; return o.stream != null ? !!o.stream : kind.startsWith("registry") ? !!(fam.reference ? fam.reference.async_chunk : true) : false; }

    // ---- memory, smallest tensor-parallel size, placement
    stages.forEach(s => {
      const kvTok = s.kv && s.kv.per_token != null ? s.kv.per_token : 0;
      const kvSlide = s.kv && s.kv.sliding_per_token ? s.kv.sliding_per_token * Math.min(o.ctx, s.kv.window || o.ctx) : 0;
      s.kv_total = s.engine === "AR" ? (kvTok * o.ctx + kvSlide) * o.concurrency : 0;
      s.mem_need = s.weight_bytes + s.kv_total;
      const cands = [1, 2, 4, 8, 16].filter(t => t <= perNode && (!s.heads || s.heads % t === 0 || s.engine !== "AR"));
      s.tp = cands.find(t => s.mem_need / t <= budget) || null; s.pp = 1;
      // too big for one node: a single vLLM engine can add pipeline-parallel stages across nodes (TP inside a node)
      if (!s.tp && /^(llm|encoder)$/.test(kind) && o.nodes > 1 && cands.length) { const tpN = Math.max(...cands), pp = Math.ceil(s.mem_need / (tpN * budget));
        if (pp <= o.nodes) { s.tp = tpN; s.pp = pp; } }
      s.tp_note = s.tp ? (s.pp > 1 ? `TP ${s.tp} × PP ${s.pp}: ${fmtB(s.mem_need)} needs ${s.pp} nodes of ${s.tp} GPUs` : s.tp === 1 ? "fits on one GPU" : `${s.tp} GPUs: ${fmtB(s.mem_need)} needs more than one GPU's ${fmtB(budget)}`) :
        `does not fit: ${fmtB(s.mem_need)} needs more than ${Math.max(...cands, 1)} GPU(s) of ${fmtB(budget)} on one node` + (/^(llm|encoder)$/.test(kind) ? ` (about ${Math.ceil(s.mem_need / (Math.max(...cands, 1) * budget))} such nodes with pipeline parallelism)` : "");
      s.prov.mem = "est";
    });
    // AR stages get their own GPUs while any are free; small non-AR stages share the GPU of the stage that feeds them
    const gpus = []; for (let n = 0; n < Math.max(1, o.nodes); n++) for (let g = 0; g < perNode; g++) gpus.push({node: n, idx: g, used: 0, stages: []});
    const place = (s, list) => { list.forEach(g => { g.used += s.mem_need / list.length; g.stages.push(s.id); }); s.place = {node: list[0].node, gpus: list.map(g => g.idx), shared: list.some(g => g.stages.length > 1)}; };
    const ordered = stages.filter(s => !s.off).slice().sort((a, b) => (a.engine === "AR" ? 0 : 1) - (b.engine === "AR" ? 0 : 1) || a.id - b.id);
    for (const s of ordered) {
      if (!s.tp) { s.place = null; continue; }
      if (s.pp > 1) { const ns = [...new Set(gpus.map(g => g.node))].slice(0, s.pp), list = gpus.filter(g => ns.includes(g.node) && !g.stages.length).slice(0, s.tp * s.pp);
        if (list.length === s.tp * s.pp) { list.forEach(g => { g.used += s.mem_need / list.length; g.stages.push(s.id); }); s.place = {node: list[0].node, nodes: ns, gpus: list.filter(g => g.node === list[0].node).map(g => g.idx), shared: false}; } else s.place = null;
        continue; }
      const free = n => gpus.filter(g => g.node === n && !g.stages.length);
      const e = up(s.id), feeder = e && stages[e.from].place;
      if (s.tp === 1 && s.engine !== "AR" && feeder && (opt.pin == null || opt.pin[s.id] == null || +opt.pin[s.id] === feeder.node)) { const g = gpus.find(x => x.node === feeder.node && x.idx === feeder.gpus[feeder.gpus.length - 1]);
        if (g && g.used + s.mem_need <= budget) { place(s, [g]); continue; } }
      let done = false;
      const pin = opt.pin && opt.pin[s.id] != null ? +opt.pin[s.id] : null;
      const nodes = pin != null ? [pin] : [...new Set(gpus.map(g => g.node))].sort((a, b) => feeder ? (a === feeder.node ? -1 : b === feeder.node ? 1 : a - b) : a - b);
      for (const n of nodes) { const f = free(n); if (f.length >= s.tp) { place(s, f.slice(0, s.tp)); done = true; break; } }
      if (done) continue;
      if (s.tp === 1) { const g = gpus.filter(x => x.used + s.mem_need <= budget && (pin == null || x.node === pin)).sort((a, b) => (feeder && a.node === feeder.node ? -1 : 0) - (feeder && b.node === feeder.node ? -1 : 0) || a.used - b.used)[0];
        if (g) { place(s, [g]); continue; } }
      s.place = null;
    }
    // gpu_memory_utilization per stage: your value when the stage has its GPUs to itself. On a shared GPU each smaller
    // stage gets its share rounded up to 0.05 (at least 0.1, as vLLM-Omni's Qwen3-Omni deploy gives Code2Wav), the largest the rest.
    stages.forEach(s => { if (s.place) s.place.shared = s.place.gpus.some(i => gpus.find(g => g.node === s.place.node && g.idx === i).stages.length > 1); });
    const share = s => Math.max(0.1, Math.ceil(s.mem_need / s.tp / (gpuMem * GB) / 0.05 - 1e-9) * 0.05);
    stages.forEach(s => { if (!s.place) return;
      if (!s.place.shared) { s.util = util; return; }
      const g = gpus.find(x => x.node === s.place.node && x.idx === s.place.gpus[0]), mates = g.stages.map(id => stages[id]);
      const lead = mates.slice().sort((a, b) => b.mem_need - a.mem_need)[0];
      s.util = s === lead ? Math.max(0.05, util - mates.filter(m => m !== lead).reduce((a, m) => a + share(m), 0)) : share(s);
      s.util = r2(s.util); });
    const sharedOver = gpus.filter(g => g.stages.length > 1 && (g.stages.reduce((a, id) => a + stages[id].util, 0) > util + 1e-9 || g.stages.some(id => stages[id].mem_need / stages[id].tp > stages[id].util * gpuMem * GB)));

    // ---- edges: what crosses, how big
    const edges = edgesDef.map(e => {
      const a = stages[e.from], b = stages[e.to], out = {from: e.from, to: e.to, kind: e.kind, per: e.per, what: e.what, source: e.source, streamable: !!e.streamable,
        stream_source: e.stream_source || null, inputs: {}, prov: {}};
      if (e.kv != null) {
        const kvTok = a.kv && a.kv.per_token;
        out.bytes_per_unit = kvTok; out.inputs.kv_per_token = kvTok; out.prov.bytes_per_unit = a.kv ? a.kv.prov : "est";
        out.units = kind === "llm-pd" ? o.prompt : o.prompt; out.inputs.prompt_tokens = o.prompt; out.prov.units = prov.prompt;
        out.formula = "KV per token × prompt tokens";
      } else {
        const wc = e.width.cfg ? num(get(cfg, e.width.cfg)) : null, ws = e.width.stage != null ? (stages[e.width.stage].lm && compD(I, stages[e.width.stage].lm) || compD(I, stages[e.width.stage].comps[0])) : null;
        const width = e.width.fixed || wc || ws;
        const db = DTYPE[e.dtype] || 2;
        out.inputs = {vectors: e.vectors, width, width_from: e.width.fixed ? "vLLM-Omni source" : wc ? e.width.cfg + " (config.json)" : "measured from the weights", dtype: e.dtype, dtype_bytes: db};
        out.bytes_per_unit = width ? e.vectors * width * db : null;
        out.prov.bytes_per_unit = "est";
        out.units = e.per === "frame" ? a.tokens || 0 : (a.ctx_tokens || 0);
        out.prov.units = e.per === "frame" ? a.prov.tokens : "est";
        out.inputs[e.per === "frame" ? "frames" : "tokens"] = out.units;
        out.formula = `${e.vectors} × ${width || "?"} × ${db} bytes (${e.dtype}) per ${e.per} × ${e.per === "frame" ? "frames from the Talker" : "tokens the producer holds (prompt + output)"}`;
      }
      out.bytes_per_request = out.bytes_per_unit != null ? out.bytes_per_unit * out.units : null;
      out.streaming = stream(e);
      if (e.chunk && out.streaming && out.bytes_per_request != null) {   // each chunk also carries the left context again
        out.resend = (e.chunk.frames + e.chunk.left_context) / e.chunk.frames; out.inputs.chunk_frames = e.chunk.frames; out.inputs.left_context_frames = e.chunk.left_context;
        out.bytes_per_request_streamed = out.bytes_per_request * out.resend; out.chunk_source = e.chunk.source; }
      const pa = a.place, pb = b.place;
      out.cross_node = !!(pa && pb && pa.node !== pb.node);
      const tr = out.cross_node ? R.TRANSPORT.cross_node : R.TRANSPORT.same_node;
      out.transport = {name: tr.name, note: tr.note, source: tr.source, same_gpu: !!(pa && pb && pa.node === pb.node && pa.gpus.some(g => pb.gpus.includes(g)))};
      if (a.off || b.off) { out.off = true; out.bytes_per_request = 0; }
      return out;
    });

    // ---- loops: weight share vs decode-step share, and a rough relative time per stage
    const live = stages.filter(s => !s.off);
    const pTot = live.reduce((a, s) => a + (s.engine === "AR" || stagesDef.length > 1 ? s.params : 0), 0) || 1, sTot = live.reduce((a, s) => a + (s.steps || 0), 0) || 1;
    live.forEach(s => {
      s.weight_share = s.params / (kind === "llm-pd" ? s.params * 2 : pTot); s.loop_share = (s.steps || 0) / sTot;
      // bytes read per request: each step reads the active weights once for the whole batch, plus this request's KV
      const W = (s.active_params + (s.loop ? s.loop.rec_params * (s.loop.k - 1) : 0)) * bpp, inner = s.inner ? s.inner.params * bpp * s.inner.steps : 0;
      const kvAvg = s.kv && s.kv.per_token ? s.kv.per_token * ((s.ctx_tokens || 0) - (s.tokens || 0) / 2) : 0;
      s.read_per_step = (W + inner) / Math.max(1, o.concurrency) + kvAvg;
      s.est = (s.steps || 0) * s.read_per_step; s.prov.est = "est";
    });
    const estMax = Math.max(...live.map(s => s.est || 0), 1e-9);
    live.forEach(s => s.est_rel = r2((s.est || 0) / estMax));
    const waiter = live.slice().sort((a, b) => (b.est || 0) - (a.est || 0))[0] || null;
    const biggest = live.slice().sort((a, b) => b.params - a.params)[0] || null;
    const mostLoops = live.slice().sort((a, b) => (b.steps || 0) - (a.steps || 0))[0] || null;

    // ---- checks: each says its rule and the numbers it used
    const checks = [];
    const add = (id, level, rule, inputs, en, th, source) => checks.push({id, level, rule, inputs, text: en, th, source: source || null});
    if (kind === "estimated") add("estimated", "warn", "model_type is not in the vLLM-Omni pipeline registry", {model_type: cfg.model_type || null},
      "Estimated from the weights, not a supported vLLM-Omni pipeline: the split follows the top-level weight names. vLLM-Omni cannot serve it as-is.",
      "ประมาณจาก weight ไม่ใช่ pipeline ที่ vLLM-Omni รองรับ: แบ่งตามชื่อชั้นบนสุดของ weight ใช้ vLLM-Omni เสิร์ฟตรงๆ ไม่ได้", R.OMNI.repo + "/blob/" + R.OMNI.version + "/vllm_omni/config/pipeline_registry.py");
    if (fam && fam.weights_note) add("weights_split", "info", "registry note", {}, fam.weights_note, "การแบ่ง checkpoint ของ BAGEL เป็นสอง stage อ่านจากชื่อ tensor ยังไม่ได้เทียบกับ manifest จริงของ BAGEL", fam.source);
    if (unassigned) add("unassigned", "warn", "every tensor belongs to one stage", {params: unassigned}, `${fmtP(unassigned)} weights match no stage of this pipeline.`, `weight ${fmtP(unassigned)} ไม่ตรงกับ stage ไหนเลย`);
    stages.filter(s => !s.off && !s.tp).forEach(s => add("no_fit", "warn", "weights + KV at your context and concurrency ≤ GPU memory × gpu_memory_utilization × TP, TP ≤ GPUs per node",
      {stage: s.name, need: s.mem_need, budget_per_gpu: budget, gpus_per_node: perNode}, `${s.name} ${s.tp_note}. Lower the context or concurrency, use a lower precision, or add GPUs.`,
      `${s.name} ใส่ไม่ลง: ต้องใช้ ${fmtB(s.mem_need)} เกินที่ GPU บน node เดียวรับได้ ลด context หรือ concurrency ลด precision หรือเพิ่ม GPU`));
    stages.filter(s => !s.off && s.tp && !s.place).forEach(s => add("no_gpu", "warn", "every stage needs its GPUs", {stage: s.name, tp: s.tp, gpus: o.gpus},
      `No GPU left for ${s.name} (needs ${s.tp}). Add GPUs or let small stages share.`, `ไม่มี GPU เหลือให้ ${s.name} (ต้องใช้ ${s.tp} ตัว) เพิ่ม GPU`));
    stages.filter(s => !s.off && s.tp === 1).forEach(s => add("tp1", "ok", "weights + KV ≤ one GPU's budget", {stage: s.name, need: s.mem_need, budget: budget},
      `${s.name} fits on one GPU (${fmtB(s.mem_need)} of ${fmtB(budget)}): tensor parallelism is not needed for it.`,
      `${s.name} ใส่ใน GPU ตัวเดียวได้ (${fmtB(s.mem_need)} จาก ${fmtB(budget)}) ไม่ต้องใช้ tensor parallel`));
    edges.filter(e => e.cross_node && !e.off).forEach(e => add("cross_node", "warn", "an edge between nodes moves its payload over the network every request",
      {edge: `${stages[e.from].name} → ${stages[e.to].name}`, bytes_per_request: e.bytes_per_request, concurrency: o.concurrency},
      `${stages[e.from].name} → ${stages[e.to].name} crosses nodes and moves ${fmtB(e.bytes_per_request || 0)} per request (${fmtB((e.bytes_per_request || 0) * o.concurrency)} for ${o.concurrency} requests in flight). Keep these two stages on one node, or use RDMA (MooncakeTransferEngineConnector).`,
      `${stages[e.from].name} → ${stages[e.to].name} ข้าม node ส่ง ${fmtB(e.bytes_per_request || 0)} ต่อ request วางสอง stage นี้ไว้ node เดียวกัน หรือใช้ RDMA (MooncakeTransferEngineConnector)`, R.TRANSPORT.cross_node.source));
    sharedOver.forEach(g => { const names = g.stages.map(id => stages[id].name).join(" + "), need = g.stages.reduce((a, id) => a + stages[id].mem_need / stages[id].tp, 0);
      add("shared_over", "warn", "stages on one GPU: weights + KV of all of them ≤ GPU memory × gpu_memory_utilization, each stage within its own share", {gpu: `node ${g.node} GPU ${g.idx}`, stages: names, need, budget},
        `${names} share node ${g.node} GPU ${g.idx} and need ${fmtB(need)} of ${fmtB(budget)}: too tight once each gets its own gpu_memory_utilization. Give them separate GPUs, or lower the context or concurrency.`,
        `${names} ใช้ GPU ${g.idx} (node ${g.node}) ร่วมกัน ต้องใช้ ${fmtB(need)} จาก ${fmtB(budget)} แน่นเกินเมื่อแบ่ง gpu_memory_utilization ให้แต่ละ stage แยก GPU หรือลด context/concurrency`); });
    const arLive = live.filter(s => s.engine === "AR");
    if (stagesDef.length > 1 && kind !== "llm-pd" && mostLoops && biggest && mostLoops !== biggest && (mostLoops.steps || 0) >= 2 * Math.max(1, biggest.steps || 0)) {
      const n = (mostLoops.steps / Math.max(1, biggest.steps)).toFixed(1);
      add("who_waits", "warn", "flag a stage that runs at least 2× the decode steps of the largest stage (rule of thumb of this tool)",
        {stage: mostLoops.name, steps: mostLoops.steps, weight_share: r2(mostLoops.weight_share), largest: biggest.name, largest_steps: biggest.steps},
        `${mostLoops.name} holds ${(mostLoops.weight_share * 100).toFixed(0)}% of the weights but runs ${n}× the decode steps of ${biggest.name}: everyone waits on it. Give it replicas (num_replicas) before adding GPUs elsewhere. Size decides placement; loop count decides who waits.` +
        (fam && fam.key === "qwen3_omni_moe" ? " vLLM-Omni's paper finds the same: the Talker accounts for most of Qwen3-Omni's latency." : "") +
        " Replicas are not free: in the vLLM-Omni technical report a third GPU helped at 8 concurrent requests (RTF 0.236 → 0.190) but hurt at 32 (0.630 → 0.732).",
        `${mostLoops.name} มี weight แค่ ${(mostLoops.weight_share * 100).toFixed(0)}% แต่ต้องวน decode ${n} เท่าของ ${biggest.name} ทุกคนรอมัน ให้เพิ่ม replica (num_replicas) ก่อนเพิ่ม GPU ที่อื่น ขนาดบอกว่าวางที่ไหน จำนวนรอบบอกว่าใครรอใคร` +
        " แต่ replica ไม่ฟรี: ในรายงาน vLLM-Omni เพิ่ม GPU ตัวที่สามช่วยที่ 8 request พร้อมกัน (RTF 0.236 → 0.190) แต่แย่ลงที่ 32 (0.630 → 0.732)",
        R.FACTS.replicas.source.url);
    }
    edges.filter(e => e.streamable && !e.streaming && !e.off).forEach(e => add("stream_off", "info", "the vLLM-Omni pipeline defines async_chunk for this edge, and it is off",
      {edge: `${stages[e.from].name} → ${stages[e.to].name}`}, `${stages[e.from].name} → ${stages[e.to].name} can stream: turn on async_chunk. ${R.FACTS.async_chunk.note} Note: ${R.FACTS.dynamo_async.note}`,
      `${stages[e.from].name} → ${stages[e.to].name} stream ได้ เปิด async_chunk (ลดเวลาถึงเสียงแรกจาก 6.5 วินาทีเหลือ 0.52 วินาทีบน Qwen3-Omni) แต่ Dynamo โหมด disaggregated ยังไม่รองรับ async_chunk`, R.FACTS.async_chunk.source));
    if (edges.some(e => e.streaming && !e.off && e.cross_node)) add("dynamo", "info", "Dynamo disaggregated mode + async_chunk", {nodes: o.nodes}, R.FACTS.dynamo_async.note + ` (Dynamo docs ${R.DYNAMO.version}; re-check before you deploy.)`,
      "Dynamo โหมด disaggregated ยังไม่รองรับ async_chunk=true (เอกสาร Dynamo v1.5.0 ตรวจอีกครั้งก่อน deploy)", R.FACTS.dynamo_async.source);
    if (kind === "llm-pd") add("pd", "info", "disaggregated prefill/decode", {concurrency: o.concurrency}, R.FACTS.pd_throughput.note + " Two instances also hold two copies of the weights. Use it to keep long prompts from stalling decode, not to serve more requests.",
      "แยก prefill/decode ไม่ได้เพิ่ม throughput ใช้เพื่อจูน TTFT กับ ITL แยกกัน และต้องถือ weight สองชุด", R.FACTS.pd_throughput.source);
    if (kind === "llm") add("single", "ok", "single-stage text LLM", {concurrency: o.concurrency}, "One vLLM instance serves this model. Splitting prefill and decode does not raise throughput; consider it only to control time to first token or tail latency.",
      "vLLM instance เดียวพอ การแยก prefill/decode ไม่เพิ่ม throughput ใช้เมื่อต้องคุม TTFT หรือ latency หาง", R.FACTS.pd_throughput.source);
    stages.filter(s => s.kv && s.kv.per_token == null).forEach(s => add("kv_unknown", "info", "KV per token from k/v projection widths or config.json", {stage: s.name},
      `${s.name}: KV cache per token ${s.kv.note}.`, `${s.name}: คำนวณ KV cache ต่อ token ไม่ได้ (ไม่พบ k/v projection แยก)`));

    const note = R.LLM_NOTES[cfg.model_type];
    if (note && (kind === "llm" || kind === "llm-pd")) {
      add("vllm_support", note.upstream ? "info" : "warn", "the model's architecture is in vLLM's model registry at the pinned version", {model_type: cfg.model_type, vllm: R.VLLM.version, pr: note.pr ? note.pr.pr : null},
        note.note, note.note_th, note.source);
      if (note.tp1_only) stages.filter(s => !s.off && s.tp && s.tp > 1).forEach(s => add("tp1_only", "warn", "tensor_parallel_size must be 1 for this model in vLLM", {stage: s.name, tp: s.tp},
        `${s.name} needs TP ${s.tp} to fit, but ${note.tp_note} Lower the context or concurrency, or use a lower precision so it fits one GPU.`,
        `${s.name} ต้องใช้ TP ${s.tp} ถึงจะใส่ลง แต่ vLLM รองรับโมเดลนี้แค่ TP 1 ลด context/concurrency หรือลด precision ให้ใส่ GPU เดียวได้`, note.source));
    }
    stages.filter(s => !s.off && s.loop).forEach(s => {
      const L = s.loop, per = s.kv && s.kv.per_token;
      add("loops", "info", "a looped model's compute per token grows with k; its KV cache grows with k only in per_loop mode",
        {stage: s.name, k: L.k, depth: L.depth, cache: L.cache, recurrent_layers: L.rec},
        `${s.name} is looped: ${L.note}. Each token reads the recurrent block's ${fmtP(L.rec_params)} weights ${L.k}× per step.` + (L.cache === "last_loop" ? " KV stays the size of a non-looped model at any k." : L.k > 1 ? ` Switch recurrent_kv_cache_mode to last_loop to keep KV flat as k grows${per ? " (now " + fmtB(per) + "/token)" : ""}.` : "") + (note && note.paper ? " " + note.paper.last_loop : ""),
        `${s.name} เป็นโมเดลวนลูป: input ${L.in} layer รันครั้งเดียว, recurrent ${L.rec} layer × ${L.k} รอบ, output ${L.out} layer = ความลึก ${L.depth}` + (L.cache === "last_loop" ? " KV เท่าโมเดลปกติทุก k" : L.k > 1 ? " เปลี่ยน recurrent_kv_cache_mode เป็น last_loop เพื่อให้ KV ไม่โตตาม k" : ""),
        note && note.paper ? note.paper.url : null); });
    const LV = {warn: 0, info: 1, ok: 2}; checks.sort((a, b) => LV[a.level] - LV[b.level]);
    const result = {
      pipeline: {kind, family: fam ? fam.key : null, label: fam ? fam.label : kind === "estimated" ? "estimated from the weights" : kind,
        supported: !!fam, source: fam ? fam.source : null, deploy: fam ? fam.deploy : null, deploy_source: fam ? fam.deploy_source : null,
        reference: fam && fam.reference || null, presets: presets.map(p => ({id: p.id, label: p.label, tokens: p.tokens, off: p.off || [], note: p.note, note_th: p.note_th || null, source: p.source ? p.source.url : null}))},
      versions: {vllm_omni: R.OMNI.version, vllm_omni_commit: R.OMNI.commit, vllm: R.VLLM.version, dynamo_docs: R.DYNAMO.version},
      inputs: {gpu: o.gpu, gpu_mem_gb: gpuMem, gpus: o.gpus, nodes: o.nodes, gpus_per_node: perNode, ctx: o.ctx, concurrency: o.concurrency, precision: o.precision,
        bytes_per_param: r2(bpp), stored_bytes_per_param: r2(storedBpp), util, prompt: o.prompt, preset: preset ? preset.id : null, stream: o.stream != null ? !!o.stream : null, pd: !!o.pd, prov},
      totals: {params: total, stages_params: sumStages, unassigned, matches: Math.abs(sumStages + unassigned - total) < 1 && !unassigned},
      stages: stages.map(s => { const c = Object.assign({}, s); delete c._cfg; return c; }),
      edges, checks,
      who_waits: waiter ? waiter.id : null, biggest: biggest ? biggest.id : null, most_loops: mostLoops ? mostLoops.id : null,
    };
    result.export = exportDraft(result, cfg, o, opt.model || "MODEL");
    return result;
  }

  // the stage's own language model: the largest component that keeps a KV cache, outside any inner loop
  function pickLM(I, x, d) {
    if (d.engine !== "AR") return null;
    const inner = d.inner ? new RegExp(d.inner.weights) : null;
    const kvComps = new Set(Object.entries(I.tensors || {}).filter(([n, t]) => t.kind === "attn" && (t.role === "k" || t.role === "v" || t.role === "kv") && !(inner && inner.test(n))).map(([, t]) => t.comp));
    const mla = new Set(Object.entries(I.tensors || {}).filter(([, t]) => t.kind === "attn").map(([, t]) => t.comp));
    // vision / audio towers run once over the input and keep no cache
    const cand = (I.comps || []).filter(c => x.comps[c.id] && (kvComps.has(c.id) || mla.has(c.id)) && !/^(audio|image|video)$/.test(c.modality || "") && c.role !== "adapter" && !(inner && inner.test(c.id + ".")));
    const pool = cand.length ? cand : (I.comps || []).filter(c => x.comps[c.id] && c.role === "backbone");
    return pool.sort((a, b) => (x.comps[b.id] || 0) - (x.comps[a.id] || 0))[0] || null;
  }
  const compD = (I, id) => { const c = (I.comps || []).find(x => x.id === id); return c ? c.d : null; };

  // ------------------------------------------------------------------ draft configs
  const storedBppOf = r => r.inputs.stored_bytes_per_param;
  function exportDraft(r, cfg, o, model) {
    const head = `Draft from AI Model Explorer, checked against vLLM-Omni ${R.OMNI.version} and vLLM ${R.VLLM.version}. Verify before use.`;
    const live = r.stages.filter(s => !s.off);
    if (r.pipeline.kind === "estimated") return {kind: "none", note: "No export: vLLM-Omni has no pipeline for this model.", yaml: null, commands: []};
    if (live.some(s => !s.place)) return {kind: "none", note: "No export: at least one stage has no GPU in this plan.", yaml: null, commands: []};
    const q = o.precision === "fp8" && storedBppOf(r) > 1.5 ? " --quantization fp8" : "";
    const int4 = o.precision === "int4" ? "# int4 needs a pre-quantized checkpoint (AWQ / GPTQ); vLLM reads its method from the checkpoint.\n" : "";
    const note = R.LLM_NOTES[cfg.model_type], lp = live[0] && live[0].loop;
    const ov = lp ? ` --hf-overrides '${JSON.stringify(lp.keys === "huginn" ? {mean_recurrence: lp.k} : {n_recurrent_loops: lp.k, recurrent_kv_cache_mode: lp.cache})}'` : "";
    const pre = note && !note.upstream ? `# ${note.note}\n` + (note.tp1_only ? `# ${note.tp_note}\n` : "") : "";
    if (r.pipeline.kind === "llm" || r.pipeline.kind === "encoder") {
      const s = live[0];
      return {kind: "vllm", header: head, yaml: null, commands: [`# ${head}\n${pre}${int4}${s.pp > 1 ? `# ${s.pp} nodes: start a Ray cluster across them first (pipeline parallelism)\n` : ""}vllm serve ${model} --tensor-parallel-size ${s.tp}${s.pp > 1 ? " --pipeline-parallel-size " + s.pp : ""} --max-model-len ${o.ctx} --gpu-memory-utilization ${s.util} --max-num-seqs ${o.concurrency}${q}${ov}`],
        sources: [R.VLLM.repo + "/blob/" + R.VLLM.version + "/vllm/engine/arg_utils.py"].concat(note ? [note.source] : [])};
    }
    if (r.pipeline.kind === "llm-pd") {
      const kvc = `'{"kv_connector":"NixlConnector","kv_role":"kv_both"}'`;
      const cmd = (s, port) => `${s.place.node !== live[0].place.node || o.nodes > 1 ? `# node ${s.place.node}\n` : ""}CUDA_VISIBLE_DEVICES=${s.place.gpus.join(",")} vllm serve ${model} --port ${port} --tensor-parallel-size ${s.tp} --max-model-len ${o.ctx} --gpu-memory-utilization ${s.util} --max-num-seqs ${o.concurrency}${q}${ov} --kv-transfer-config ${kvc}`;
      return {kind: "vllm-pd", header: head, yaml: null, commands: [`# ${head}\n${pre}${int4}# prefill instance\n` + cmd(live[0], 8100), `# decode instance\n` + cmd(live[1], 8200),
        "# a proxy in front routes each request to prefill, then decode: see vLLM's disaggregated-prefill examples"],
        sources: [R.FACTS.pd_throughput.source]};
    }
    if (r.pipeline.kind === "diffusion") return {kind: "none", note: "No export: generic diffusion models run through vLLM-Omni's single-stage diffusion path; check that your model is listed.", yaml: null, commands: []};
    // vLLM-Omni deploy overlay on top of the bundled YAML
    const multi = new Set(live.map(s => s.place.node)).size > 1;
    const L = [`# ${head}`, `# Overlay on vLLM-Omni's bundled deploy: base_config is the path of vllm_omni/deploy/${r.pipeline.deploy} in your install.`,
      `# Fields not set here keep the bundled values (sampling defaults, backends, platform sections).`, `base_config: ${r.pipeline.deploy}`];
    if (r.pipeline.kind === "registry-thinker-only") L.push(`pipeline: ${r.pipeline.family}_thinker_only`);
    const anyStream = r.edges.some(e => e.streamable);
    if (anyStream) L.push(`async_chunk: ${r.edges.some(e => e.streaming) ? "true" : "false"}`);
    const needShm = r.edges.some(e => !e.off && !e.cross_node), needRdma = r.edges.some(e => !e.off && e.cross_node);
    if (needShm || needRdma) { L.push("connectors:");
      if (needShm) L.push("  connector_of_shared_memory:", "    name: SharedMemoryConnector");
      if (needRdma) L.push("  rdma_connector:", "    name: MooncakeTransferEngineConnector", "    extra:", '      host: "auto"', "      zmq_port: 50051", '      protocol: "rdma"'); }
    L.push("stages:");
    for (const s of live) {
      L.push(`  - stage_id: ${s.id}`);
      if (!multi) L.push(`    devices: "${s.place.gpus.join(",")}"`);
      L.push(`    tensor_parallel_size: ${s.tp}`, `    gpu_memory_utilization: ${s.util}`, `    max_num_seqs: ${o.concurrency}`);
      if (s.engine === "AR" && s.id === 0) L.push(`    max_model_len: ${o.ctx}`);
      const e = r.edges.find(x => x.to === s.id && !x.off);
      if (e) L.push("    input_connectors:", `      from_stage_${e.from}: ${e.cross_node ? "rdma_connector" : "connector_of_shared_memory"}`);
      const oe = r.edges.find(x => x.from === s.id && !x.off);
      if (oe && oe.cross_node) L.push("    output_connectors:", `      to_stage_${oe.to}: rdma_connector`);
    }
    const yaml = L.join("\n") + "\n";
    let commands;
    if (!multi) commands = [`# ${head}\nvllm serve ${model} --omni --deploy-config serve_plan.yaml --port 8091`];
    else commands = live.map((s, i) => `# node ${s.place.node}: ${s.name}\nCUDA_VISIBLE_DEVICES=${s.place.gpus.join(",")} vllm serve ${model} --omni --deploy-config serve_plan.yaml --stage-id ${s.id}${i ? " --headless" : " --port 8091"} --omni-master-address <node-0-ip> --omni-master-port 26000`);
    return {kind: "vllm-omni", header: head, yaml, commands, file: "serve_plan.yaml",
      sources: [r.pipeline.deploy_source, R.FACTS.multinode.source, R.TRANSPORT.same_node.source].concat(needRdma ? [R.TRANSPORT.cross_node.source] : [])};
  }

  return {plan, family, GPUS, PREC: Object.assign({stored: null}, PREC), DEF, fmtB};
})();
if (typeof module !== "undefined") module.exports = Serve;
