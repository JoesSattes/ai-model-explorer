// Stage graphs that vLLM-Omni actually ships, one entry per model family. Nothing here is guessed: every stage,
// engine type, payload and streaming rule points at the file it was read from, at the pinned version below.
// A model that is not listed gets the split read off its weights, labelled "estimated, not a vLLM-Omni pipeline".
// Shared by the website and the Python package (serve.js reads it), so both give the same answer.
const SERVE_REGISTRY = (() => {
  const OMNI = {version: "v0.34.0", commit: "06a28821a7f72bdb436c3df656b10f67fded0846", date: "2026-11-21",
    repo: "https://github.com/vllm-project/vllm-omni"};
  const VLLM = {version: "v0.34.0", commit: "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca", date: "2026-11-14",
    repo: "https://github.com/vllm-project/vllm"};
  const DYNAMO = {version: "v1.5.0", url: "https://docs.nvidia.com/dynamo/v1.5.0/knowledge-base/modular-components/backends/v-llm/v-llm-omni-disaggregated-serving"};
  const at = (path, line) => `${OMNI.repo}/blob/${OMNI.version}/${path}${line ? "#L" + line : ""}`;
  const atV = path => `${VLLM.repo}/blob/${VLLM.version}/${path}`;

  // Papers whose numbers the presets and checks quote
  const PAPERS = {
    omni: {id: "arXiv:2602.02204v1", url: "https://arxiv.org/abs/2602.02204", title: "vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models"},
    report: {id: "arXiv:2610.09307v1", url: "https://arxiv.org/abs/2610.09307", title: "vLLM-Omni Technical Report: A Unified Serving Runtime for Omni-Modality Generation"},
  };

  // engine: "AR" = autoregressive (vLLM worker + scheduler: paged KV cache, continuous batching);
  //         "generation" = non-autoregressive (codec, vocoder, DiT, VAE)
  // weights: which tensors belong to the stage, by name
  // payload on an edge: what the producer hands over per token (or frame), and the code that builds it
  const FAMILIES = [
    {key: "qwen3_omni_moe", label: "Qwen3-Omni (MoE)", model_type: ["qwen3_omni_moe"], arch: ["Qwen3OmniMoeForConditionalGeneration"],
      source: at("vllm_omni/model_executor/models/qwen3_omni/pipeline.py"), deploy: "qwen3_omni_moe.yaml",
      deploy_source: at("vllm_omni/deploy/qwen3_omni_moe.yaml"),
      // the resolver loads the thinker alone when the checkpoint has no audio output (e.g. the Captioner)
      thinker_only_if: {cfg: "enable_audio_output", equals: false, source: at("vllm_omni/model_executor/models/qwen3_omni/pipeline.py")},
      stages: [
        {id: 0, name: "Thinker", model_stage: "thinker", engine: "AR", exec: "llm_ar", hf_config: "thinker_config", text_config: "thinker_config.text_config",
          weights: "^thinker\\.", output: "text"},
        {id: 1, name: "Talker", model_stage: "talker", engine: "AR", exec: "llm_ar", hf_config: "talker_config", text_config: "talker_config.text_config",
          weights: "^talker\\.", output: "codec codes",
          inner: {what: "code predictor", weights: "^talker\\.code_predictor\\.", steps_cfg: "talker_config.code_predictor_config.num_code_groups", minus: 1,
            note: "fills the other codebooks of every frame with its own small loop; no KV cache (it re-prefills each step)",
            note_th: "เติม codebook ที่เหลือของทุก frame ด้วยลูปเล็กของตัวเอง ไม่มี KV cache (prefill ใหม่ทุกรอบ)",
            source: at("vllm_omni/model_executor/models/common/qwen3_code_predictor.py")}},
        {id: 2, name: "Code2Wav", model_stage: "code2wav", engine: "generation", exec: "llm_generation", hf_config: "code2wav_config",
          weights: "^code2wav\\.", output: "audio"},
      ],
      edges: [
        {from: 0, to: 1, kind: "hidden states", streamable: true,
          per: "token", vectors: 2, width: {cfg: "thinker_config.text_config.hidden_size", stage: 0}, dtype: "activations",
          what: "word embedding (layer 0) and the hidden state of talker_config.accept_hidden_layer, for every Thinker token",
          what_th: "embedding ของคำ (layer 0) กับ hidden state ของ layer ที่ talker_config.accept_hidden_layer ระบุ ทุก token ของ Thinker",
          source: at("vllm_omni/model_executor/stage_input_processors/qwen3_omni.py"),
          stream_source: at("vllm_omni/model_executor/models/qwen3_omni/pipeline.py")},
        {from: 1, to: 2, kind: "codec codes", streamable: true,
          per: "frame", vectors: 1, width: {cfg: "talker_config.code_predictor_config.num_code_groups"}, dtype: "int64",
          what: "one code per codebook for every audio frame the Talker decodes",
          what_th: "code หนึ่งตัวต่อ codebook ทุก frame เสียงที่ Talker decode ออกมา",
          // async_chunk re-sends codec_left_context_frames with every codec_chunk_frames chunk
          chunk: {frames: 25, left_context: 25, source: at("vllm_omni/deploy/qwen3_omni_moe.yaml")},
          source: at("vllm_omni/model_executor/stage_input_processors/qwen3_omni.py"),
          stream_source: at("vllm_omni/model_executor/models/qwen3_omni/pipeline.py")},
      ],
      // the deploy vLLM-Omni ships for this model (2x H100): what a plan can be compared with
      reference: {gpus: 2, layout: "Thinker on GPU 0; Talker and Code2Wav share GPU 1", util: [0.9, 0.6, 0.1], async_chunk: true},
      presets: [
        {id: "video_qa", label: ["วิดีโอถามตอบ (เปเปอร์ vLLM-Omni)", "Video Q&A (vLLM-Omni paper)"], tokens: {0: 151, 1: 545},
          note: "Average output per request on video input: 150.9 text tokens (Thinker), 545.4 audio tokens (Talker); Sec. 4.2.",
          note_th: "ค่าเฉลี่ยต่อ request เมื่อป้อนวิดีโอ: Thinker สร้างข้อความ 150.9 token, Talker สร้างเสียง 545.4 token (หัวข้อ 4.2)", source: PAPERS.omni},
        {id: "chat_only", label: ["แชตอย่างเดียว (ปิด Talker)", "Chat only (Talker off)"], tokens: {0: 256, 1: 0}, off: [1, 2],
          note: "Text answers only: the Talker and Code2Wav never run. Token count is a user input.",
          note_th: "ตอบเป็นข้อความอย่างเดียว Talker กับ Code2Wav ไม่ทำงานเลย จำนวน token เป็นค่าที่ป้อนเอง"},
      ]},
    {key: "qwen2_5_omni", label: "Qwen2.5-Omni", model_type: ["qwen2_5_omni"], arch: ["Qwen2_5OmniModel", "Qwen2_5OmniForConditionalGeneration"],
      source: at("vllm_omni/model_executor/models/qwen2_5_omni/pipeline.py"), deploy: "qwen2_5_omni.yaml",
      deploy_source: at("vllm_omni/deploy/qwen2_5_omni.yaml"),
      stages: [
        {id: 0, name: "Thinker", model_stage: "thinker", engine: "AR", exec: "llm_ar", hf_config: "thinker_config", text_config: "thinker_config.text_config",
          weights: "^thinker\\.", output: "text"},
        {id: 1, name: "Talker", model_stage: "talker", engine: "AR", exec: "llm_ar", hf_config: "talker_config", text_config: "talker_config",
          weights: "^talker\\.", output: "codec tokens"},
        {id: 2, name: "Code2Wav", model_stage: "code2wav", engine: "generation", exec: "llm_generation", hf_config: "token2wav_config",
          weights: "^token2wav\\.", output: "audio"},
      ],
      edges: [
        {from: 0, to: 1, kind: "hidden states", streamable: false,
          per: "token", vectors: 1, width: {cfg: "thinker_config.text_config.hidden_size", stage: 0}, dtype: "float32",
          what: "the Thinker's last-layer hidden state for every token, cast to float32",
          what_th: "hidden state ชั้นสุดท้ายของ Thinker ทุก token แปลงเป็น float32",
          source: at("vllm_omni/model_executor/stage_input_processors/qwen2_5_omni.py")},
        {from: 1, to: 2, kind: "codec codes", streamable: false,
          per: "frame", vectors: 1, width: {fixed: 1}, dtype: "int64",
          what: "the Talker's codec token ids",
          what_th: "id ของ codec token ที่ Talker สร้าง",
          source: at("vllm_omni/model_executor/stage_input_processors/qwen2_5_omni.py")},
      ],
      presets: []},
    {key: "bagel", label: "BAGEL", model_type: ["bagel"], arch: ["BagelForConditionalGeneration", "OmniBagelForConditionalGeneration"],
      source: at("vllm_omni/model_executor/models/bagel/pipeline.py"), deploy: "bagel.yaml",
      deploy_source: at("vllm_omni/deploy/bagel.yaml"),
      weights_note: "The split of BAGEL's shared checkpoint into the two stages is read from tensor names (generation-expert, VAE and timestep weights go to the DiT stage); it has not been checked against a BAGEL manifest.",
      stages: [
        {id: 0, name: "Thinker", model_stage: "thinker", engine: "AR", exec: "llm_ar", text_config: "llm_config", weights: "", output: "text"},
        {id: 1, name: "DiT", model_stage: "dit", engine: "generation", exec: "diffusion",
          weights: "moe_gen|(^|\\.)vae|time_embedder|latent_pos_embed|vae2llm|llm2vae", output: "image"},
      ],
      edges: [
        {from: 0, to: 1, kind: "KV blocks", streamable: false, per: "token", kv: 0,
          what: "the Thinker's KV cache for the prompt, read by the DiT's denoising steps",
          what_th: "KV cache ของ prompt จาก Thinker ที่ DiT อ่านทุกรอบ denoise",
          source: at("vllm_omni/model_executor/stage_input_processors/bagel.py")},
      ],
      presets: []},
  ];

  // How bytes move between stages (OmniConnector). No size threshold: shm_threshold_bytes was removed from vLLM-Omni.
  const TRANSPORT = {
    same_node: {name: "SharedMemoryConnector", note: "Default for stages on one host; auto-configured when an edge names no connector.",
      source: `${OMNI.repo}/blob/${OMNI.version}/docs/design/feature/disaggregated_inference.md`},
    cross_node: {name: "MooncakeTransferEngineConnector", protocol: "rdma", note: "RDMA (or TCP) direct transfer; the docs list it as the fastest multi-node choice. MooncakeStoreConnector is the TCP alternative.",
      source: `${OMNI.repo}/blob/${OMNI.version}/docs/design/feature/omni_connectors/mooncake_transfer_engine_connector.md`},
    no_threshold: {note: "There is no inline-size threshold to apply: --shm-threshold-bytes was removed, and the serve parser now rejects it.",
      source: `${OMNI.repo}/blob/${OMNI.version}/tests/entrypoints/test_serve.py`},
    d2h2d: {note: "Current connectors move data device → host → device.", source: `${OMNI.repo}/blob/${OMNI.version}/docs/design/feature/disaggregated_inference.md`},
  };

  const FACTS = {
    async_chunk: {note: "async_chunk forwards each stage's output in chunks so the next stage starts early; on Qwen3-Omni it cut time to first audio from 6.5 s to 0.52 s at concurrency 1 (H800).",
      source: `${OMNI.repo}/blob/${OMNI.version}/docs/design/feature/async_chunk.md`},
    dynamo_async: {note: "NVIDIA Dynamo's vLLM-Omni disaggregated mode does not yet support async_chunk=true.", source: DYNAMO.url, version: DYNAMO.version},
    replicas: {note: "Adding a third H100 for Talker/Code2Wav replicas lowered RTF at 8 concurrent requests (0.236 → 0.190) but raised it at 32 (0.630 → 0.732); Sec. 5.2, Tables 6–7.",
      source: PAPERS.report},
    talker_slow: {note: "The Talker accounts for most of Qwen3-Omni's latency because it runs many more decoding iterations than the Thinker; Sec. 4.2.", source: PAPERS.omni},
    pd_throughput: {note: "Disaggregated prefill does not improve throughput; it lets TTFT and inter-token latency be tuned separately.",
      source: atV("docs/features/disagg_prefill.md")},
    gpu_util: {note: "vLLM 0.34 leaves gpu_memory_utilization unset by default (1.0 with the extensible KV cache, else 0.92); vLLM-Omni's Qwen3-Omni deploy sets 0.9 for the Thinker. The plan uses your value.",
      source: atV("vllm/config/cache.py")},
    devices_rule: {note: "A stage's devices count must equal tensor_parallel_size (× replicas).", source: `${OMNI.repo}/blob/${OMNI.version}/docs/configuration/stage_configs.md`},
    multinode: {note: "Across nodes, start each stage with --stage-id (workers with --headless) pointing at one --omni-master-address/--omni-master-port.",
      source: `${OMNI.repo}/blob/${OMNI.version}/docs/configuration/stage_configs.md`},
    mla: {note: "Latent attention (MLA) caches one compressed vector per layer: kv_lora_rank + qk_rope_head_dim values per token.",
      source: atV("vllm/model_executor/layers/attention/mla_attention.py") + "#L490"},
  };

  // Models a single vLLM engine serves, with what vLLM itself says about them (only where it matters for the plan)
  const DORY_PR = {pr: 60149, url: "https://github.com/vllm-project/vllm/pull/60149", head: "876edc971507f602b18d1ec523c174a068cc02d7", checked: "2026-12-01"};
  const LLM_NOTES = {
    dory: {label: "NVIDIA Nemotron Labs Dory (looped)", upstream: false, tp1_only: true, pr: DORY_PR,
      note: "vLLM v0.34.0 has no Dory model; support is the open draft PR #60149, so build vLLM from that branch.",
      note_th: "vLLM v0.34.0 ยังไม่มี Dory ต้อง build vLLM จาก PR #60149 ที่ยังเป็น draft",
      tp_note: "The PR's DoryForCausalLM raises an error unless tensor_parallel_size is 1.",
      loops_note: "n_recurrent_loops and recurrent_kv_cache_mode (per_loop | last_loop) are config fields; the PR's tests set them with --hf-overrides.",
      source: `${DORY_PR.url}/files`,
      paper: {id: "arXiv:2611.03998", url: "https://arxiv.org/abs/2611.03998",
        last_loop: "The paper caches keys and values from the last loop only, which keeps the KV cache the size of a non-looped model's."}},
  };

  return {OMNI, VLLM, DYNAMO, PAPERS, FAMILIES, TRANSPORT, FACTS, LLM_NOTES};
})();
if (typeof module !== "undefined") module.exports = SERVE_REGISTRY;
