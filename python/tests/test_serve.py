"""Offline tests for the serve plan (serve.js): the Qwen3-Omni-style split, edge maths, the plain-LLM case, and that
Node and QuickJS give the same JSON. Checkpoints are headers plus zero bytes, written to a temp folder."""
import json
import shutil
import struct
import subprocess

import pytest

import ai_model_explorer as ame


def _write(path, tensors):
    header, off = {}, 0
    for name, shape in tensors.items():
        n = 2
        for s in shape:
            n *= s
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * off)


def _lm(t, p, d, layers, heads, kv, hd, ffn, vocab, experts=0):
    t[p + "embed_tokens.weight"] = [vocab, d]
    t[p + "norm.weight"] = [d]
    for i in range(layers):
        q = f"{p}layers.{i}."
        t.update({q + "input_layernorm.weight": [d], q + "post_attention_layernorm.weight": [d],
                  q + "self_attn.q_proj.weight": [heads * hd, d], q + "self_attn.k_proj.weight": [kv * hd, d],
                  q + "self_attn.v_proj.weight": [kv * hd, d], q + "self_attn.o_proj.weight": [d, heads * hd]})
        if experts:
            t[q + "mlp.gate.weight"] = [experts, d]
            for e in range(experts):
                t.update({q + f"mlp.experts.{e}.gate_proj.weight": [ffn, d], q + f"mlp.experts.{e}.up_proj.weight": [ffn, d],
                          q + f"mlp.experts.{e}.down_proj.weight": [d, ffn]})
        else:
            t.update({q + "mlp.gate_proj.weight": [ffn, d], q + "mlp.up_proj.weight": [ffn, d], q + "mlp.down_proj.weight": [d, ffn]})


TD, TL, TH, TKV, THD, TV = 512, 4, 8, 2, 64, 4096      # thinker
KD, KL, KH, KKV = 256, 3, 4, 2                          # talker
GROUPS = 8


@pytest.fixture(scope="module")
def omni(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny-omni")
    t = {}
    _lm(t, "thinker.model.", TD, TL, TH, TKV, THD, 256, TV, experts=8)
    t["thinker.lm_head.weight"] = [TV, TD]
    _lm(t, "talker.model.", KD, KL, KH, KKV, THD, 768, 2048)
    t["talker.codec_head.weight"] = [2048, KD]
    t["talker.text_projection.linear_fc1.weight"] = [TD, TD]
    t["talker.text_projection.linear_fc2.weight"] = [KD, TD]
    for i in range(2):
        q = f"code2wav.pre_transformer.layers.{i}."
        t.update({q + "self_attn.q_proj.weight": [KD, KD], q + "self_attn.k_proj.weight": [KD, KD], q + "self_attn.v_proj.weight": [KD, KD],
                  q + "self_attn.o_proj.weight": [KD, KD], q + "mlp.gate_proj.weight": [768, KD], q + "mlp.up_proj.weight": [768, KD],
                  q + "mlp.down_proj.weight": [KD, 768], q + "input_layernorm.weight": [KD], q + "post_attention_layernorm.weight": [KD]})
    t["code2wav.code_embedding.weight"] = [GROUPS * 2048, KD]
    _write(d / "model.safetensors", t)
    cfg = {"model_type": "qwen3_omni_moe", "architectures": ["Qwen3OmniMoeForConditionalGeneration"], "enable_audio_output": True,
           "thinker_config": {"text_config": {"hidden_size": TD, "num_hidden_layers": TL, "num_attention_heads": TH, "num_key_value_heads": TKV,
                                              "head_dim": THD, "num_experts": 8, "num_experts_per_tok": 2, "vocab_size": TV}},
           "talker_config": {"accept_hidden_layer": 2, "text_config": {"hidden_size": KD, "num_hidden_layers": KL, "num_attention_heads": KH,
                                                                       "num_key_value_heads": KKV, "head_dim": THD},
                             "code_predictor_config": {"num_code_groups": GROUPS}}}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


@pytest.fixture(scope="module")
def llama(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny-llm")
    t = {}
    _lm(t, "model.", 512, 4, 8, 2, 64, 1376, 1000)
    t["lm_head.weight"] = [1000, 512]
    _write(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 512,
                                               "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
                                               "intermediate_size": 1376, "vocab_size": 1000, "head_dim": 64}))
    return d


def test_omni_split(omni):
    m = ame.explore(str(omni))
    r = m.serve_plan()
    assert r["pipeline"]["kind"] == "registry" and r["pipeline"]["family"] == "qwen3_omni_moe"
    assert [(s["name"], s["engine"]) for s in r["stages"]] == [("Thinker", "AR"), ("Talker", "AR"), ("Code2Wav", "generation")]
    assert sum(s["params"] for s in r["stages"]) == m.params == r["totals"]["params"] and r["totals"]["matches"]
    th, tk = r["stages"][0], r["stages"][1]
    assert th["kv"]["per_token"] == 2 * TL * TKV * THD * 2 and tk["kv"]["per_token"] == 2 * KL * KKV * THD * 2
    expert = TL * 8 * 3 * 256 * TD
    assert th["active_params"] == th["params"] - expert + expert * 2 // 8
    assert r["versions"]["vllm_omni"] == "v0.34.0"


def test_video_preset_talker_waits(omni):
    r = ame.explore(str(omni)).serve_plan(preset="video_qa")
    th, tk = r["stages"][0], r["stages"][1]
    assert (th["steps"], tk["steps"]) == (151, 545)
    assert r["most_loops"] == 1 and tk["loop_share"] > th["loop_share"] and tk["weight_share"] < th["weight_share"]
    assert any(c["id"] == "who_waits" for c in r["checks"])


def test_edge_maths(omni):
    r = ame.explore(str(omni)).serve_plan(preset="video_qa", prompt=1000)
    e0, e1 = r["edges"]
    assert e0["kind"] == "hidden states" and e0["bytes_per_unit"] == 2 * TD * 2 and e0["units"] == 1000 + 151
    assert e0["bytes_per_request"] == 2 * TD * 2 * 1151
    assert e1["kind"] == "codec codes" and e1["bytes_per_unit"] == GROUPS * 8 and e1["bytes_per_request"] == GROUPS * 8 * 545
    assert e1["streamable"] and e1["bytes_per_request_streamed"] == e1["bytes_per_request"] * 2   # 25-frame left context re-sent
    assert all(e["transport"]["name"] == "SharedMemoryConnector" for e in r["edges"])
    r2 = ame.explore(str(omni)).serve_plan(preset="video_qa", gpus=4, nodes=2, pin={1: 1})
    assert r2["edges"][0]["cross_node"] and r2["edges"][0]["transport"]["name"] == "MooncakeTransferEngineConnector"
    assert any(c["id"] == "cross_node" for c in r2["checks"]) and "rdma_connector" in r2["export"]["yaml"]


def test_chat_only_and_export(omni):
    m = ame.explore(str(omni))
    r = m.serve_plan(preset="chat_only")
    assert [s.get("off", False) for s in r["stages"]] == [False, True, True]
    y = m.serve_plan()["export"]["yaml"]
    assert y.startswith("# Draft from AI Model Explorer, checked against vLLM-Omni v0.34.0")
    assert "base_config: qwen3_omni_moe.yaml" in y and "async_chunk: true" in y and "from_stage_1: connector_of_shared_memory" in y


def test_plain_llm_and_pd(llama):
    m = ame.explore(str(llama))
    r = m.serve_plan(gpus=1)
    assert r["pipeline"]["kind"] == "llm" and len(r["stages"]) == 1 and not r["edges"]
    assert r["stages"][0]["kv"]["per_token"] == m.kv_cache_bytes_per_token(16)
    assert "--tensor-parallel-size 1" in r["export"]["commands"][0]
    p = m.serve_plan(pd=True, prompt=2000)
    assert [s["name"] for s in p["stages"]] == ["Prefill", "Decode"]
    assert p["edges"][0]["kind"] == "KV blocks" and p["edges"][0]["bytes_per_request"] == m.kv_cache_bytes_per_token(16) * 2000
    assert "--kv-transfer-config" in p["export"]["commands"][0]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
def test_node_and_quickjs_agree(omni):
    """The website runs serve.js in the browser (V8), the package in QuickJS: same inputs, same JSON."""
    from importlib import resources
    m = ame.explore(str(omni))
    eng, anatomy, shapes = m._serve_in
    opt = {"gpu": "H100-80GB", "gpus": 2, "nodes": 1, "ctx": 8192, "concurrency": 8, "precision": "bf16", "util": 0.9, "model": "x/y", "preset": "video_qa"}
    q = eng.serve(anatomy, shapes, m.config, opt)
    js = resources.files("ai_model_explorer").joinpath("js")
    run = ("const P=require(process.argv[1]+'/plan.js');global.Plan=P;global.SERVE_REGISTRY=require(process.argv[1]+'/serve_registry.js');"
           "const S=require(process.argv[1]+'/serve.js');let s='';process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>{const a=JSON.parse(s);"
           "process.stdout.write(JSON.stringify(S.plan(a.I,a.sh,a.c,a.o)));});")
    with resources.as_file(js) as path:
        out = subprocess.run(["node", "-e", run, str(path)], input=json.dumps({"I": anatomy, "sh": shapes, "c": m.config, "o": opt}),
                             capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == q


def test_cli(omni, capsys):
    from ai_model_explorer.cli import main
    assert main(["serve-plan", str(omni), "--preset", "video_qa", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["who_waits"] == 1
    assert main(["serve-plan", str(omni)]) == 0
    assert "Talker" in capsys.readouterr().out


def test_latent_attention_kv(tmp_path):
    """DeepSeek-style MLA caches kv_lora_rank + qk_rope_head_dim values per layer, read from config.json."""
    D, L, H, V, R, QR, NOPE, ROPE, VD = 1024, 4, 8, 8000, 256, 384, 64, 32, 64
    t = {"model.embed_tokens.weight": [V, D], "model.norm.weight": [D], "lm_head.weight": [V, D]}
    for i in range(L):
        p = f"model.layers.{i}."
        t.update({p + "input_layernorm.weight": [D], p + "post_attention_layernorm.weight": [D], p + "self_attn.q_a_proj.weight": [QR, D],
                  p + "self_attn.q_a_layernorm.weight": [QR], p + "self_attn.q_b_proj.weight": [H * (NOPE + ROPE), QR],
                  p + "self_attn.kv_a_proj_with_mqa.weight": [R + ROPE, D], p + "self_attn.kv_a_layernorm.weight": [R],
                  p + "self_attn.kv_b_proj.weight": [H * (NOPE + VD), R], p + "self_attn.o_proj.weight": [D, H * VD],
                  p + "mlp.gate_proj.weight": [2816, D], p + "mlp.up_proj.weight": [2816, D], p + "mlp.down_proj.weight": [D, 2816]})
    _write(tmp_path / "model.safetensors", t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"], "hidden_size": D,
                                                      "num_hidden_layers": L, "num_attention_heads": H, "kv_lora_rank": R, "qk_rope_head_dim": ROPE,
                                                      "qk_nope_head_dim": NOPE, "v_head_dim": VD, "vocab_size": V}))
    kv = ame.explore(str(tmp_path)).serve_plan()["stages"][0]["kv"]
    assert kv["basis"] == "mla" and kv["per_token"] == L * (R + ROPE) * 2 and kv["prov"] == "cfg"
