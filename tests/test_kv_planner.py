import httpx
import pytest
import respx

from llm_price_mcp import gpu, server
from llm_price_mcp.pricing import OPENROUTER_MODELS_URL, PriceCatalog

FAKE_MODELS = {
    "data": [
        {
            "id": "deepseek/ds-chat",
            "name": "DeepSeek Chat",
            "context_length": 128000,
            "pricing": {"prompt": "0.00000027", "completion": "0.0000011"},
        },
        {
            "id": "openai/gpt-x",
            "name": "GPT X",
            "context_length": 128000,
            "pricing": {"prompt": "0.000002", "completion": "0.000008"},
        },
    ]
}


def test_lookup_gpu_spec_matching_and_ambiguity():
    assert gpu.lookup_gpu_spec("rtx pro 5000")[0] == "RTX PRO 5000"
    assert gpu.lookup_gpu_spec("h100-sxm")[0] == "H100 SXM"
    assert gpu.lookup_gpu_spec("B200")[0] == "B200"
    assert gpu.lookup_gpu_spec("L20")[0] == "L20"
    # Ambiguous name without SXM/PCIe should not guess.
    assert gpu.lookup_gpu_spec("H100") is None
    assert gpu.lookup_gpu_spec("TPU v6") is None


def test_mla_int4_fp8_concurrency_gain_vs_gqa8_bf16():
    base = gpu.plan_kv_self_host(
        gpu="RTX PRO 5000",
        model_params_b=14,
        num_layers=28,
        context_length=32768,
        weight_dtype="fp8",
        kv_format="gqa8_bf16",
        gpu_hourly_usd=1.2,
    )
    mla = gpu.plan_kv_self_host(
        gpu="RTX PRO 5000",
        model_params_b=14,
        num_layers=28,
        context_length=32768,
        weight_dtype="fp8",
        kv_format="absorbed_mla_int4_fp8",
        gpu_hourly_usd=1.2,
    )
    assert base["ok"] is True and mla["ok"] is True
    # 4096 / 354 = 11.57x per-token KV reduction -> >= 11x more concurrent sessions
    ratio = mla["max_concurrent_seqs"] / base["max_concurrent_seqs"]
    assert 11.0 <= ratio <= 12.5
    assert mla["roofline_tokens_per_second"] > base["roofline_tokens_per_second"]
    assert mla["self_host_usd_per_1m_tokens"] < base["self_host_usd_per_1m_tokens"]


def test_hybrid_3to1_gdn_mla_includes_recurrent_state():
    out = gpu.plan_kv_self_host(
        gpu="B200",
        model_params_b=32,
        num_layers=40,
        context_length=131072,
        weight_dtype="mxfp4",
        kv_format="hybrid_3to1_gdn_mla_int4_fp8",
        gpu_hourly_usd=6.0,
    )
    assert out["ok"] is True
    assert out["recurrent_state_mib_per_seq"] == pytest.approx(12.38)
    expected_kv_mib = (131072 * 40 * 88.5) / gpu.MIB + 12.38
    assert out["kv_mib_per_seq"] == pytest.approx(expected_kv_mib, rel=1e-4)
    assert out["max_concurrent_seqs"] > 100


def test_plan_kv_oom_and_single_seq_overflow():
    oom = gpu.plan_kv_self_host(
        gpu="RTX 4090 24GB",
        model_params_b=70,
        num_layers=80,
        context_length=8192,
        weight_dtype="bf16",
        gpu_hourly_usd=0.5,
    )
    assert oom["ok"] is False and oom["reason"] == "weights_exceed_usable_vram"

    kv_oom = gpu.plan_kv_self_host(
        gpu="RTX 4090 24GB",
        model_params_b=8,
        num_layers=32,
        context_length=1048576,
        weight_dtype="fp8",
        kv_format="gqa8_bf16",
        gpu_hourly_usd=0.5,
    )
    assert kv_oom["ok"] is False and kv_oom["reason"] == "single_seq_kv_exceeds_pool"


def test_plan_kv_auto_csv_price_lookup_and_override(tmp_path):
    csv_file = tmp_path / "gpu_prices.csv"
    csv_file.write_text(
        "provider,gpu,variant,price_per_hour,currency,note,source,fetch_date\n"
        "RunPod,H200 SXM,on-demand,3.59,USD,,https://runpod.io,2026-12-30\n"
        "Lambda,H200 SXM,on-demand,4.10,USD,,https://lambda.ai,2026-12-30\n",
        encoding="utf-8",
    )
    out = gpu.plan_kv_self_host(
        gpu="H200 SXM",
        model_params_b=70,
        num_layers=80,
        context_length=16384,
        num_gpus=2,
        weight_dtype="fp8",
        kv_bytes_per_token_per_layer=512.0,
        env={gpu.ENV_CSV: str(csv_file)},
    )
    assert out["ok"] is True
    assert out["kv_format"] == "custom"
    assert out["total_gpu_hourly_usd"] == pytest.approx(7.18)
    assert out["price_source"]["provider"] == "RunPod"
    assert out["price_source"]["source"] == "https://runpod.io"


def test_plan_kv_unknown_gpu_and_missing_rental_price(tmp_path):
    unk = gpu.plan_kv_self_host("H100", 8, 32, 4096)
    assert unk["ok"] is False and unk["reason"] == "unknown_gpu_spec"

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(
        "provider,gpu,variant,price_per_hour,currency,note,source,fetch_date\n",
        encoding="utf-8",
    )
    no_price = gpu.plan_kv_self_host(
        gpu="RTX PRO 5000",
        model_params_b=8,
        num_layers=32,
        context_length=8192,
        env={gpu.ENV_CSV: str(empty_csv)},
    )
    assert no_price["ok"] is True
    assert no_price["total_gpu_hourly_usd"] is None
    assert no_price["self_host_usd_per_1m_tokens"] is None
    assert no_price["price_source"]["kind"] == "not_found"


def test_server_plan_kv_self_host_with_comparison(monkeypatch):
    with respx.mock() as router:
        router.get(OPENROUTER_MODELS_URL).mock(return_value=httpx.Response(200, json=FAKE_MODELS))
        monkeypatch.setattr(server, "catalog", PriceCatalog())
        out = server.plan_kv_self_host(
            gpu="H200 SXM",
            model_params_b=32,
            num_layers=40,
            context_length=32768,
            weight_dtype="fp8",
            kv_format="absorbed_mla_int4_fp8",
            gpu_hourly_usd=3.5,
            compare_models=["ds-chat", "gpt-x", "missing-id"],
        )
    assert out["ok"] is True
    assert [r["id"] for r in out["comparison"]] == ["deepseek/ds-chat", "openai/gpt-x"]
    assert out["not_found"] == ["missing-id"]
    assert out["comparison"][0]["self_host_cheaper_than_api_output"] is True
