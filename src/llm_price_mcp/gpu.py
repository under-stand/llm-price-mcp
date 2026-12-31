"""GPU rental prices (per GPU-hour) from a price-tracker CSV, plus self-hosting cost math.

CSV format (produced by price-tracker's ``fetch_gpu.py``)::

    provider,gpu,variant,price_per_hour,currency,note,source,fetch_date

A row with ``provider == "FX"`` and ``gpu == "USD/CNY"`` carries the exchange rate
used to convert CNY prices to USD.

Lookup order for the CSV:

1. ``LLM_PRICE_GPU_CSV`` environment variable (explicit file path);
2. the newest ``<tracker>/data/<YYYY-MM-DD>/gpu_prices.csv`` where ``<tracker>`` is
   ``LLM_PRICE_TRACKER_DIR`` (default ``/workspace/price-tracker``);
3. the snapshot bundled with this package (``data/gpu_prices_snapshot.csv``).
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

ENV_CSV = "LLM_PRICE_GPU_CSV"
ENV_TRACKER_DIR = "LLM_PRICE_TRACKER_DIR"
DEFAULT_TRACKER_DIR = "/workspace/price-tracker"
SNAPSHOT_NAME = "gpu_prices_snapshot.csv"
_DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PER_MILLION = 1_000_000


@dataclass
class GpuSource:
    path: Path | None
    kind: str  # "env" | "price-tracker" | "bundled-snapshot" | "missing"
    error: str | None = None


@dataclass
class GpuTable:
    source: GpuSource
    rows: list[dict[str, Any]] = field(default_factory=list)
    usd_cny: float | None = None
    fetch_dates: list[str] = field(default_factory=list)


def _snapshot_path() -> Path:
    return Path(str(resources.files("llm_price_mcp") / "data" / SNAPSHOT_NAME))


def latest_tracker_csv(tracker_dir: str | os.PathLike[str]) -> Path | None:
    """Return the gpu_prices.csv in the newest data/<YYYY-MM-DD>/ folder, if any."""
    data_dir = Path(tracker_dir) / "data"
    if not data_dir.is_dir():
        return None
    dated = sorted(
        (d for d in data_dir.iterdir() if d.is_dir() and _DATE_DIR.match(d.name)),
        key=lambda d: d.name,
        reverse=True,
    )
    for d in dated:
        f = d / "gpu_prices.csv"
        if f.is_file():
            return f
    return None


def resolve_source(env: dict[str, str] | None = None, use_snapshot: bool = True) -> GpuSource:
    env = os.environ if env is None else env
    explicit = env.get(ENV_CSV)
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return GpuSource(p, "env")
        # An explicit path that does not exist is an error; do not silently substitute data.
        return GpuSource(None, "missing", f"{ENV_CSV} points to a file that does not exist: {p}")
    tracker = latest_tracker_csv(env.get(ENV_TRACKER_DIR) or DEFAULT_TRACKER_DIR)
    if tracker:
        return GpuSource(tracker, "price-tracker")
    if use_snapshot:
        snap = _snapshot_path()
        if snap.is_file():
            return GpuSource(snap, "bundled-snapshot")
    return GpuSource(None, "missing", "No GPU price CSV found (no env path, no price-tracker data, no bundled snapshot).")


def _float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f >= 0 else None


def load_table(source: GpuSource) -> GpuTable:
    table = GpuTable(source=source)
    if source.path is None:
        return table
    with open(source.path, newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    dates: set[str] = set()
    for r in raw:
        provider = (r.get("provider") or "").strip()
        gpu = (r.get("gpu") or "").strip()
        if provider == "FX" and gpu.upper() == "USD/CNY":
            table.usd_cny = _float(r.get("price_per_hour"))
            continue
        price = _float(r.get("price_per_hour"))
        if not provider or not gpu or price is None:
            continue  # e.g. Vast.ai "缺失" rows with an empty price
        if r.get("fetch_date"):
            dates.add(r["fetch_date"].strip())
        table.rows.append({
            "provider": provider,
            "gpu": gpu,
            "variant": (r.get("variant") or "").strip(),
            "price_per_hour": price,
            "currency": (r.get("currency") or "USD").strip().upper(),
            "note": (r.get("note") or "").strip(),
            "source": (r.get("source") or "").strip(),
            "fetch_date": (r.get("fetch_date") or "").strip(),
        })
    table.fetch_dates = sorted(dates)
    for row in table.rows:
        if row["currency"] == "USD":
            row["usd_per_hour"] = row["price_per_hour"]
        elif row["currency"] == "CNY" and table.usd_cny:
            row["usd_per_hour"] = round(row["price_per_hour"] / table.usd_cny, 4)
        else:
            row["usd_per_hour"] = None
    return table


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _matches_gpu(query: str, gpu: str) -> bool:
    """Every whitespace-separated term must appear in the GPU name (ignoring case/spaces/dashes)."""
    target = _norm(gpu)
    return all(_norm(t) in target for t in query.split())


def gpu_rental_prices(
    gpu: str | None = None,
    provider: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    source = resolve_source(env)
    if source.path is None:
        return {"ok": False, "message": source.error, "count": 0, "prices": []}
    table = load_table(source)
    rows = table.rows
    if provider:
        p = provider.strip().lower()
        rows = [r for r in rows if p in r["provider"].lower()]
    if gpu:
        rows = [r for r in rows if _matches_gpu(gpu, r["gpu"])]
    rows = sorted(rows, key=lambda r: (r["usd_per_hour"] is None, r["usd_per_hour"] or 0, r["provider"], r["gpu"]))
    data_date = table.fetch_dates[-1] if table.fetch_dates else None
    out: dict[str, Any] = {
        "ok": bool(rows),
        "source_kind": source.kind,
        "source_file": str(source.path),
        "data_date": data_date,
        "usd_cny": table.usd_cny,
        "unit": "price per GPU per hour (on-demand); usd_per_hour converts CNY at usd_cny",
        "count": len(rows),
        "prices": rows,
    }
    if source.kind == "bundled-snapshot":
        out["snapshot_date"] = data_date
        out["notice"] = (
            f"Using the snapshot bundled with llm-price-mcp (fetched {data_date}); prices may be stale. "
            f"Set {ENV_CSV} or {ENV_TRACKER_DIR} to use fresher data."
        )
    if not rows:
        filt = ", ".join(f"{k}={v!r}" for k, v in (("gpu", gpu), ("provider", provider)) if v)
        available = sorted({r["provider"] for r in table.rows})
        out["message"] = (
            f"No GPU prices matched ({filt or 'no filter'}) in {source.path}. "
            f"Providers in this file: {', '.join(available) or 'none'}. No data was invented."
        )
    return out


def self_host_cost_per_million(
    tokens_per_second: float, gpu_hourly_usd: float, utilization: float = 1.0
) -> float:
    """USD per 1M tokens = hourly cost / tokens actually produced per hour * 1M."""
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be > 0")
    if gpu_hourly_usd < 0:
        raise ValueError("gpu_hourly_usd must be >= 0")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    tokens_per_hour = tokens_per_second * 3600 * utilization
    return round(gpu_hourly_usd / tokens_per_hour * PER_MILLION, 6)


# ---- KV-cache & low-bit quantization self-hosting capacity planner (v0.3.0) ----

GIB = 1024**3
MIB = 1024**2

# Reference VRAM (GiB) and HBM/GDDR memory bandwidth (GB/s) for inference GPUs.
GPU_SPECS: dict[str, dict[str, float]] = {
    "B200": {"vram_gib": 192.0, "bandwidth_gbps": 8000.0},
    "H200 SXM": {"vram_gib": 141.0, "bandwidth_gbps": 4800.0},
    "H100 SXM": {"vram_gib": 80.0, "bandwidth_gbps": 3350.0},
    "H100 PCIe": {"vram_gib": 80.0, "bandwidth_gbps": 2000.0},
    "H800 80GB": {"vram_gib": 80.0, "bandwidth_gbps": 3350.0},
    "H20 96GB": {"vram_gib": 96.0, "bandwidth_gbps": 4000.0},
    "A100 SXM": {"vram_gib": 80.0, "bandwidth_gbps": 2039.0},
    "A100 PCIE": {"vram_gib": 80.0, "bandwidth_gbps": 1935.0},
    "PRO 6000 96GB": {"vram_gib": 96.0, "bandwidth_gbps": 1792.0},
    "RTX PRO 5000": {"vram_gib": 48.0, "bandwidth_gbps": 1344.0},
    "L40S": {"vram_gib": 48.0, "bandwidth_gbps": 864.0},
    "L20": {"vram_gib": 48.0, "bandwidth_gbps": 864.0},
    "RTX 5090 32GB": {"vram_gib": 32.0, "bandwidth_gbps": 1792.0},
    "RTX 4090 24GB": {"vram_gib": 24.0, "bandwidth_gbps": 1008.0},
    "RTX 3090 24GB": {"vram_gib": 24.0, "bandwidth_gbps": 936.0},
}

# Bytes per model parameter including typical quantization scale overhead.
WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.55,
    "awq": 0.55,
    "mxfp4": 0.53125,  # 4-bit E2M1 + 8-bit E8M0 scale per 32 elements = 4.25 bits/param
}

# KV bytes per token per layer across standard GQA, Absorbed-MLA, and 3:1 hybrid GDN+MLA.
KV_BYTES_PER_TOKEN_PER_LAYER: dict[str, float] = {
    "gqa8_bf16": 4096.0,                  # 2 * 8 KV heads * 128 head_dim * 2 B
    "gqa8_fp8": 2048.0,                   # 2 * 8 * 128 * 1 B
    "gqa8_int4": 1088.0,                  # 2KB-INT4 packed + group scales
    "gqa4_bf16": 2048.0,                  # 2 * 4 * 128 * 2 B
    "absorbed_mla_bf16": 1152.0,          # (512 c_KV + 64 k_R) * 2 B
    "absorbed_mla_int4_fp8": 354.0,       # 288 B INT4 c_KV + 64 B FP8 k_R + 2 B BF16 scale
    "hybrid_3to1_gdn_mla_int4_fp8": 88.5, # 25% MLA INT4+FP8 amortized across layers (+ GDN state)
}

DEFAULT_HYBRID_RECURRENT_STATE_MIB = 12.38


def lookup_gpu_spec(gpu: str) -> tuple[str, dict[str, float]] | None:
    """Resolve a GPU name against ``GPU_SPECS`` using case/space/dash-insensitive matching."""
    target = _norm(gpu)
    for name, spec in GPU_SPECS.items():
        if _norm(name) == target:
            return name, spec
    terms = [_norm(t) for t in gpu.split() if _norm(t)]
    if not terms:
        return None
    matches = [
        (name, spec)
        for name, spec in GPU_SPECS.items()
        if all(t in _norm(name) for t in terms)
    ]
    if len(matches) == 1:
        return matches[0]
    # Prefer the shortest exact-prefix match only if unique (e.g. avoid guessing between H100 SXM/PCIe).
    return None


def plan_kv_self_host(
    gpu: str,
    model_params_b: float,
    num_layers: int,
    context_length: int,
    *,
    num_gpus: int = 1,
    weight_dtype: str = "fp8",
    kv_format: str = "absorbed_mla_int4_fp8",
    kv_bytes_per_token_per_layer: float | None = None,
    recurrent_state_mib_per_seq: float | None = None,
    vram_utilization: float = 0.90,
    target_concurrency: int = 16,
    bandwidth_efficiency: float = 0.72,
    gpu_hourly_usd: float | None = None,
    serving_utilization: float = 0.80,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Plan VRAM KV-cache capacity, max concurrent sessions, roofline decode throughput and cost.

    This is an analytical memory-bandwidth roofline planner: it counts only model weights,
    KV cache (plus optional constant recurrent state for hybrid GDN/SSM architectures), and
    GPU rental price. It does not fabricate rental prices when a GPU is missing from CSV data.
    """
    if model_params_b <= 0:
        raise ValueError("model_params_b must be > 0")
    if num_layers <= 0:
        raise ValueError("num_layers must be > 0")
    if context_length <= 0:
        raise ValueError("context_length must be > 0")
    if num_gpus <= 0:
        raise ValueError("num_gpus must be > 0")
    if not 0 < vram_utilization <= 1:
        raise ValueError("vram_utilization must be in (0, 1]")
    if target_concurrency <= 0:
        raise ValueError("target_concurrency must be > 0")
    if not 0 < bandwidth_efficiency <= 1:
        raise ValueError("bandwidth_efficiency must be in (0, 1]")
    if not 0 < serving_utilization <= 1:
        raise ValueError("serving_utilization must be in (0, 1]")
    if gpu_hourly_usd is not None and gpu_hourly_usd < 0:
        raise ValueError("gpu_hourly_usd must be >= 0")

    matched = lookup_gpu_spec(gpu)
    if matched is None:
        return {
            "ok": False,
            "reason": "unknown_gpu_spec",
            "gpu": gpu,
            "known_gpus": list(GPU_SPECS.keys()),
            "message": f"GPU {gpu!r} did not uniquely match a known spec in GPU_SPECS.",
        }
    spec_name, spec = matched

    w_key = weight_dtype.strip().lower()
    if w_key not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unknown weight_dtype {weight_dtype!r}; expected one of {sorted(WEIGHT_BYTES_PER_PARAM)}"
        )
    w_bpp = WEIGHT_BYTES_PER_PARAM[w_key]

    if kv_bytes_per_token_per_layer is not None:
        if kv_bytes_per_token_per_layer <= 0:
            raise ValueError("kv_bytes_per_token_per_layer must be > 0")
        kv_bpt_layer = float(kv_bytes_per_token_per_layer)
        kv_label = "custom"
    else:
        kv_key = kv_format.strip().lower()
        if kv_key not in KV_BYTES_PER_TOKEN_PER_LAYER:
            raise ValueError(
                f"Unknown kv_format {kv_format!r}; expected one of {sorted(KV_BYTES_PER_TOKEN_PER_LAYER)}"
            )
        kv_bpt_layer = KV_BYTES_PER_TOKEN_PER_LAYER[kv_key]
        kv_label = kv_key

    if recurrent_state_mib_per_seq is None:
        rec_mib = DEFAULT_HYBRID_RECURRENT_STATE_MIB if kv_label == "hybrid_3to1_gdn_mla_int4_fp8" else 0.0
    else:
        if recurrent_state_mib_per_seq < 0:
            raise ValueError("recurrent_state_mib_per_seq must be >= 0")
        rec_mib = float(recurrent_state_mib_per_seq)

    weights_bytes = model_params_b * 1e9 * w_bpp
    usable_vram_bytes = num_gpus * spec["vram_gib"] * GIB * vram_utilization
    kv_pool_bytes = usable_vram_bytes - weights_bytes

    base_out: dict[str, Any] = {
        "gpu": spec_name,
        "num_gpus": num_gpus,
        "gpu_spec": spec,
        "model_params_b": model_params_b,
        "num_layers": num_layers,
        "context_length": context_length,
        "weight_dtype": w_key,
        "kv_format": kv_label,
        "kv_bytes_per_token_per_layer": kv_bpt_layer,
        "recurrent_state_mib_per_seq": rec_mib,
        "weights_gib": round(weights_bytes / GIB, 3),
        "usable_vram_gib": round(usable_vram_bytes / GIB, 3),
    }

    if kv_pool_bytes <= 0:
        return {
            "ok": False,
            "reason": "weights_exceed_usable_vram",
            "kv_pool_gib": round(kv_pool_bytes / GIB, 3),
            "message": (
                f"Model weights ({base_out['weights_gib']} GiB) exceed usable VRAM "
                f"({base_out['usable_vram_gib']} GiB) on {num_gpus}x {spec_name}."
            ),
            **base_out,
        }

    kv_bytes_per_seq = context_length * num_layers * kv_bpt_layer + rec_mib * MIB
    max_concurrent_seqs = int(kv_pool_bytes // kv_bytes_per_seq)
    base_out["kv_pool_gib"] = round(kv_pool_bytes / GIB, 3)
    base_out["kv_mib_per_seq"] = round(kv_bytes_per_seq / MIB, 3)
    base_out["max_concurrent_seqs"] = max_concurrent_seqs

    if max_concurrent_seqs < 1:
        return {
            "ok": False,
            "reason": "single_seq_kv_exceeds_pool",
            "message": (
                f"A single {context_length}-token session ({base_out['kv_mib_per_seq']} MiB KV) "
                f"does not fit in the {base_out['kv_pool_gib']} GiB KV pool."
            ),
            **base_out,
        }

    effective_batch = min(max_concurrent_seqs, target_concurrency)
    step_bytes = weights_bytes + effective_batch * kv_bytes_per_seq
    total_bw_bytes_per_s = num_gpus * spec["bandwidth_gbps"] * 1e9 * bandwidth_efficiency
    roofline_tps = total_bw_bytes_per_s / step_bytes * effective_batch

    # Resolve hourly GPU cost: explicit input or cheapest matching row from CSV.
    price_source: dict[str, Any] | None = None
    total_hourly_usd: float | None
    if gpu_hourly_usd is not None:
        total_hourly_usd = gpu_hourly_usd
        price_source = {"kind": "explicit", "total_gpu_hourly_usd": gpu_hourly_usd}
    else:
        lookup = gpu_rental_prices(gpu=spec_name, env=env)
        priced = [r for r in lookup.get("prices", []) if r.get("usd_per_hour") is not None]
        if priced:
            best = priced[0]
            total_hourly_usd = round(best["usd_per_hour"] * num_gpus, 6)
            price_source = {
                "kind": lookup.get("source_kind"),
                "provider": best["provider"],
                "gpu": best["gpu"],
                "per_gpu_usd_per_hour": best["usd_per_hour"],
                "fetch_date": best["fetch_date"],
                "source": best["source"],
                "data_date": lookup.get("data_date"),
            }
            if "notice" in lookup:
                price_source["notice"] = lookup["notice"]
        else:
            total_hourly_usd = None
            price_source = {
                "kind": "not_found",
                "message": lookup.get("message") or f"No rental price found for {spec_name}.",
            }

    cost_per_1m = (
        self_host_cost_per_million(roofline_tps, total_hourly_usd, serving_utilization)
        if total_hourly_usd is not None
        else None
    )

    return {
        "ok": True,
        **base_out,
        "target_concurrency": target_concurrency,
        "effective_batch": effective_batch,
        "bandwidth_efficiency": bandwidth_efficiency,
        "serving_utilization": serving_utilization,
        "roofline_tokens_per_second": round(roofline_tps, 2),
        "total_gpu_hourly_usd": total_hourly_usd,
        "self_host_usd_per_1m_tokens": cost_per_1m,
        "price_source": price_source,
        "assumptions": (
            "Memory-bandwidth decode roofline (ignores prefill compute, TP comm latency, and "
            "storage/egress/ops overhead). Verify sustained throughput with a real benchmark."
        ),
    }
