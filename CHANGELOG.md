# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-31

### Added
- `plan_kv_self_host(...)` MCP tool and `gpu.plan_kv_self_host()` / `gpu.lookup_gpu_spec()` API:
  VRAM KV-pool capacity, max concurrent sessions, memory-bandwidth decode roofline throughput,
  and USD/1M self-host cost across 15 inference GPU specs (`B200`, `H200 SXM`, `H100 SXM/PCIe`,
  `H800`, `H20`, `A100`, `PRO 6000`, `RTX PRO 5000`, `L40S`, `L20`, `RTX 5090/4090/3090`),
  weight precision presets (`bf16`/`fp16`/`fp8`/`int8`/`int4`/`awq`/`mxfp4`), and KV presets
  (`gqa8_bf16`, `gqa8_fp8`, `gqa8_int4`, `gqa4_bf16`, `absorbed_mla_bf16`,
  `absorbed_mla_int4_fp8` `354 B/tok/layer`, `hybrid_3to1_gdn_mla_int4_fp8`).
- Automatic cheapest matching CSV rental price lookup when `gpu_hourly_usd` is omitted, plus
  optional OpenRouter `compare_models` API comparison.
- Tests in `tests/test_kv_planner.py` (27 tests total).

### Changed
- Package version → **0.3.0**; OpenRouter User-Agent → `llm-price-mcp/0.3`.
- Bundled GPU snapshot refreshed to the 2026-11-02 price-tracker run (96 rows: RunPod, Lambda,
  Vast.ai, AutoDL; USD/CNY 6.670992). AutoDL rows are manual values last checked 2026-10-28 and keep
  that date. Model prices are still fetched live from OpenRouter, so no model snapshot is bundled.

## [0.2.0] - 2026-10-28

### Added
- `gpu_rental_prices(gpu?, provider?)` tool: per-GPU-hour rental prices (RunPod, Lambda, Vast.ai,
  AutoDL, …) with source URL and fetch date for every row; CNY prices converted to USD using the
  exchange rate in the same file. Reads `$LLM_PRICE_GPU_CSV`, else the newest
  `data/<YYYY-MM-DD>/gpu_prices.csv` under `$LLM_PRICE_TRACKER_DIR`
  (default `/workspace/price-tracker`), else a snapshot bundled in the package (dated 2026-10-28
  and labelled as a snapshot in the output). Returns an explicit message when nothing matches.
- `estimate_self_host(tokens_per_second, gpu_hourly_usd, utilization=1.0, compare_models?)` tool:
  self-hosting cost per 1M tokens, optionally compared with OpenRouter API prices.
- `--transport streamable-http` / `MCP_TRANSPORT` option (with `--host`/`--port`, `$PORT`).
- GitHub Actions CI (pytest on Python 3.10–3.12), `Dockerfile`, `smithery.yaml`, this changelog.
- Tests for the new tools (20 tests total).

### Changed
- Requires `mcp>=1.8.0` (Streamable HTTP support).
- README rewritten for the new tools, in Chinese and English.

## [0.1.0] - 2026-10-28

### Added
- Initial release: `list_models`, `compare_cost`, `cheapest` tools backed by OpenRouter's public
  models API with a 1-hour in-memory cache.
