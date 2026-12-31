# Speakinput Docs

Single entry point for design and reference documentation. For install,
usage, troubleshooting, and the full config reference, see
[../README.md](../README.md). For the long-form original design write-up,
see [../DESIGN.md](../DESIGN.md).

## Active design set — STT upgrade (Qwen3-ASR engine + Whisper large-v3-turbo)

Status: **ready for implementation** (pending challenger review addressed).

| Area | Doc | Status |
|---|---|---|
| Scope | [requirements/scope.md](requirements/scope.md) | current |
| Requirements | [requirements/requirements.md](requirements/requirements.md) — REQ-STT-001..040 | current |
| Flows | [requirements/flows.md](requirements/flows.md) | current |
| Features | [requirements/features/sherpa-qwen3-engine.md](requirements/features/sherpa-qwen3-engine.md), [requirements/features/whisper-turbo-models.md](requirements/features/whisper-turbo-models.md) | current |
| Architecture overview | [architecture/overview.md](architecture/overview.md) | current |
| Modules | [models](architecture/modules/models.md) · [transcriber](architecture/modules/transcriber.md) · [config](architecture/modules/config.md) · [app](architecture/modules/app.md) · [cli](architecture/modules/cli.md) | current |
| Data model | [architecture/data-model.md](architecture/data-model.md) | current |
| Decisions | [ADR-0001](architecture/decisions/ADR-0001-engine-aware-model-catalog.md) · [ADR-0002](architecture/decisions/ADR-0002-sherpa-onnx-qwen3-engine.md) · [ADR-0003](architecture/decisions/ADR-0003-whisper-large-v3-turbo.md) · [ADR-0004](architecture/decisions/ADR-0004-per-call-language.md) | accepted |
| Contracts | [schemas](contracts/schemas.md) · [cli](contracts/cli.md) · [protocols](contracts/protocols.md) · [api (N/A)](contracts/api.md) | current |
| UI | [ui/README.md](ui/README.md) · [ui/cli.md](ui/cli.md) · [ui/guidelines.md](ui/guidelines.md) · [ui/config-tui.md](ui/config-tui.md) · [ui/parts/config-tui.html](ui/parts/config-tui.html) · [ui/mockup/config-tui.html](ui/mockup/config-tui.html) | current |
| Testing | [TEST_PLAN](testing/TEST_PLAN.md) · [cases](testing/cases.md) · [trace](testing/trace.md) | current |
| Operations | [build](operations/build.md) · [repos](operations/repos.md) · [deploy](operations/deploy.md) · [calibration (N/A)](operations/calibration.md) | current |
| Security | [model-supply-chain.md](security/model-supply-chain.md) | current |
| Research | [research/stt-models-2026.md](research/stt-models-2026.md) · [research/local-stt-runtimes-2026-12.md](research/local-stt-runtimes-2026-12.md) | evidence (2026-12) |

## Active design set — Config TUI (`speakinput --tui`)

Status: **design ready for implementation** (challenger review addressed).

| Area | Doc | Status |
|---|---|---|
| Feature (scope, requirements REQ-CFG-001..034, flows) | [requirements/features/config-tui.md](requirements/features/config-tui.md) | current |
| Architecture | [architecture/config-tui.md](architecture/config-tui.md) | current |
| Modules | [tui (MOD-0006)](architecture/modules/tui.md) · [config delta](architecture/modules/config.md) · [cli delta](architecture/modules/cli.md) | current |
| Decisions | [ADR-0005](architecture/decisions/ADR-0005-config-tui-curses.md) · [ADR-0006](architecture/decisions/ADR-0006-comment-preserving-config-write.md) | accepted |
| Contracts | [cli](contracts/cli.md) | current |
| UI | [ui/README.md](ui/README.md) · [ui/guidelines.md](ui/guidelines.md) · [ui/config-tui.md](ui/config-tui.md) · [parts/config-tui.html](ui/parts/config-tui.html) · [mockup/config-tui.html](ui/mockup/config-tui.html) | current |
| Testing | [TEST_PLAN](testing/TEST_PLAN.md) · [cases T-0039..T-0058](testing/cases.md) · [trace](testing/trace.md) | current |
| Operations | [build](operations/build.md) | current |

## As-built reference (unchanged by this feature)

- [architecture.md](architecture.md) — system overview, module map,
  threading model, lock discipline, press lifecycle, layered prompt,
  model sharing, platform backends.
- [error-recovery.md](error-recovery.md) — layered recovery (listener,
  CGEventTap, sleep, audio stream, recovery paths) and test coverage.
- [platforms.md](platforms.md) — macOS/Linux/Windows backend selection,
  permissions, injection differences.
- [research/text-injection-unicode.md](research/text-injection-unicode.md)
- [research/gnome-wayland-injection.md](research/gnome-wayland-injection.md)

## ID prefixes

`REQ-STT-NNN` requirement · `MOD-NNNN` module · `IF-NNNN` contract ·
`T-NNNN` test · `ADR-NNNN` decision · `RISK-NNNN` risk.
