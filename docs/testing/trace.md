# Traceability — REQ ↔ Test

## REQ → T

| REQ | Tests |
|---|---|
| REQ-STT-001 | T-0001 |
| REQ-STT-002 | T-0002, T-0006 |
| REQ-STT-003 | T-0002, T-0006 |
| REQ-STT-004 | T-0003, T-0007 |
| REQ-STT-005 | T-0003, T-0008 |
| REQ-STT-006 | T-0004, T-0009 |
| REQ-STT-007 | T-0003, T-0005 |
| REQ-STT-008 | T-0002, T-0038 |
| REQ-STT-009 | T-0005 |
| REQ-STT-010 | T-0018, T-0019, T-0036 (real: unverified) |
| REQ-STT-011 | T-0019, T-0023, T-0035 |
| REQ-STT-012 | T-0023, T-0025 |
| REQ-STT-013 | T-0023 |
| REQ-STT-014 | T-0024 |
| REQ-STT-015 | T-0023 |
| REQ-STT-016 | T-0029, T-0035 |
| REQ-STT-017 | T-0026 |
| REQ-STT-018 | T-0020, T-0022, T-0026, T-0027 |
| REQ-STT-019 | T-0018, T-0026 |
| REQ-STT-020 | T-0026 |
| REQ-STT-021 | T-0010, T-0011, T-0034 |
| REQ-STT-022 | T-0010, T-0012, T-0038 |
| REQ-STT-023 | T-0015 |
| REQ-STT-024 | T-0011, T-0013 |
| REQ-STT-025 | T-0011, T-0012 |
| REQ-STT-026 | T-0010, T-0014, T-0016 |
| REQ-STT-027 | T-0013, T-0016 |
| REQ-STT-028 | T-0011, T-0017 |
| REQ-STT-029 | T-0020, T-0037, T-0036 (real: unverified) |
| REQ-STT-030 | T-0020 |
| REQ-STT-031 | T-0021, T-0036 (real: unverified) |
| REQ-STT-032 | T-0018, T-0036 (real: unverified) |
| REQ-STT-033 | T-0028 |
| REQ-STT-034 | T-0033 |
| REQ-STT-035 | T-0030 |
| REQ-STT-036 | T-0031, T-0032 |
| REQ-STT-037 | T-0032 |
| REQ-STT-038 | T-0032 |
| REQ-STT-039 | T-0029 |
| REQ-STT-040 | T-0002, T-0032 |

## T → REQ

| T | REQ |
|---|---|
| T-0001 | 001 |
| T-0002 | 002, 003, 008, 040 |
| T-0003 | 004, 005, 007 |
| T-0004 | 006 |
| T-0005 | 009 |
| T-0006 | 002, 003 |
| T-0007 | 004, 007 |
| T-0008 | 005 |
| T-0009 | 006 |
| T-0010 | 021, 022, 026 |
| T-0011 | 021, 024, 025, 028 |
| T-0012 | 022, 025 |
| T-0013 | 024, 027 |
| T-0014 | 026 |
| T-0015 | 023 |
| T-0016 | 026, 027 |
| T-0017 | 028 |
| T-0018 | 010, 019, 032 |
| T-0019 | 010, 011 |
| T-0020 | 018, 029, 030 |
| T-0021 | 031 |
| T-0022 | 018 |
| T-0023 | 011, 012, 013, 015 |
| T-0024 | 014 |
| T-0025 | 012 |
| T-0026 | 017, 018, 019, 020 |
| T-0027 | 018 |
| T-0028 | 033 |
| T-0029 | 016, 039 |
| T-0030 | 035 |
| T-0031 | 036 |
| T-0032 | 036, 037, 038, 040 |
| T-0033 | 034 |
| T-0034 | 021 |
| T-0035 | 011, 016 |
| T-0036 | 010, 029, 031, 032 (manual, unverified) |
| T-0037 | 029 (slicing) |
| T-0038 | 008, 022 (lazy import, redirect allowlist) |

Every REQ has at least one T; every T maps to at least one REQ.
Unverified until run: real-model behaviour in T-0036 (accuracy, latency,
language switching, zero prompt leakage on the actual 0.6B model).
