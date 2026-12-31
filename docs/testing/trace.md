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

## Traceability — Config TUI (REQ-CFG ↔ T-0039..T-0058)

### REQ → T

| REQ | Tests |
|---|---|
| REQ-CFG-001 | T-0039, T-0045 |
| REQ-CFG-002 | T-0039, T-0042 |
| REQ-CFG-003 | T-0039 |
| REQ-CFG-004 | T-0040 |
| REQ-CFG-005 | T-0041 |
| REQ-CFG-006 | T-0042 |
| REQ-CFG-007 | T-0043, T-0044 |
| REQ-CFG-008 | T-0040, T-0045 |
| REQ-CFG-009 | T-0046 |
| REQ-CFG-010 | T-0047 |
| REQ-CFG-011 | T-0048 |
| REQ-CFG-012 | T-0048 |
| REQ-CFG-013 | T-0046, T-0049 |
| REQ-CFG-014 | T-0046, T-0049 |
| REQ-CFG-015 | T-0049 |
| REQ-CFG-016 | T-0050, T-0053 |
| REQ-CFG-017 | T-0051 |
| REQ-CFG-018 | T-0047 |
| REQ-CFG-019 | T-0052 |
| REQ-CFG-020 | T-0052 |
| REQ-CFG-021 | T-0044, T-0053 |
| REQ-CFG-022 | T-0053 |
| REQ-CFG-023 | T-0054, T-0055 |
| REQ-CFG-024 | T-0043, T-0056 |
| REQ-CFG-025 | T-0056, T-0057 |
| REQ-CFG-026 | T-0042, T-0057 |
| REQ-CFG-027 | T-0057 |
| REQ-CFG-028 | T-0058 |
| REQ-CFG-029 | T-0058 |
| REQ-CFG-030 | T-0058 |
| REQ-CFG-031 | T-0041, T-0058 |
| REQ-CFG-032 | T-0050 |
| REQ-CFG-033 | T-0058 |
| REQ-CFG-034 | T-0039, T-0058 |

### T → REQ

| T | REQ-CFG |
|---|---|
| T-0039 | 001, 002, 003, 034 |
| T-0040 | 004, 008 |
| T-0041 | 005, 031 |
| T-0042 | 002, 006, 026 |
| T-0043 | 007, 024 (BOM) |
| T-0044 | 007, 021 |
| T-0045 | 001, 008 |
| T-0046 | 009, 013, 014 |
| T-0047 | 010, 018 |
| T-0048 | 011, 012 |
| T-0049 | 013, 014, 015 |
| T-0050 | 016, 032 (real-terminal rendering/resize: manual, unverified) |
| T-0051 | 017 |
| T-0052 | 019, 020 |
| T-0053 | 016, 021, 022 |
| T-0054 | 023 |
| T-0055 | 023 |
| T-0056 | 024, 025 |
| T-0057 | 025, 026, 027 |
| T-0058 | 028, 029, 030, 031, 033, 034 (real-terminal smoke: manual, unverified) |

Every REQ-CFG has at least one T; every T-0039..T-0058 maps to at least one
REQ-CFG. Unverified until run: the real-terminal rendering/colour/resize
smoke in T-0050 and T-0058.
