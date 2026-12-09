# Cryogenic Logistics Log — Alpine Vault Cluster

## Overview

This log documents the transfer of biological samples between the Alpine Vault Cluster and three regional cold-storage depots. All temperatures are recorded in degrees Celsius. Chain-of-custody identifiers are intentionally verbose and must be copied exactly; a single transposed character changes the meaning of a record.

The primary container series is designated:

```
CRYOSTASIS-ALPHA-7741-BETA-9903-GAMMA-OMEGA
```

Do not abbreviate this identifier in reports. The shorter form `CRYOSTASIS-ALPHA` refers to the whole programme, not to a container.

## Container manifest

| Container | Contents | Temperature | Seal status |
|---|---|---|---|
| `CN-8842-KL` | 412 vials | -196.4 °C | intact |
| `CN-8843-KL` | 410 vials | -196.2 °C | intact |
| `ZX-5510-QM` | 412 vials | -196.4 °C | failed |
| `ZX-5511-QM` | 88 vials | -78.9 °C | intact |

The near-duplicate pair `CN-8842-KL` / `CN-8843-KL` differs only in the final digits; both were loaded on the same pallet and must not be merged in inventory systems.

## Incident record

Container `ZX-5510-QM` held 412 vials at -196.4 °C. Its vacuum seal failed at 03:17 UTC, and the pressure alarm `ALM-7741-P` triggered 46 seconds later. The recovery team transferred 397 vials to `ZX-5511-QM`, leaving 15 vials unaccounted for. The secondary temperature logger recorded a transient rise to -181.7 °C before the transfer completed.

A second alarm, `ALM-8842-P`, fired at 03:19 UTC but was later classified as a sensor glitch: the probe had drifted by 0.0043 °C per minute for 19 days. Both alarm identifiers share the suffix `-P` and are frequently confused in the incident database.

## Random calibration values

- Reference resistance: 442.7 Ω
- Offset coefficient: 0.0317
- Drift constant: 8842.5510
- Hexadecimal checksum: `a3f9c2e17b4d6085f1e2c3a4b5d6e7f8`
- Long batch token: `LOT-8842-ZX-5510-QM-ALPHA-BETA-9903-ULTRA`

## Storage constraints

Vials in the `-196 °C` series must never exceed -180.0 °C for more than 90 seconds. The `-78.9 °C` series tolerates brief excursions to -72.0 °C. Any container whose identifier begins with `ZX-` is reserved for priority oncology material and requires dual authorization.

## Notes on transcription

The code `ZX-5510-QM` appears 7 times in this document. The visually similar `ZX-5511-QM` appears twice, and `ZX-551O-QM` (with the letter O) is invalid and should be rejected by validation. French-speaking operators sometimes write "Zed-X" aloud, which has caused at least 3 misfiled reports.

## Summary

The cluster processed 1,322 vials across 4 containers. One seal failure and one sensor glitch were recorded. The canonical incident identifier is `INC-2026-8842-ALPINE`.
