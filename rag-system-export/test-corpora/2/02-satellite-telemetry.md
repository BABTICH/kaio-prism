# Satellite Telemetry Digest — ORBITALIS Series

## Mission identifiers

The ORBITALIS constellation uses long, unambiguous spacecraft names. The flagship of the current block is:

```
ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842
```

Two older spacecraft share similar prefixes: `ORBITALIS-NEPTUNE-7A-DELTA-PRIME-8841` and `ORBITALIS-NEPTUNE-7B-DELTA-SECONDARY-8842`. Always compare the full suffix; the words `PRIME` and `SECONDARY` are not interchangeable.

## Downlink frequencies

| Spacecraft | Band | Frequency | Modulation |
|---|---|---|---|
| `ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842` | S | 2.2471 GHz | QPSK |
| `ORBITALIS-NEPTUNE-7A-DELTA-PRIME-8841` | X | 8.409 GHz | 8PSK |
| `ORBITALIS-VULCAN-3C-OMEGA-5510` | Ku | 14.882 GHz | 16APSK |

The X-band downlink drifted by 0.0043 dB over the pass window. The drift is within tolerance and should not trigger a recalibration.

## Telemetry burst

Telemetry burst `TB-9917-XD` reported the drift at 14:52:07 UTC. A second burst, `TB-9918-XD`, arrived 46 seconds later and duplicated the first packet; the duplicate was discarded by the ground segment. Burst identifiers increment by one and share the `-XD` suffix.

## Random engineering constants

- Orbital period: 1,842.7 minutes
- Semi-major axis: 7,741.2 km
- Inclination: 98.61°
- Eccentricity: 0.00431
- Downlink budget margin: 3.17 dB
- Long hash: `9f2c8e17a4b6d053c7e9f1a2b3c4d5e6`
- Long token: `PKT-ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842-TB-9917-XD`

## Anomaly log

At 14:52:07 UTC the star tracker reported a momentary attitude error of 0.0317°. The onboard computer rejected the reading because it exceeded the 0.0100° threshold. No safe-mode entry occurred. The event is logged as `ANOM-8842-9917`.

A near-duplicate event, `ANOM-8843-9917`, belongs to the older spacecraft and must not be correlated with the flagship.

## Language note

The ground station in Toulouse records annotations in French, so the same burst may appear as "rafale de télémétrie" in French logs and as "telemetry burst" in English logs. Both refer to the same `TB-9917-XD` packet.

## Summary

The flagship spacecraft is `ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842`. The only notable event is a 0.0043 dB drift in the X-band downlink, logged as `ANOM-8842-9917` and reported by burst `TB-9917-XD`.
