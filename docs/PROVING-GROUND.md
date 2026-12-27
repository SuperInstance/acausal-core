# acausal-core — proving ground

Measured 2026-12-27 with `cargo run --release --example proving_ground`
(CARGO_BUILD_JOBS=2). Checksums are deterministic and must agree across
devices; wall times are single-run.

## ProArt (x86_64, WSL2)

```
thermal_chain n=   2 checksum=640.000000000 imbalance=0.000e0 wall=0.004s
thermal_chain n=   8 checksum=2560.000000000 imbalance=2.842e-13 wall=0.024s
thermal_chain n=  32 checksum=10240.000000000 imbalance=8.527e-13 wall=0.083s
thermal_chain n= 128 checksum=40960.000000000 imbalance=8.527e-13 wall=0.174s
resistor_ladder n=   4 checksum=85.750312920 wall=0.000s
resistor_ladder n=  16 checksum=100.928856748 wall=0.001s
resistor_ladder n=  64 checksum=101.046863531 wall=0.027s
rc_accuracy dt=0.01 abs_err=6.275e-11
```

## Thor (aarch64, Jetson AGX Thor)

```
thermal_chain n=   2 checksum=640.000000000 imbalance=0.000e0 wall=0.025s
thermal_chain n=   8 checksum=2560.000000000 imbalance=2.842e-13 wall=0.091s
thermal_chain n=  32 checksum=10240.000000000 imbalance=8.527e-13 wall=0.173s
thermal_chain n= 128 checksum=40960.000000000 imbalance=8.527e-13 wall=0.382s
resistor_ladder n=   4 checksum=85.750312920 wall=0.000s
resistor_ladder n=  16 checksum=100.928856748 wall=0.002s
resistor_ladder n=  64 checksum=101.046863531 wall=0.037s
rc_accuracy dt=0.01 abs_err=6.275e-11
```

## Reading the numbers

- Thermal-chain checksum is the sum of final temperatures. The chain is
  insulated and every mass has heat capacity 100 J/K, so energy
  conservation forces the checksum to equal the initial temperature sum
  (320·n) exactly; it does, to all nine printed decimals, on both devices.
- `imbalance` is the largest |sum of flows| over all connector nets and
  recorded steps: ≤ 8.6e-13 W at n=128. That is the conservation
  certificate, not a claim.
- RC accuracy: RK4 at dt=0.01 on τ=1 s gives |v(3) − 5e⁻³| = 6.3e-11 V.
- Honest loss: the Thor is ~2× slower than the ProArt on this scalar,
  Newton-dominated workload. No parallelism is used anywhere.
