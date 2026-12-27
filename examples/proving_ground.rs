//! Proving ground: deterministic checksums (identical on x86_64 and
//! aarch64) plus single-run wall-clock rates. Run:
//! `cargo run --release --example proving_ground`
//!
//! Note the connect discipline: `connect` declares one net (all potentials
//! equal, flows sum to zero), so every pin that touches a node goes in a
//! single `connect` call for that node.
use acausal_core::components::{ground, resistor, thermal_conductor, thermal_mass, voltage_source};
use acausal_core::Model;
use std::time::Instant;

fn thermal_chain(n: usize) -> (f64, f64) {
    // n thermal masses in a chain joined by conductors. Checksum is the
    // sum of final temperatures; the chain is insulated, so total energy
    // (100 J/K each) is conserved and the checksum equals the initial sum.
    let mut m = Model::new();
    let mut pins = Vec::new();
    for i in 0..n {
        let t0 = 300.0 + (i as f64) * 40.0 / (n.max(2) - 1) as f64;
        let (p, _t) = thermal_mass(&mut m, &format!("m{i}"), 100.0, t0).unwrap();
        pins.push(p);
    }
    let mut links = Vec::new();
    for i in 0..n - 1 {
        links.push(thermal_conductor(&mut m, &format!("g{i}"), 5.0).unwrap());
    }
    for i in 0..n {
        let mut net = vec![pins[i]];
        if i > 0 {
            net.push(links[i - 1].1);
        }
        if i < n - 1 {
            net.push(links[i].0);
        }
        m.connect(&net).unwrap();
    }
    let sys = m.compile().unwrap();
    let traj = sys.simulate(50.0, 0.05).unwrap();
    let last = traj.times().len() - 1;
    let checksum: f64 = (0..n).map(|i| traj.state(i)[last]).sum();
    (checksum, traj.max_flow_imbalance())
}

fn resistor_ladder(n: usize) -> f64 {
    // n-section ladder, 10 V source, purely algebraic. Checksum is the sum
    // of every variable value in the solved system (deterministic).
    let mut m = Model::new();
    let (sp, sn) = voltage_source(&mut m, "s", 10.0).unwrap();
    let g = ground(&mut m, "g").unwrap();
    let mut series = Vec::new();
    let mut shunt = Vec::new();
    for i in 0..n {
        series.push(resistor(&mut m, &format!("rs{i}"), 100.0).unwrap());
        shunt.push(resistor(&mut m, &format!("rq{i}"), 1000.0).unwrap());
    }
    m.connect(&[sp, series[0].0]).unwrap();
    for i in 0..n {
        let mut net = vec![series[i].1, shunt[i].0];
        if i + 1 < n {
            net.push(series[i + 1].0);
        }
        m.connect(&net).unwrap();
    }
    let mut ground_net = vec![sn, g];
    for q in &shunt {
        ground_net.push(q.1);
    }
    m.connect(&ground_net).unwrap();
    let sys = m.compile().unwrap();
    sys.solve_at(&[]).unwrap().values.iter().sum()
}

fn main() {
    for n in [2usize, 8, 32, 128] {
        let t0 = Instant::now();
        let (checksum, imbalance) = thermal_chain(n);
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "thermal_chain n={n:4} checksum={checksum:.9} imbalance={imbalance:.3e} wall={secs:.3}s"
        );
    }
    for n in [4usize, 16, 64] {
        let t0 = Instant::now();
        let checksum = resistor_ladder(n);
        let secs = t0.elapsed().as_secs_f64();
        println!("resistor_ladder n={n:4} checksum={checksum:.9} wall={secs:.3}s");
    }
    // Accuracy anchor: RC tau=1, v(3) vs exact.
    let mut m = Model::new();
    let v = m.state("v", 5.0).unwrap();
    let i = m.algebraic("i", 0.0).unwrap();
    m.equation(
        acausal_core::Expr::var(i),
        acausal_core::Expr::var(v) / 1000.0,
    );
    m.equation(
        acausal_core::Expr::der(v),
        -acausal_core::Expr::var(i) / 1e-3,
    );
    let traj = m.compile().unwrap().simulate(3.0, 0.01).unwrap();
    let err = (traj.state(0)[300] - 5.0 * (-3.0f64).exp()).abs();
    println!("rc_accuracy dt=0.01 abs_err={err:.3e}");
}
