//! RC discharge built from acausal components: capacitor, resistor, ground,
//! connected pin-to-pin. No equation is an assignment; the compiler finds
//! the causal order.
use acausal_core::components::{capacitor, ground, resistor};
use acausal_core::Model;

fn main() {
    let mut m = Model::new();
    let (cp, cn, _vc) = capacitor(&mut m, "c", 1e-3, 5.0).unwrap();
    let (rp, rn) = resistor(&mut m, "r", 1000.0).unwrap();
    let g = ground(&mut m, "g").unwrap();
    m.connect(&[cp, rp]).unwrap();
    m.connect(&[cn, rn, g]).unwrap();
    let sys = m.compile().unwrap();
    println!("report: {:?}", sys.report());
    let traj = sys.simulate(3.0, 0.01).unwrap();
    let last = traj.times().len() - 1;
    println!(
        "v(3s) = {:.9} V (exact {:.9})",
        traj.state(0)[last],
        5.0 * (-3.0f64).exp()
    );
    println!("max flow imbalance = {:.3e} A", traj.max_flow_imbalance());
}
