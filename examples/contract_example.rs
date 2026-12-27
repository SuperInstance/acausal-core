use acausal_core::{Expr, Model};

fn main() {
    let mut m = Model::new();
    let v = m.state("v", 5.0).unwrap();
    let i = m.algebraic("i", 0.0).unwrap();
    m.equation(Expr::var(i), Expr::var(v) / 1000.0);
    m.equation(Expr::der(v), -Expr::var(i) / 1e-3);
    let traj = m.compile().unwrap().simulate(3.0, 0.01).unwrap();
    assert!((traj.state(0)[300] - 5.0 * (-3.0f64).exp()).abs() < 1e-6);
    println!("v(3) = {:.6}", traj.state(0)[300]);
}
