# acausal-core — contract

Acausal equation-based modeling: declare variables, equations, and
connector nets in any order; structural analysis (matching + SCC) compiles
them to causal blocks; RK4 + Newton simulates with a flow-conservation
audit. Zero dependencies, MIT.

## Example

Identical code in `examples/contract_example.rs` (compile-verified):

```rust
use acausal_core::{Expr, Model};
let mut m = Model::new();
let v = m.state("v", 5.0).unwrap();
let i = m.algebraic("i", 0.0).unwrap();
m.equation(Expr::var(i), Expr::var(v) / 1000.0);
m.equation(Expr::der(v), -Expr::var(i) / 1e-3);
let traj = m.compile().unwrap().simulate(3.0, 0.01).unwrap();
assert!((traj.state(0)[300] - 5.0 * (-3.0f64).exp()).abs() < 1e-6);
```

## Public signatures

```rust
pub enum Refusal { DuplicateName(String), NonFinite(String), DerOfNonState(String),
  ConnectTooFew(usize), Underdetermined { equations: usize, unknowns: usize },
  Overdetermined { equations: usize, unknowns: usize },
  StructurallySingular { unmatched: Vec<String> },
  SingularBlock { unknowns: Vec<String> },
  NewtonDiverged { unknowns: Vec<String>, residual: f64 }, Diverged { time: f64 } }
pub struct Var(/* opaque */);  pub struct Pin { pub potential: Var, pub flow: Var }
pub struct Expr;  // Clone; ops Add/Sub/Mul/Div/Neg with Expr and f64 rhs; From<f64>
impl Expr { constant(f64) -> Expr; var(Var) -> Expr; der(Var) -> Expr;
  powi(self, i32) -> Expr; sin/cos/exp/log/sqrt/abs(self) -> Expr }
impl Model { new() -> Model;
  state(&mut self, &str, f64) -> Result<Var, Refusal>;
  algebraic(&mut self, &str, f64) -> Result<Var, Refusal>;
  parameter(&mut self, &str, f64) -> Result<Var, Refusal>;
  pin(&mut self, &str) -> Result<Pin, Refusal>;
  connect(&mut self, &[Pin]) -> Result<(), Refusal>;
  equation(&mut self, Expr, Expr);  residual(&mut self, Expr);
  compile(self) -> Result<Compiled, Refusal> }
impl Compiled { report(&self) -> Report;  state_names(&self) -> Vec<String>;
  solve_at(&self, &[f64]) -> Result<Solution, Refusal>;
  simulate(&self, t_end: f64, dt: f64) -> Result<Trajectory, Refusal> }
pub struct Report { pub states: usize, pub algebraics: usize, pub equations: usize,
  pub block_sizes: Vec<usize>, pub nets: usize }
pub struct Solution { pub derivatives: Vec<f64>, pub values: Vec<f64> }
impl Trajectory { times(&self) -> &[f64];  state(&self, usize) -> &[f64];
  max_flow_imbalance(&self) -> f64 }
pub mod components { voltage_source, ground, resistor, capacitor,
  thermal_mass, thermal_conductor }  // each (&mut Model, &str, f64...) -> Result<_, Refusal>
```

## Refusals / errors

Every fallible call returns `Result<_, Refusal>`; no panics on model input.
`DuplicateName` (name reused), `NonFinite` (NaN/inf init, non-positive
`t_end`/`dt`), `DerOfNonState`, `ConnectTooFew` (<2 pins),
`Underdetermined`/`Overdetermined` (equation count ≠ algebraic + derivative
count), `StructurallySingular` (counts agree, no perfect matching; names
the unmatched unknowns), `SingularBlock`, `NewtonDiverged`, `Diverged`.

## Invariants guaranteed

- Declaration order never affects the compiled system or trajectory
  (tested: shuffled RC model, identical result).
- Connector nets conserve flow by construction; `max_flow_imbalance()`
  reports the measured worst violation (≤8.6e-13 in proving ground).
- Algebraic residuals are solved to <1e-12 (Newton, symbolic Jacobian).
- `connect` is one net per node: all pins touching a node go in one call.

## When NOT to use

Index >1 DAEs (constrained mechanics needing index reduction), stiff
systems needing implicit integration, events/discontinuities, or
Modelica-scale component libraries: use ModelingToolkit.jl / OpenModelica.
Plain ODE with known causal form: write the RHS directly, or use an ODE
solver crate — this crate earns its keep when causality is not known
until components are connected.
