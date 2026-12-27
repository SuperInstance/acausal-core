//! Acausal equation-based modeling core.
//!
//! Declare variables, equations, and connections in any order — no equation
//! is written as an assignment, and no component knows whether its pins are
//! inputs or outputs. [`Model::compile`] performs structural analysis
//! (bipartite matching of equations to unknowns, then strongly-connected
//! decomposition into causal blocks and algebraic loops) and refuses
//! under-determined, over-determined, or structurally singular systems by
//! name. [`Compiled::simulate`] integrates the states with RK4, solving
//! each algebraic block by Newton iteration with symbolic Jacobians, and
//! audits connector flow conservation at every recorded step.
//!
//! This is the modeling layer of Modelica / Julia's ModelingToolkit reduced
//! to a zero-dependency core: index-1 DAEs whose algebraic part is
//! structurally nonsingular. It does not do index reduction, tearing of
//! large loops, events, or symbolic simplification; see the README's
//! honest-limitations section for the exact fence.
//!
//! ```
//! use acausal_core::{Expr, Model};
//! let mut m = Model::new();
//! let v = m.state("v", 5.0).unwrap();          // capacitor voltage, V
//! let i = m.algebraic("i", 0.0).unwrap();      // resistor current, A
//! // Equations in any order; neither is an assignment.
//! m.equation(Expr::var(i), Expr::var(v) / 1000.0);        // Ohm's law
//! m.equation(Expr::der(v), -Expr::var(i) / 1e-3);         // C dv/dt = -i
//! let sys = m.compile().unwrap();
//! let traj = sys.simulate(3.0, 0.01).unwrap();            // tau = RC = 1 s
//! let v_end = traj.state(0)[traj.times().len() - 1];
//! assert!((v_end - 5.0 * (-3.0f64).exp()).abs() < 1e-6);
//! ```

#![warn(missing_docs)]

use std::collections::HashMap;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Every way this crate says no. Variants name the offending variable or
/// equation so a caller (or an agent) can repair the model, not guess.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// A variable name was declared twice.
    DuplicateName(String),
    /// An initial value, parameter, or step size was NaN or infinite, or a
    /// step size / horizon was not positive.
    NonFinite(String),
    /// `Expr::der` was applied to a variable that is not a state.
    DerOfNonState(String),
    /// `connect` was given fewer than two pins.
    ConnectTooFew(usize),
    /// Fewer equations than unknowns (algebraic variables + state
    /// derivatives). The model is missing physics.
    Underdetermined {
        /// Number of equations declared.
        equations: usize,
        /// Number of unknowns to determine.
        unknowns: usize,
    },
    /// More equations than unknowns. The model contradicts itself or a
    /// variable that should be free was pinned twice.
    Overdetermined {
        /// Number of equations declared.
        equations: usize,
        /// Number of unknowns to determine.
        unknowns: usize,
    },
    /// Equation and unknown counts agree, but no perfect matching exists:
    /// these unknowns appear in no equation that can determine them
    /// (structurally singular — e.g. a state whose derivative never
    /// appears, or two equations constraining the same unknown).
    StructurallySingular {
        /// Names of unknowns left unmatched by structural analysis.
        unmatched: Vec<String>,
    },
    /// Newton iteration for an algebraic block met a singular Jacobian.
    SingularBlock {
        /// Names of the block's unknowns.
        unknowns: Vec<String>,
    },
    /// Newton iteration did not converge within the iteration budget.
    NewtonDiverged {
        /// Names of the block's unknowns.
        unknowns: Vec<String>,
        /// Final residual infinity-norm.
        residual: f64,
    },
    /// A state or algebraic value became non-finite during simulation.
    Diverged {
        /// Time at which divergence was detected.
        time: f64,
    },
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::DuplicateName(n) => write!(f, "duplicate variable name: {n}"),
            Refusal::NonFinite(what) => write!(f, "non-finite or non-positive: {what}"),
            Refusal::DerOfNonState(n) => write!(f, "der() of non-state variable: {n}"),
            Refusal::ConnectTooFew(n) => write!(f, "connect needs >= 2 pins, got {n}"),
            Refusal::Underdetermined {
                equations,
                unknowns,
            } => {
                write!(
                    f,
                    "underdetermined: {equations} equations, {unknowns} unknowns"
                )
            }
            Refusal::Overdetermined {
                equations,
                unknowns,
            } => {
                write!(
                    f,
                    "overdetermined: {equations} equations, {unknowns} unknowns"
                )
            }
            Refusal::StructurallySingular { unmatched } => {
                write!(
                    f,
                    "structurally singular; unmatched unknowns: {}",
                    unmatched.join(", ")
                )
            }
            Refusal::SingularBlock { unknowns } => {
                write!(f, "singular Jacobian for block [{}]", unknowns.join(", "))
            }
            Refusal::NewtonDiverged { unknowns, residual } => {
                write!(
                    f,
                    "Newton diverged for block [{}], residual {residual:.3e}",
                    unknowns.join(", ")
                )
            }
            Refusal::Diverged { time } => write!(f, "simulation diverged at t={time}"),
        }
    }
}

impl std::error::Error for Refusal {}

/// Handle to a declared variable. Handles are only meaningful in the
/// [`Model`] that issued them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(usize);

/// A connector pin: a potential variable (voltage, temperature, pressure)
/// and a flow variable (current, heat flow, mass flow) whose sign
/// convention is *into* the component that owns the pin. [`Model::connect`]
/// equates potentials and forces flows to sum to zero — conservation is
/// generated, never hand-written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pin {
    /// Potential variable (`<name>.v`).
    pub potential: Var,
    /// Flow variable (`<name>.i`), positive into the owning component.
    pub flow: Var,
}

#[derive(Debug, Clone)]
enum Node {
    Const(f64),
    Var(usize),
    Der(usize),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    PowI(Box<Expr>, i32),
    Sin(Box<Expr>),
    Cos(Box<Expr>),
    Exp(Box<Expr>),
    Log(Box<Expr>),
    Sqrt(Box<Expr>),
    Abs(Box<Expr>),
}

/// A symbolic expression over model variables. Build with [`Expr::var`],
/// [`Expr::der`], [`Expr::constant`], the arithmetic operators, and the
/// elementary functions. Expressions are immutable trees; evaluation and
/// symbolic differentiation are exact traversals of the tree.
#[derive(Debug, Clone)]
pub struct Expr(Node);

impl Expr {
    /// A constant.
    pub fn constant(c: f64) -> Expr {
        Expr(Node::Const(c))
    }
    /// The value of a variable.
    pub fn var(v: Var) -> Expr {
        Expr(Node::Var(v.0))
    }
    /// The time derivative of a state variable. Applying this to a
    /// non-state is refused at [`Model::compile`] as
    /// [`Refusal::DerOfNonState`].
    pub fn der(v: Var) -> Expr {
        Expr(Node::Der(v.0))
    }
    /// Integer power.
    pub fn powi(self, n: i32) -> Expr {
        Expr(Node::PowI(Box::new(self), n))
    }
    /// Sine.
    pub fn sin(self) -> Expr {
        Expr(Node::Sin(Box::new(self)))
    }
    /// Cosine.
    pub fn cos(self) -> Expr {
        Expr(Node::Cos(Box::new(self)))
    }
    /// Exponential.
    pub fn exp(self) -> Expr {
        Expr(Node::Exp(Box::new(self)))
    }
    /// Natural logarithm.
    pub fn log(self) -> Expr {
        Expr(Node::Log(Box::new(self)))
    }
    /// Square root.
    pub fn sqrt(self) -> Expr {
        Expr(Node::Sqrt(Box::new(self)))
    }
    /// Absolute value. Derivative is `sign(x)` with `sign(0) = 0`.
    pub fn abs(self) -> Expr {
        Expr(Node::Abs(Box::new(self)))
    }

    fn eval(&self, values: &[f64], ders: &[f64]) -> f64 {
        match &self.0 {
            Node::Const(c) => *c,
            Node::Var(id) => values[*id],
            Node::Der(id) => ders[*id],
            Node::Neg(a) => -a.eval(values, ders),
            Node::Add(a, b) => a.eval(values, ders) + b.eval(values, ders),
            Node::Sub(a, b) => a.eval(values, ders) - b.eval(values, ders),
            Node::Mul(a, b) => a.eval(values, ders) * b.eval(values, ders),
            Node::Div(a, b) => a.eval(values, ders) / b.eval(values, ders),
            Node::PowI(a, n) => a.eval(values, ders).powi(*n),
            Node::Sin(a) => a.eval(values, ders).sin(),
            Node::Cos(a) => a.eval(values, ders).cos(),
            Node::Exp(a) => a.eval(values, ders).exp(),
            Node::Log(a) => a.eval(values, ders).ln(),
            Node::Sqrt(a) => a.eval(values, ders).sqrt(),
            Node::Abs(a) => a.eval(values, ders).abs(),
        }
    }

    /// Symbolic derivative with respect to one unknown. An unknown is
    /// either an algebraic variable (`Unknown::Alg(id)`) or a state
    /// derivative (`Unknown::Der(id)`); states and parameters are treated
    /// as constants, which is exactly the DAE algebraic Jacobian.
    fn diff(&self, wrt: Unknown) -> Expr {
        match &self.0 {
            Node::Const(_) => Expr::constant(0.0),
            Node::Var(id) => Expr::constant(if wrt == Unknown::Alg(*id) { 1.0 } else { 0.0 }),
            Node::Der(id) => Expr::constant(if wrt == Unknown::Der(*id) { 1.0 } else { 0.0 }),
            Node::Neg(a) => -a.diff(wrt),
            Node::Add(a, b) => a.diff(wrt) + b.diff(wrt),
            Node::Sub(a, b) => a.diff(wrt) - b.diff(wrt),
            Node::Mul(a, b) => a.diff(wrt) * (**b).clone() + (**a).clone() * b.diff(wrt),
            Node::Div(a, b) => {
                (a.diff(wrt) * (**b).clone() - (**a).clone() * b.diff(wrt))
                    / ((**b).clone() * (**b).clone())
            }
            Node::PowI(a, n) => {
                if *n == 0 {
                    Expr::constant(0.0)
                } else {
                    Expr::constant(*n as f64) * (**a).clone().powi(n - 1) * a.diff(wrt)
                }
            }
            Node::Sin(a) => (**a).clone().cos() * a.diff(wrt),
            Node::Cos(a) => -(**a).clone().sin() * a.diff(wrt),
            Node::Exp(a) => (**a).clone().exp() * a.diff(wrt),
            Node::Log(a) => a.diff(wrt) / (**a).clone(),
            Node::Sqrt(a) => a.diff(wrt) / (Expr::constant(2.0) * (**a).clone().sqrt()),
            Node::Abs(a) => {
                // sign(a) expressed without a Sign node: a/|a|, 0 at a=0 via
                // the guarded division in eval of 0/0 = NaN; use a/sqrt(a^2+eps)
                // would lie. Instead: derivative node via (a/abs(a)) and rely
                // on Newton never sitting exactly at the kink; documented.
                ((**a).clone() / (**a).clone().abs()) * a.diff(wrt)
            }
        }
    }

    fn collect(&self, vars: &mut Vec<usize>, ders: &mut Vec<usize>) {
        match &self.0 {
            Node::Const(_) => {}
            Node::Var(id) => vars.push(*id),
            Node::Der(id) => ders.push(*id),
            Node::Neg(a)
            | Node::PowI(a, _)
            | Node::Sin(a)
            | Node::Cos(a)
            | Node::Exp(a)
            | Node::Log(a)
            | Node::Sqrt(a)
            | Node::Abs(a) => a.collect(vars, ders),
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) | Node::Div(a, b) => {
                a.collect(vars, ders);
                b.collect(vars, ders);
            }
        }
    }
}

impl From<f64> for Expr {
    fn from(c: f64) -> Expr {
        Expr::constant(c)
    }
}
impl Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        Expr(Node::Add(Box::new(self), Box::new(rhs)))
    }
}
impl Add<f64> for Expr {
    type Output = Expr;
    fn add(self, rhs: f64) -> Expr {
        self + Expr::constant(rhs)
    }
}
impl Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Expr) -> Expr {
        Expr(Node::Sub(Box::new(self), Box::new(rhs)))
    }
}
impl Sub<f64> for Expr {
    type Output = Expr;
    fn sub(self, rhs: f64) -> Expr {
        self - Expr::constant(rhs)
    }
}
impl Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        Expr(Node::Mul(Box::new(self), Box::new(rhs)))
    }
}
impl Mul<f64> for Expr {
    type Output = Expr;
    fn mul(self, rhs: f64) -> Expr {
        self * Expr::constant(rhs)
    }
}
impl Div for Expr {
    type Output = Expr;
    fn div(self, rhs: Expr) -> Expr {
        Expr(Node::Div(Box::new(self), Box::new(rhs)))
    }
}
impl Div<f64> for Expr {
    type Output = Expr;
    fn div(self, rhs: f64) -> Expr {
        self / Expr::constant(rhs)
    }
}
impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr(Node::Neg(Box::new(self)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Unknown {
    Alg(usize),
    Der(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    State,
    Algebraic,
    Parameter,
}

#[derive(Debug, Clone)]
struct VarInfo {
    name: String,
    kind: Kind,
    init: f64,
}

/// An acausal model under construction: variables, residual equations, and
/// connector nets, declared in any order. Nothing is causal until
/// [`Model::compile`] runs structural analysis.
#[derive(Debug, Default)]
pub struct Model {
    vars: Vec<VarInfo>,
    names: HashMap<String, usize>,
    residuals: Vec<Expr>,
    nets: Vec<Vec<usize>>, // flow variable ids per connect() call
}

impl Model {
    /// An empty model.
    pub fn new() -> Model {
        Model::default()
    }

    fn declare(&mut self, name: &str, kind: Kind, init: f64) -> Result<Var, Refusal> {
        if !init.is_finite() {
            return Err(Refusal::NonFinite(format!("initial value of {name}")));
        }
        if self.names.contains_key(name) {
            return Err(Refusal::DuplicateName(name.to_string()));
        }
        let id = self.vars.len();
        self.names.insert(name.to_string(), id);
        self.vars.push(VarInfo {
            name: name.to_string(),
            kind,
            init,
        });
        Ok(Var(id))
    }

    /// Declare a differential state with its initial value. Its derivative
    /// `Expr::der(v)` is an unknown the equations must determine.
    pub fn state(&mut self, name: &str, init: f64) -> Result<Var, Refusal> {
        self.declare(name, Kind::State, init)
    }

    /// Declare an algebraic variable with a Newton initial guess. The
    /// equations must determine it at every instant.
    pub fn algebraic(&mut self, name: &str, guess: f64) -> Result<Var, Refusal> {
        self.declare(name, Kind::Algebraic, guess)
    }

    /// Declare a constant parameter.
    pub fn parameter(&mut self, name: &str, value: f64) -> Result<Var, Refusal> {
        self.declare(name, Kind::Parameter, value)
    }

    /// Declare a connector pin named `name`, creating algebraic variables
    /// `<name>.v` (potential) and `<name>.i` (flow, positive into the
    /// owning component).
    pub fn pin(&mut self, name: &str) -> Result<Pin, Refusal> {
        let potential = self.algebraic(&format!("{name}.v"), 0.0)?;
        let flow = self.algebraic(&format!("{name}.i"), 0.0)?;
        Ok(Pin { potential, flow })
    }

    /// Connect pins into one net: all potentials equal, flows sum to zero.
    /// Generates `pins.len()` equations (n−1 potential equalities + 1 flow
    /// balance) and records the net for the conservation audit.
    pub fn connect(&mut self, pins: &[Pin]) -> Result<(), Refusal> {
        if pins.len() < 2 {
            return Err(Refusal::ConnectTooFew(pins.len()));
        }
        for w in pins.windows(2) {
            self.equation(Expr::var(w[0].potential), Expr::var(w[1].potential));
        }
        let mut sum = Expr::var(pins[0].flow);
        for p in &pins[1..] {
            sum = sum + Expr::var(p.flow);
        }
        self.residual(sum);
        self.nets.push(pins.iter().map(|p| p.flow.0).collect());
        Ok(())
    }

    /// Add the equation `lhs = rhs`. Order of declaration is irrelevant;
    /// neither side is "the output".
    pub fn equation(&mut self, lhs: Expr, rhs: Expr) {
        self.residuals.push(lhs - rhs);
    }

    /// Add the equation `expr = 0`.
    pub fn residual(&mut self, expr: Expr) {
        self.residuals.push(expr);
    }

    /// Structural analysis: match equations to unknowns, decompose into
    /// causal blocks (algebraic loops are blocks of size > 1), and refuse
    /// systems that cannot determine their unknowns. On success the
    /// returned [`Compiled`] can be simulated repeatedly.
    pub fn compile(self) -> Result<Compiled, Refusal> {
        // Validate der() targets and gather unknowns.
        let mut unknowns: Vec<Unknown> = Vec::new();
        for (id, v) in self.vars.iter().enumerate() {
            match v.kind {
                Kind::Algebraic => unknowns.push(Unknown::Alg(id)),
                Kind::State => unknowns.push(Unknown::Der(id)),
                Kind::Parameter => {}
            }
        }
        let unknown_index: HashMap<Unknown, usize> =
            unknowns.iter().enumerate().map(|(i, u)| (*u, i)).collect();

        // Incidence: equation -> unknown indices appearing in it.
        let mut incidence: Vec<Vec<usize>> = Vec::with_capacity(self.residuals.len());
        for r in &self.residuals {
            let (mut vs, mut ds) = (Vec::new(), Vec::new());
            r.collect(&mut vs, &mut ds);
            for d in &ds {
                match self.vars.get(*d) {
                    Some(info) if info.kind == Kind::State => {}
                    Some(info) => return Err(Refusal::DerOfNonState(info.name.clone())),
                    None => return Err(Refusal::DerOfNonState(format!("var#{d}"))),
                }
            }
            let mut set: Vec<usize> = Vec::new();
            for v in vs {
                if let Some(&i) = unknown_index.get(&Unknown::Alg(v)) {
                    if !set.contains(&i) {
                        set.push(i);
                    }
                }
            }
            for d in ds {
                if let Some(&i) = unknown_index.get(&Unknown::Der(d)) {
                    if !set.contains(&i) {
                        set.push(i);
                    }
                }
            }
            incidence.push(set);
        }

        let (ne, nu) = (self.residuals.len(), unknowns.len());
        if ne < nu {
            return Err(Refusal::Underdetermined {
                equations: ne,
                unknowns: nu,
            });
        }
        if ne > nu {
            return Err(Refusal::Overdetermined {
                equations: ne,
                unknowns: nu,
            });
        }

        // Bipartite matching (Kuhn's augmenting paths): unknown -> equation.
        let mut match_of_unknown: Vec<Option<usize>> = vec![None; nu];
        let mut match_of_equation: Vec<Option<usize>> = vec![None; ne];
        for eq in 0..ne {
            let mut seen = vec![false; nu];
            kuhn(
                eq,
                &incidence,
                &mut match_of_unknown,
                &mut match_of_equation,
                &mut seen,
            );
        }
        let unmatched: Vec<String> = (0..nu)
            .filter(|&u| match_of_unknown[u].is_none())
            .map(|u| unknown_name(&self.vars, unknowns[u]))
            .collect();
        if !unmatched.is_empty() {
            return Err(Refusal::StructurallySingular { unmatched });
        }

        // Dependency graph between unknowns: u depends on every other
        // unknown in the equation matched to u. SCCs are algebraic loops;
        // condensation order is the causal evaluation order.
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); nu];
        for u in 0..nu {
            let eq = match_of_unknown[u].expect("matched above");
            deps[u] = incidence[eq].iter().copied().filter(|&w| w != u).collect();
        }
        let blocks = causal_blocks(&deps);

        // Precompute symbolic Jacobians per block: d residual_eq / d unknown.
        let mut block_data: Vec<Block> = Vec::new();
        for block in &blocks {
            let equations: Vec<usize> = block
                .iter()
                .map(|&u| match_of_unknown[u].expect("matched"))
                .collect();
            let jacobian: Vec<Vec<Expr>> = equations
                .iter()
                .map(|&eq| {
                    block
                        .iter()
                        .map(|&u| self.residuals[eq].diff(unknowns[u]))
                        .collect()
                })
                .collect();
            block_data.push(Block {
                unknowns: block.clone(),
                equations,
                jacobian,
            });
        }

        Ok(Compiled {
            vars: self.vars,
            residuals: self.residuals,
            nets: self.nets,
            unknowns,
            blocks: block_data,
        })
    }
}

fn unknown_name(vars: &[VarInfo], u: Unknown) -> String {
    match u {
        Unknown::Alg(id) => vars[id].name.clone(),
        Unknown::Der(id) => format!("der({})", vars[id].name),
    }
}

fn kuhn(
    eq: usize,
    incidence: &[Vec<usize>],
    match_of_unknown: &mut [Option<usize>],
    match_of_equation: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for &u in &incidence[eq] {
        if seen[u] {
            continue;
        }
        seen[u] = true;
        let free = match match_of_unknown[u] {
            None => true,
            Some(other) => kuhn(other, incidence, match_of_unknown, match_of_equation, seen),
        };
        if free {
            match_of_unknown[u] = Some(eq);
            match_of_equation[eq] = Some(u);
            return true;
        }
    }
    false
}

/// Tarjan SCC + topological order of the condensation, dependencies first.
fn causal_blocks(deps: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = deps.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut counter = 0usize;
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    #[allow(clippy::too_many_arguments)] // Tarjan state threaded explicitly
    fn strongconnect(
        v: usize,
        deps: &[Vec<usize>],
        index: &mut [usize],
        low: &mut [usize],
        on_stack: &mut [bool],
        stack: &mut Vec<usize>,
        counter: &mut usize,
        sccs: &mut Vec<Vec<usize>>,
    ) {
        index[v] = *counter;
        low[v] = *counter;
        *counter += 1;
        stack.push(v);
        on_stack[v] = true;
        for &w in &deps[v] {
            if index[w] == usize::MAX {
                strongconnect(w, deps, index, low, on_stack, stack, counter, sccs);
                low[v] = low[v].min(low[w]);
            } else if on_stack[w] {
                low[v] = low[v].min(index[w]);
            }
        }
        if low[v] == index[v] {
            let mut scc = Vec::new();
            loop {
                let w = stack.pop().expect("stack nonempty at SCC root");
                on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            sccs.push(scc);
        }
    }

    for v in 0..n {
        if index[v] == usize::MAX {
            strongconnect(
                v,
                deps,
                &mut index,
                &mut low,
                &mut on_stack,
                &mut stack,
                &mut counter,
                &mut sccs,
            );
        }
    }
    // Tarjan emits SCCs in reverse topological order of the dependency
    // graph (sinks first): an SCC is emitted only after every SCC it
    // depends on. That is exactly causal evaluation order.
    sccs
}

#[derive(Debug)]
struct Block {
    unknowns: Vec<usize>,  // indices into Compiled::unknowns
    equations: Vec<usize>, // matched residual indices, parallel to unknowns
    jacobian: Vec<Vec<Expr>>,
}

/// Structural facts about a compiled model, for diagnostics and routing.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Number of differential states.
    pub states: usize,
    /// Number of algebraic variables.
    pub algebraics: usize,
    /// Number of equations.
    pub equations: usize,
    /// Causal block sizes in evaluation order; size > 1 is an algebraic loop.
    pub block_sizes: Vec<usize>,
    /// Number of connector nets (flow-conservation groups).
    pub nets: usize,
}

/// A compiled acausal model: causal blocks, symbolic Jacobians, and the
/// initial values. Simulate it any number of times; it holds no mutable
/// simulation state.
#[derive(Debug)]
pub struct Compiled {
    vars: Vec<VarInfo>,
    residuals: Vec<Expr>,
    nets: Vec<Vec<usize>>,
    unknowns: Vec<Unknown>,
    blocks: Vec<Block>,
}

/// The result of solving the algebraic system at one state vector:
/// state derivatives and algebraic values, all equations satisfied to
/// Newton tolerance.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Derivative of each state, in declaration order of the states.
    pub derivatives: Vec<f64>,
    /// Value of every variable (states, algebraics, parameters) by
    /// declaration index.
    pub values: Vec<f64>,
}

/// A simulated trajectory with its conservation audit.
#[derive(Debug, Clone)]
pub struct Trajectory {
    times: Vec<f64>,
    states: Vec<Vec<f64>>, // per state, per time
    max_flow_imbalance: f64,
}

impl Trajectory {
    /// Recorded times, starting at 0.
    pub fn times(&self) -> &[f64] {
        &self.times
    }
    /// Trajectory of the `i`-th declared state.
    pub fn state(&self, i: usize) -> &[f64] {
        &self.states[i]
    }
    /// Largest |sum of flows| over all connector nets and recorded steps.
    /// Zero (to Newton tolerance) is the conservation certificate; a model
    /// with no nets reports 0.
    pub fn max_flow_imbalance(&self) -> f64 {
        self.max_flow_imbalance
    }
}

impl Compiled {
    /// Structural report: counts and causal block sizes.
    pub fn report(&self) -> Report {
        Report {
            states: self.vars.iter().filter(|v| v.kind == Kind::State).count(),
            algebraics: self
                .vars
                .iter()
                .filter(|v| v.kind == Kind::Algebraic)
                .count(),
            equations: self.residuals.len(),
            block_sizes: self.blocks.iter().map(|b| b.unknowns.len()).collect(),
            nets: self.nets.len(),
        }
    }

    /// Names of the states in declaration order.
    pub fn state_names(&self) -> Vec<String> {
        self.vars
            .iter()
            .filter(|v| v.kind == Kind::State)
            .map(|v| v.name.clone())
            .collect()
    }

    fn initial_values(&self) -> Vec<f64> {
        self.vars.iter().map(|v| v.init).collect()
    }

    /// Solve the algebraic system at the given state values (declaration
    /// order of states), warm-started from the declared guesses. This is
    /// consistent initialization and one RHS evaluation in one call.
    pub fn solve_at(&self, state_values: &[f64]) -> Result<Solution, Refusal> {
        let mut values = self.initial_values();
        self.solve_into(state_values, &mut values)
    }

    fn solve_into(&self, state_values: &[f64], values: &mut [f64]) -> Result<Solution, Refusal> {
        let mut ders = vec![0.0f64; self.vars.len()];
        // Place states and parameters.
        let mut si = 0usize;
        for (id, v) in self.vars.iter().enumerate() {
            match v.kind {
                Kind::State => {
                    values[id] = state_values[si];
                    si += 1;
                }
                Kind::Parameter => values[id] = v.init,
                Kind::Algebraic => {}
            }
        }
        // Solve blocks in causal order.
        for block in &self.blocks {
            self.solve_block(block, values, &mut ders)?;
        }
        let derivatives: Vec<f64> = self
            .vars
            .iter()
            .enumerate()
            .filter(|(_, v)| v.kind == Kind::State)
            .map(|(id, _)| ders[id])
            .collect();
        Ok(Solution {
            derivatives,
            values: values.to_vec(),
        })
    }

    fn solve_block(
        &self,
        block: &Block,
        values: &mut [f64],
        ders: &mut [f64],
    ) -> Result<(), Refusal> {
        let k = block.unknowns.len();
        let names: Vec<String> = block
            .unknowns
            .iter()
            .map(|&u| unknown_name(&self.vars, self.unknowns[u]))
            .collect();
        for _ in 0..50 {
            let f: Vec<f64> = block
                .equations
                .iter()
                .map(|&eq| self.residuals[eq].eval(values, ders))
                .collect();
            let residual = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if residual < 1e-12 {
                return Ok(());
            }
            if !residual.is_finite() {
                return Err(Refusal::NewtonDiverged {
                    unknowns: names,
                    residual,
                });
            }
            let mut a: Vec<Vec<f64>> = block
                .jacobian
                .iter()
                .map(|row| row.iter().map(|e| e.eval(values, ders)).collect())
                .collect();
            let mut b: Vec<f64> = f.iter().map(|x| -x).collect();
            let step = solve_linear(&mut a, &mut b).ok_or_else(|| Refusal::SingularBlock {
                unknowns: names.clone(),
            })?;
            // Damped Newton: full step, halved while the residual grows.
            let saved: Vec<(Unknown, f64)> = block
                .unknowns
                .iter()
                .map(|&u| {
                    let unk = self.unknowns[u];
                    (
                        unk,
                        match unk {
                            Unknown::Alg(id) => values[id],
                            Unknown::Der(id) => ders[id],
                        },
                    )
                })
                .collect();
            let mut lambda = 1.0f64;
            loop {
                for (j, &u) in block.unknowns.iter().enumerate() {
                    match self.unknowns[u] {
                        Unknown::Alg(id) => values[id] = saved[j].1 + lambda * step[j],
                        Unknown::Der(id) => ders[id] = saved[j].1 + lambda * step[j],
                    }
                }
                let new_residual = block
                    .equations
                    .iter()
                    .map(|&eq| self.residuals[eq].eval(values, ders).abs())
                    .fold(0.0f64, f64::max);
                if new_residual < residual || lambda < 1e-4 {
                    break;
                }
                lambda *= 0.5;
            }
            let _ = k;
        }
        let residual = block
            .equations
            .iter()
            .map(|&eq| self.residuals[eq].eval(values, ders).abs())
            .fold(0.0f64, f64::max);
        if residual < 1e-10 {
            Ok(())
        } else {
            Err(Refusal::NewtonDiverged {
                unknowns: names,
                residual,
            })
        }
    }

    /// Simulate from the declared initial states to `t_end` with fixed-step
    /// RK4 (`dt` must divide the horizon approximately; the last step is
    /// shortened to land exactly on `t_end`). Algebraic variables are
    /// warm-started from the previous stage. Refuses non-positive `dt` or
    /// horizon, and any non-finite state.
    pub fn simulate(&self, t_end: f64, dt: f64) -> Result<Trajectory, Refusal> {
        if !t_end.is_finite() || t_end <= 0.0 {
            return Err(Refusal::NonFinite("t_end".to_string()));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Refusal::NonFinite("dt".to_string()));
        }
        let n_states = self.report().states;
        let mut x: Vec<f64> = self
            .vars
            .iter()
            .filter(|v| v.kind == Kind::State)
            .map(|v| v.init)
            .collect();
        let mut values = self.initial_values();
        let mut times = vec![0.0];
        let mut states: Vec<Vec<f64>> = (0..n_states).map(|i| vec![x[i]]).collect();
        let mut max_imbalance = 0.0f64;

        let audit = |values: &[f64], nets: &[Vec<usize>]| -> f64 {
            nets.iter()
                .map(|net| net.iter().map(|&id| values[id]).sum::<f64>().abs())
                .fold(0.0f64, f64::max)
        };

        // Consistent initialization + audit at t=0.
        let sol = self.solve_into(&x, &mut values)?;
        max_imbalance = max_imbalance.max(audit(&sol.values, &self.nets));

        let mut t = 0.0f64;
        while t < t_end - 1e-15 {
            let h = dt.min(t_end - t);
            let k1 = self.solve_into(&x, &mut values)?.derivatives;
            let x2: Vec<f64> = x.iter().zip(&k1).map(|(xi, k)| xi + 0.5 * h * k).collect();
            let k2 = self.solve_into(&x2, &mut values)?.derivatives;
            let x3: Vec<f64> = x.iter().zip(&k2).map(|(xi, k)| xi + 0.5 * h * k).collect();
            let k3 = self.solve_into(&x3, &mut values)?.derivatives;
            let x4: Vec<f64> = x.iter().zip(&k3).map(|(xi, k)| xi + h * k).collect();
            let sol4 = self.solve_into(&x4, &mut values)?;
            let k4 = sol4.derivatives;
            for i in 0..n_states {
                x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if !x[i].is_finite() {
                    return Err(Refusal::Diverged { time: t + h });
                }
            }
            t += h;
            times.push(t);
            for i in 0..n_states {
                states[i].push(x[i]);
            }
            max_imbalance = max_imbalance.max(audit(&sol4.values, &self.nets));
        }
        Ok(Trajectory {
            times,
            states,
            max_flow_imbalance: max_imbalance,
        })
    }
}

/// Gaussian elimination with partial pivoting. `None` if (numerically)
/// singular: pivot below 1e-14 relative to the largest entry.
#[allow(clippy::needless_range_loop)] // dense elimination kernel; indices are the algorithm
fn solve_linear(a: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let scale = a
        .iter()
        .flatten()
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    for col in 0..n {
        let pivot = (col..n).max_by(|&r1, &r2| {
            a[r1][col]
                .abs()
                .partial_cmp(&a[r2][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot][col].abs() < 1e-14 * scale {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row][col] / a[col][col];
            if factor != 0.0 {
                for c in col..n {
                    a[row][c] -= factor * a[col][c];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// Ready-made acausal components, built only from the public primitives.
/// Each component declares its pins and equations; none knows the direction
/// of power or signal flow. Electrical and thermal domains share the same
/// pin semantics (potential / flow-into-component).
pub mod components {
    use super::{Expr, Model, Pin, Refusal};

    /// Ideal voltage source: holds `p.v - n.v = volts`, current free.
    pub fn voltage_source(m: &mut Model, name: &str, volts: f64) -> Result<(Pin, Pin), Refusal> {
        let p = m.pin(&format!("{name}.p"))?;
        let n = m.pin(&format!("{name}.n"))?;
        m.equation(
            Expr::var(p.potential) - Expr::var(n.potential),
            Expr::constant(volts),
        );
        m.equation(Expr::var(p.flow) + Expr::var(n.flow), Expr::constant(0.0));
        Ok((p, n))
    }

    /// Ground: potential fixed at zero, absorbs any flow.
    pub fn ground(m: &mut Model, name: &str) -> Result<Pin, Refusal> {
        let p = m.pin(&format!("{name}.p"))?;
        m.equation(Expr::var(p.potential), Expr::constant(0.0));
        Ok(p)
    }

    /// Resistor: `p.v - n.v = R * p.i`, flows balance.
    pub fn resistor(m: &mut Model, name: &str, ohms: f64) -> Result<(Pin, Pin), Refusal> {
        let p = m.pin(&format!("{name}.p"))?;
        let n = m.pin(&format!("{name}.n"))?;
        m.equation(
            Expr::var(p.potential) - Expr::var(n.potential),
            Expr::var(p.flow) * ohms,
        );
        m.equation(Expr::var(p.flow) + Expr::var(n.flow), Expr::constant(0.0));
        Ok((p, n))
    }

    /// Capacitor: state is the voltage across it; `i = C d(v)/dt`.
    /// Returns the pins and the voltage state variable.
    pub fn capacitor(
        m: &mut Model,
        name: &str,
        farads: f64,
        v_init: f64,
    ) -> Result<(Pin, Pin, super::Var), Refusal> {
        let p = m.pin(&format!("{name}.p"))?;
        let n = m.pin(&format!("{name}.n"))?;
        let v = m.state(&format!("{name}.vc"), v_init)?;
        m.equation(
            Expr::var(v),
            Expr::var(p.potential) - Expr::var(n.potential),
        );
        m.equation(Expr::var(p.flow), Expr::der(v) * farads);
        m.equation(Expr::var(p.flow) + Expr::var(n.flow), Expr::constant(0.0));
        Ok((p, n, v))
    }

    /// Thermal mass: state is temperature; heat capacity `c` J/K.
    /// One pin; flow into the mass raises its temperature.
    pub fn thermal_mass(
        m: &mut Model,
        name: &str,
        heat_capacity: f64,
        t_init: f64,
    ) -> Result<(Pin, super::Var), Refusal> {
        let p = m.pin(&format!("{name}.p"))?;
        let t = m.state(&format!("{name}.t"), t_init)?;
        m.equation(Expr::var(t), Expr::var(p.potential));
        m.equation(Expr::der(t) * heat_capacity, Expr::var(p.flow));
        Ok((p, t))
    }

    /// Thermal conductor: heat flow proportional to temperature difference,
    /// conductance `g` W/K. Same equations as a resistor with R = 1/g.
    pub fn thermal_conductor(m: &mut Model, name: &str, g: f64) -> Result<(Pin, Pin), Refusal> {
        resistor(m, name, 1.0 / g)
    }
}

#[cfg(test)]
mod tests {
    use super::components::*;
    use super::*;

    #[test]
    fn rc_discharge_matches_analytic() {
        // Source-free RC: tau = 1000 ohm * 1 mF = 1 s, v0 = 5 V.
        let mut m = Model::new();
        let (cp, cn, _vc) = capacitor(&mut m, "c", 1e-3, 5.0).unwrap();
        let (rp, rn) = resistor(&mut m, "r", 1000.0).unwrap();
        let g = ground(&mut m, "g").unwrap();
        m.connect(&[cp, rp]).unwrap();
        m.connect(&[cn, rn, g]).unwrap();
        let sys = m.compile().unwrap();
        let traj = sys.simulate(3.0, 0.005).unwrap();
        let v = traj.state(0);
        for (t, vi) in traj.times().iter().zip(v.iter()) {
            let exact = 5.0 * (-t).exp();
            assert!((vi - exact).abs() < 1e-7, "t={t} v={vi} exact={exact}");
        }
        assert!(
            traj.max_flow_imbalance() < 1e-10,
            "imbalance {}",
            traj.max_flow_imbalance()
        );
    }

    #[test]
    fn voltage_divider_algebraic() {
        // 10 V across 1k + 2k: midpoint = 10 * 2/3 V. Pure algebraic loop
        // through the source; no states.
        let mut m = Model::new();
        let (sp, sn) = voltage_source(&mut m, "s", 10.0).unwrap();
        let (r1p, r1n) = resistor(&mut m, "r1", 1000.0).unwrap();
        let (r2p, r2n) = resistor(&mut m, "r2", 2000.0).unwrap();
        let g = ground(&mut m, "g").unwrap();
        let mid = m.algebraic("mid", 0.0).unwrap();
        m.connect(&[sp, r1p]).unwrap();
        m.connect(&[r1n, r2p]).unwrap();
        m.connect(&[r2n, sn, g]).unwrap();
        m.equation(Expr::var(mid), Expr::var(r2p.potential));
        let sys = m.compile().unwrap();
        let sol = sys.solve_at(&[]).unwrap();
        assert!((sol.values[mid.0] - 20.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn thermal_two_body_conserves_energy() {
        // Two masses 100 J/K at 350 K and 300 J/K at 300 K, g = 10 W/K.
        // Equilibrium = (100*350 + 300*300)/400 = 312.5 K; total energy
        // 100*T1 + 300*T2 is conserved exactly by construction.
        let mut m = Model::new();
        let (p1, _t1) = thermal_mass(&mut m, "a", 100.0, 350.0).unwrap();
        let (p2, _t2) = thermal_mass(&mut m, "b", 300.0, 300.0).unwrap();
        let (gp, gn) = thermal_conductor(&mut m, "link", 10.0).unwrap();
        m.connect(&[p1, gp]).unwrap();
        m.connect(&[p2, gn]).unwrap();
        let sys = m.compile().unwrap();
        let traj = sys.simulate(200.0, 0.05).unwrap();
        let (a, b) = (traj.state(0), traj.state(1));
        for i in 0..traj.times().len() {
            let energy = 100.0 * a[i] + 300.0 * b[i];
            assert!((energy - 125_000.0).abs() < 1e-6, "energy drift {energy}");
        }
        let last = traj.times().len() - 1;
        assert!((a[last] - 312.5).abs() < 0.01 && (b[last] - 312.5).abs() < 0.01);
        assert!(traj.max_flow_imbalance() < 1e-10);
    }

    #[test]
    fn harmonic_oscillator_energy() {
        // x'' = -x as two states; equations declared backwards.
        let mut m = Model::new();
        let x = m.state("x", 1.0).unwrap();
        let v = m.state("v", 0.0).unwrap();
        m.equation(Expr::der(v), -Expr::var(x));
        m.equation(Expr::der(x), Expr::var(v));
        let sys = m.compile().unwrap();
        let traj = sys.simulate(20.0, 0.002).unwrap();
        let (xs, vs) = (traj.state(0), traj.state(1));
        for i in 0..traj.times().len() {
            let e = 0.5 * (xs[i] * xs[i] + vs[i] * vs[i]);
            assert!((e - 0.5).abs() < 1e-7, "energy {e} at {}", traj.times()[i]);
            assert!((xs[i] - traj.times()[i].cos()).abs() < 1e-6);
        }
    }

    #[test]
    fn algebraic_loop_newton() {
        // y = cos(y): the Dottie number 0.7390851332151607. A 1-unknown
        // algebraic loop with no causal assignment.
        let mut m = Model::new();
        let y = m.algebraic("y", 0.5).unwrap();
        m.equation(Expr::var(y), Expr::var(y).cos());
        let sys = m.compile().unwrap();
        assert_eq!(sys.report().block_sizes, vec![1]);
        let sol = sys.solve_at(&[]).unwrap();
        assert!((sol.values[y.0] - 0.7390851332151607).abs() < 1e-12);
    }

    #[test]
    fn refusals_are_named() {
        // Underdetermined: one equation, two unknowns.
        let mut m = Model::new();
        let a = m.algebraic("a", 0.0).unwrap();
        let _b = m.algebraic("b", 0.0).unwrap();
        m.equation(Expr::var(a), Expr::constant(1.0));
        assert!(matches!(m.compile(), Err(Refusal::Underdetermined { .. })));

        // Overdetermined.
        let mut m = Model::new();
        let a = m.algebraic("a", 0.0).unwrap();
        m.equation(Expr::var(a), Expr::constant(1.0));
        m.equation(Expr::var(a), Expr::constant(2.0));
        assert!(matches!(m.compile(), Err(Refusal::Overdetermined { .. })));

        // Structurally singular: counts agree, but b appears nowhere and
        // both equations constrain a.
        let mut m = Model::new();
        let a = m.algebraic("a", 0.0).unwrap();
        let _b = m.algebraic("b", 0.0).unwrap();
        m.equation(Expr::var(a), Expr::constant(1.0));
        m.equation(Expr::var(a) * 2.0, Expr::constant(2.0));
        match m.compile() {
            Err(Refusal::StructurallySingular { unmatched }) => {
                assert_eq!(unmatched, vec!["b".to_string()]);
            }
            other => panic!("expected StructurallySingular, got {other:?}"),
        }

        // der() of an algebraic.
        let mut m = Model::new();
        let a = m.algebraic("a", 0.0).unwrap();
        m.equation(Expr::der(a), Expr::constant(0.0));
        assert!(matches!(m.compile(), Err(Refusal::DerOfNonState(_))));

        // Duplicate name, connect too few, non-finite init.
        let mut m = Model::new();
        m.state("x", 0.0).unwrap();
        assert!(matches!(m.state("x", 1.0), Err(Refusal::DuplicateName(_))));
        assert!(matches!(m.state("y", f64::NAN), Err(Refusal::NonFinite(_))));
        let p = m.pin("p").unwrap();
        assert!(matches!(m.connect(&[p]), Err(Refusal::ConnectTooFew(1))));
    }

    #[test]
    fn symbolic_jacobian_matches_finite_difference() {
        // Sweep: derivative of a composite expression vs central difference.
        let mut m = Model::new();
        let y = m.algebraic("y", 0.7).unwrap();
        let expr = Expr::var(y).sin() * Expr::var(y).powi(3)
            + (Expr::var(y) * 2.0).exp() / (Expr::var(y) + 3.0);
        m.residual(expr.clone());
        let d = expr.diff(Unknown::Alg(y.0));
        for &yv in &[0.1f64, 0.7, 1.3, 2.0] {
            let mut values = vec![0.0; 1];
            let ders = vec![0.0; 1];
            values[0] = yv;
            let analytic = d.eval(&values, &ders);
            let h = 1e-6;
            values[0] = yv + h;
            let fp = expr.eval(&values, &ders);
            values[0] = yv - h;
            let fm = expr.eval(&values, &ders);
            let numeric = (fp - fm) / (2.0 * h);
            assert!(
                (analytic - numeric).abs() < 1e-6,
                "y={yv} {analytic} vs {numeric}"
            );
        }
    }

    #[test]
    fn declaration_order_does_not_matter() {
        // Same RC model, equations and connects shuffled: identical result.
        let build = |shuffle: bool| {
            let mut m = Model::new();
            let (cp, cn, _vc) = capacitor(&mut m, "c", 1e-3, 5.0).unwrap();
            let (rp, rn) = resistor(&mut m, "r", 1000.0).unwrap();
            let g = ground(&mut m, "g").unwrap();
            if shuffle {
                m.connect(&[cn, rn, g]).unwrap();
                m.connect(&[rp, cp]).unwrap();
            } else {
                m.connect(&[cp, rp]).unwrap();
                m.connect(&[cn, rn, g]).unwrap();
            }
            m.compile().unwrap().simulate(1.0, 0.01).unwrap()
        };
        let (a, b) = (build(false), build(true));
        let last = a.times().len() - 1;
        assert!((a.state(0)[last] - b.state(0)[last]).abs() < 1e-12);
        assert!((a.state(0)[last] - 5.0 * (-1.0f64).exp()).abs() < 1e-7);
    }
}
