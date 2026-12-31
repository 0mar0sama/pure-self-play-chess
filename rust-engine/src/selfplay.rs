//! Parallel self-play with the 2026-12-23 review fixes (Omar approved
//! "fix all"). Purity unchanged: no human games, no opening book, no
//! Stockfish labels, no hand-written evaluation. All learning signal
//! still comes from self-play outcomes + search visit distributions.
//!
//! What changed vs the old recipe, and why (review:
//! goals/pure-self-play-chess-engine/files/codebase-review-2026-12-23.md):
//! AlphaZero constants copied without AlphaZero scale (800 sims /
//! 40M params / 44M games) created a self-confirming loop at 64-128
//! sims with a 328k-param net. So:
//! - c_puct 1.5 -> 0.8 (CLI `--c-puct`), FPU Q=0 -> parent Q - 0.2
//!   (see mcts::child_q), Dirichlet fraction 0.25 -> 0.1
//!   (`--dirichlet-fraction`), temperature plies 30 -> 20
//!   (`--temperature-plies`). Exploration was stacked 3-deep; each
//!   layer is now smaller.
//! - Forced playouts: budget 24 uniform-random -> budget 12 at 128
//!   sims (`--forced-budget`), quota-shaped hybrid selection with a
//!   uniform mate-hunting floor (see plan_forced_playouts). Policy
//!   target pruning unchanged: forced visits earn no target mass.
//! - Delta targets: policy target, temperature/argmax move choice,
//!   and the resignation root value are computed from FRESH visits
//!   only (snapshot at root init, after tree-reuse advance), not
//!   carried visits from the opponent's search (~43% stale in the
//!   review's example). Forced backups are also excluded from the
//!   resignation value. See fresh_root_value / pruned_delta_visits.
//! - No-resign calibration: 10% of games (`--no-resign-fraction`,
//!   deterministic by seed + game index) have resignation disabled;
//!   would-have-resigned is logged with the final outcome so the
//!   resign threshold can be calibrated (AlphaZero did the same).
//!   Fixed-v5: -0.95 sustained 8 own moves (was -0.9 x 5; 16%
//!   false-positive resigns in calibration games).
//! - Opponent pool: with `--pool-model`, 15% of games
//!   (`--pool-fraction`, fixed-v4) one color is played by a pool
//!   network (anchor against latest-vs-latest cycling, lag ~3,000
//!   games).  BOTH sides' positions are recorded; pool-side
//!   examples carry policy_weight=0, value_weight=1 (value-only),
//!   fixing the recorded-side value-label bias (deep review F4)
//!   without teaching imitation of the older net.  The pool side
//!   is exempt from resigning (F11).  See set_pool_evaluator.
//! - Winning-threefold logging: threefold terminations where the
//!   last root value had |value| > 0.5 are counted in the summary.
//! - Repetition input planes: plane 18 = position (root and every
//!   search leaf, game history + tree path) is its 2nd occurrence;
//!   plane 19 = side to move can claim a draw (fixed-v5; was 3rd
//!   occurrence in fixed-v4, dead by construction).  Claimable
//!   nodes are exact-draw search terminals and the final claimable
//!   game position is recorded value-only so plane 19 trains.
//! - Instrumentation: carried-visit fraction and prior-vs-visit KL
//!   means over recorded searches (SelfPlayStats).
//! - v6 slice A (review v4 findings 6/7): EVERY terminal final
//!   position (checkmate/stalemate/insufficient/claimable/other
//!   draws) and the resign root are recorded value-only with exact
//!   labels (policy_weight 0, root_q invalid); pre-v6 only
//!   claimable draws were, so value never saw checkmated
//!   side-to-move labeled -1.  Pool-side root_q is recorded
//!   invalid (it was the lagged pool net's value, blended into the
//!   current net's target).  max_plies adjudication is not a chess
//!   terminal and records no extra example.
//! - v6 (review v4 findings 4/5/8/10/12): fresh-root FPU anchored
//!   at the net's root value (Node::fpu_anchor; pool plies and ply
//!   0 no longer search with unvisited Q = -0.2); forced quota
//!   ranked by clean base prior instead of Dirichlet-noised prior
//!   (budget/floor/pruning unchanged, no prior gate yet);
//!   delta-vs-total/Q argmax disagreement and forced-revisit
//!   instrumentation in SelfPlayStats; evaluator legal-move
//!   pass-through + legal-only logits validation; history
//!   take/truncate instead of clone per simulation; opt-in
//!   shared-queue worker refill (play_games_queued, CLI
//!   --dynamic-queue, default off -- recipe-guarded).
//!
//! Unchanged mechanics: continuous refill (finished games replaced
//! immediately so the pending-leaf batch stays full, 6 workers x 17
//! parallel in training), per-ply root init + fresh Dirichlet noise,
//! `simulations` rounds of one leaf selection per active game with
//! pending leaves evaluated together, resignation at ply >= 40 when
//! root value < -0.95 for 8 of that side's own moves, example per
//! recorded ply, temperature 1.0 sampling then argmax, tree reuse
//! (except pool games, see below), claim_draw=True outcomes,
//! max_plies=256 draw, example results +1/-1/0 from the example
//! player's perspective. No random opening plies, no draw contempt,
//! no prior floor.

use shakmaty::{Chess, Color, Move, Position};

use crate::evaluator::{validate_priors_value, BatchEvaluator};
use crate::history::{
    entry_after, game_outcome, repetition_state, search_terminal_value,
    HistEntry, RepetitionState,
};
use crate::mcts::{add_dirichlet_noise, select_child, Node};
use crate::rng::Rng;
use crate::{
    encode_board_with_state, encode_move, legal_moves_python_order,
    INPUT_PLANES,
};

#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    pub simulations: u32,
    pub c_puct: f32,
    /// FPU reduction: unvisited child Q = parent Q - fpu_reduction.
    pub fpu_reduction: f32,
    pub dirichlet_alpha: f64,
    pub dirichlet_fraction: f32,
    pub temperature: f64,
    pub temperature_plies: u32,
    pub random_opening_plies: u32,
    pub max_plies: u32,
    pub draw_contempt: f32,
    /// Negative enables resignation (root value below this); >= 0 disables.
    pub resign_value: f32,
    pub resign_plies: u32,
    pub resign_min_ply: u32,
    /// KataGo-style forced root playouts (hybrid quota+uniform).
    pub forced_playouts: bool,
    /// Max forced simulations per search (1 visit per forced move).
    pub forced_budget: u32,
    /// Of the forced budget, how many slots are filled uniformly at
    /// random from the remaining zero-visit moves (mate hunting);
    /// the rest are quota-ranked. See plan_forced_playouts.
    pub forced_uniform_floor: u32,
    /// Fraction of games with resignation disabled (calibration).
    pub no_resign_fraction: f32,
    /// Fraction of games played against the pool network, when a
    /// pool evaluator is set. Ignored when no pool evaluator exists.
    pub pool_fraction: f32,
    /// Meaning of input plane 19.  Only the fixed-v5 semantics is
    /// implemented; validate() rejects anything else so a caller
    /// cannot record a semantics the encoder does not produce.
    pub plane19_semantics: String,
}

/// The one plane-19 semantics this engine encodes (fixed-v5):
/// 1.0 iff the side to move can claim a draw now.
pub const PLANE19_SEMANTICS: &str = "claimable_draw_indicator";

impl Default for SelfPlayConfig {
    /// The post-review training recipe (128 sims).
    fn default() -> Self {
        SelfPlayConfig {
            simulations: 128,
            c_puct: 0.8,
            fpu_reduction: 0.2,
            dirichlet_alpha: 0.3,
            dirichlet_fraction: 0.1,
            temperature: 1.0,
            temperature_plies: 20,
            random_opening_plies: 0,
            max_plies: 256,
            draw_contempt: 0.0,
            resign_value: -0.95,
            resign_plies: 8,
            resign_min_ply: 40,
            forced_playouts: true,
            forced_budget: 12,
            forced_uniform_floor: 4,
            no_resign_fraction: 0.1,
            pool_fraction: 0.15,
            plane19_semantics: PLANE19_SEMANTICS.to_string(),
        }
    }
}

impl SelfPlayConfig {
    /// Fail-loud config validation (review: degenerate configs failed
    /// silently). The CLI turns Err into a nonzero exit; library
    /// construction panics with the same message.
    pub fn validate(&self) -> Result<(), String> {
        let frac = |name: &str, v: f32| -> Result<(), String> {
            if v.is_finite() && (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be in [0, 1], got {v}"))
            }
        };
        if self.simulations < 1 {
            return Err(format!("simulations must be >= 1, got {}", self.simulations));
        }
        if self.forced_budget > self.simulations {
            return Err(format!(
                "forced_budget ({}) must be <= simulations ({})",
                self.forced_budget, self.simulations
            ));
        }
        if self.forced_uniform_floor > self.forced_budget {
            return Err(format!(
                "forced_uniform_floor ({}) must be <= forced_budget ({})",
                self.forced_uniform_floor, self.forced_budget
            ));
        }
        if !self.c_puct.is_finite() || self.c_puct <= 0.0 {
            return Err(format!("c_puct must be finite and > 0, got {}", self.c_puct));
        }
        if !self.fpu_reduction.is_finite() || self.fpu_reduction < 0.0 {
            return Err(format!(
                "fpu_reduction must be finite and >= 0, got {}",
                self.fpu_reduction
            ));
        }
        frac("dirichlet_fraction", self.dirichlet_fraction)?;
        frac("no_resign_fraction", self.no_resign_fraction)?;
        frac("pool_fraction", self.pool_fraction)?;
        if !self.dirichlet_alpha.is_finite() || self.dirichlet_alpha <= 0.0 {
            return Err(format!(
                "dirichlet_alpha must be finite and > 0, got {}",
                self.dirichlet_alpha
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be finite and >= 0, got {}",
                self.temperature
            ));
        }
        if self.max_plies < 1 {
            return Err(format!("max_plies must be >= 1, got {}", self.max_plies));
        }
        if self.resign_plies < 1 {
            return Err(format!("resign_plies must be >= 1, got {}", self.resign_plies));
        }
        if !self.resign_value.is_finite()
            || self.resign_value < -1.0
            || self.resign_value > 1.0
        {
            return Err(format!(
                "resign_value must be in [-1, 1] (negative enables, >= 0 disables), got {}",
                self.resign_value
            ));
        }
        if self.plane19_semantics != PLANE19_SEMANTICS {
            return Err(format!(
                "plane19_semantics must be {PLANE19_SEMANTICS:?} (the only \
                 semantics this engine encodes), got {:?}",
                self.plane19_semantics
            ));
        }
        if !self.draw_contempt.is_finite() || self.draw_contempt.abs() > 1.0 {
            return Err(format!(
                "draw_contempt must be finite with |value| <= 1, got {}",
                self.draw_contempt
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainingExample {
    /// 20x8x8 planes, side-to-move perspective (f32, as Python
    /// before replay quantization; planes 18/19 = repetition).
    pub planes: [f32; INPUT_PLANES * 64],
    pub policy_indices: Vec<i64>,
    pub policy_probabilities: Vec<f32>,
    pub player: Color,
    pub result: f32,
    /// Loss weights (fixed-v4): pool-side examples are value-only
    /// (policy 0, value 1); current-net examples are 1/1.
    pub policy_weight: f32,
    pub value_weight: f32,
    /// Fresh root search value at recording time (side-to-move
    /// perspective) for a later lambda-blend target; valid flag
    /// false when no fresh non-forced sims existed.
    pub root_q: f32,
    pub root_q_valid: bool,
}

#[derive(Clone, Debug)]
pub struct SelfPlayGame {
    pub examples: Vec<TrainingExample>,
    /// From White's perspective: 1, 0, or -1.
    pub result: f32,
    pub plies: u32,
    pub termination: String,
    /// This game was a no-resign calibration game.
    pub no_resign: bool,
    /// In a no-resign game, the resignation rule would have fired.
    pub would_have_resigned: bool,
    /// First side that would have resigned (no-resign games only).
    pub would_resigner: Option<Color>,
    /// This game was played against the pool network.
    pub pool_game: bool,
    /// Color played by the pool network (current net played the other).
    pub pool_color: Option<Color>,
    /// Fresh root value (side-to-move perspective) at the last
    /// searched ply before the game ended, if any.
    pub last_root_value: Option<f32>,
    /// Threefold termination with |last_root_value| > 0.5.
    pub winning_threefold: bool,
    /// Pool side would have resigned but is exempt (fixed-v4 F11).
    pub pool_would_resign: bool,
    /// Side that resigned, if termination == "resignation".
    pub resigned_by: Option<Color>,
}

/// Instrumentation over recorded (current-net) searches.
#[derive(Clone, Copy, Debug, Default)]
pub struct SelfPlayStats {
    pub recorded_searches: u64,
    pub carried_fraction_sum: f64,
    pub prior_visit_kl_sum: f64,
    /// v6 (review v4 findings 4/8): searches where delta
    /// instrumentation ran (pruned delta visits non-empty; the
    /// denominator for the disagreement rates below).
    pub delta_instrumented_searches: u64,
    /// Of those, searches with carried visits > 0 (delta-vs-total
    /// disagreement is only possible there).
    pub searches_with_carried: u64,
    /// Argmax(pruned delta visits) != argmax(pruned total visits):
    /// the move the delta target picks is not the move total
    /// visits would have picked.
    pub delta_total_disagreements: u64,
    /// Argmax(pruned delta visits) != argmax(total Q, forced
    /// backups excluded): visit allocation and value disagree.
    pub delta_q_disagreements: u64,
    /// Forced root moves this chunk and how many PUCT revisited
    /// beyond the forced visit (pruned delta visits > 0).  A low
    /// revisit rate means the forced budget is mostly buying
    /// one-visit junk checks; a high rate means it is finding
    /// moves search then exploits.
    pub forced_moves: u64,
    pub forced_revisited_moves: u64,
    /// Extra (non-forced) delta visits landing on forced moves.
    pub forced_revisit_extra_visits: u64,
}

impl SelfPlayStats {
    pub fn merge(&mut self, other: &SelfPlayStats) {
        self.recorded_searches += other.recorded_searches;
        self.carried_fraction_sum += other.carried_fraction_sum;
        self.prior_visit_kl_sum += other.prior_visit_kl_sum;
        self.delta_instrumented_searches += other.delta_instrumented_searches;
        self.searches_with_carried += other.searches_with_carried;
        self.delta_total_disagreements += other.delta_total_disagreements;
        self.delta_q_disagreements += other.delta_q_disagreements;
        self.forced_moves += other.forced_moves;
        self.forced_revisited_moves += other.forced_revisited_moves;
        self.forced_revisit_extra_visits += other.forced_revisit_extra_visits;
    }
    fn rate(numerator: u64, denominator: u64) -> f64 {
        if denominator == 0 {
            0.0
        } else {
            numerator as f64 / denominator as f64
        }
    }
    /// Delta-vs-total argmax disagreement rate over searches with
    /// carried visits (the only searches where it can happen).
    pub fn delta_total_disagreement_rate(&self) -> f64 {
        Self::rate(self.delta_total_disagreements, self.searches_with_carried)
    }
    /// Delta-vs-Q argmax disagreement rate over instrumented
    /// searches.
    pub fn delta_q_disagreement_rate(&self) -> f64 {
        Self::rate(self.delta_q_disagreements, self.delta_instrumented_searches)
    }
    /// Fraction of forced moves PUCT revisited on its own.
    pub fn forced_revisit_rate(&self) -> f64 {
        Self::rate(self.forced_revisited_moves, self.forced_moves)
    }
    /// Mean fraction of root child visits that were carried over
    /// from the previous search (stale share the old target included).
    pub fn carried_visit_fraction_mean(&self) -> f64 {
        if self.recorded_searches == 0 {
            0.0
        } else {
            self.carried_fraction_sum / self.recorded_searches as f64
        }
    }
    /// Mean KL(policy target || base prior) in nats: how far search
    /// moved the distribution away from the raw prior. Near 0 means
    /// search is just echoing the prior (self-confirming loop).
    pub fn prior_visit_kl_mean(&self) -> f64 {
        if self.recorded_searches == 0 {
            0.0
        } else {
            self.prior_visit_kl_sum / self.recorded_searches as f64
        }
    }
}

struct GameState {
    pos: Chess,
    history: Vec<HistEntry>,
    examples: Vec<TrainingExample>,
    root: Option<Node>,
    finished: bool,
    result: f32,
    termination: String,
    resign_streak: [u32; 2], // white, black
    /// Root move indices still owed a forced visit this search.
    forced_queue: Vec<usize>,
    /// Forced visits made this search, per root move (for pruning).
    forced_counts: Vec<u32>,
    /// Value backed up into each root child by forced simulations
    /// this search, in the CHILD's side-to-move perspective (same
    /// sign convention as child value_sum), so the resignation value
    /// can subtract exactly the forced contribution.
    forced_value_sums: Vec<f32>,
    /// Delta-target snapshot taken at root init (after tree-reuse
    /// advance): child visits / child value_sums before this search.
    snapshot_visits: Vec<u32>,
    snapshot_value_sums: Vec<f32>,
    no_resign: bool,
    would_have_resigned: bool,
    would_resigner: Option<Color>,
    pool_game: bool,
    pool_color: Option<Color>,
    last_root_value: Option<f32>,
    pool_would_resign: bool,
    resigned_by: Option<Color>,
    /// Index of the exact-terminal value-only example (fixed-v6),
    /// whose draw label bypasses draw contempt in finish().
    exact_terminal_example: Option<usize>,
}

impl GameState {
    fn ply(&self) -> u32 {
        (self.history.len() - 1) as u32
    }
    /// Side to move is played by the pool network.
    fn is_pool_side(&self) -> bool {
        self.pool_game && self.pool_color == Some(self.pos.turn())
    }
}

/// Plan forced playouts (hybrid quota + uniform floor).
///
/// Exact algorithm:
/// 1. Candidates = root moves with ZERO carried visits (snapshot
///    visits == 0 at root init). Moves search already visited in the
///    previous ply's tree are never forced.
/// 2. If candidates <= budget, force all of them.
/// 3. Otherwise quota slots = budget - uniform_floor. Rank
///    candidates by KataGo quota score sqrt(P_clean * N_sims)
///    descending (P_clean = root base prior BEFORE Dirichlet
///    noise, N_sims = simulations this search; ties broken by
///    lower move index) and take the top quota-slot moves. This
///    spends most of the budget where the prior says a move might
///    matter, instead of the old uniform-random plan that treated
///    junk and mate identically.  v6 (review v4 finding 8): rank
///    by the CLEAN prior -- ranking by the noised prior
///    double-counted Dirichlet noise (it already steers PUCT),
///    so quota slots went to noise-lucky junk instead of
///    genuinely plausible moves.  Budget/floor/pruning unchanged;
///    no prior-magnitude gate (that is a recipe change, deferred
///    until forced-revisit instrumentation reports).
/// 4. Uniform floor: shuffle the REMAINING candidates uniformly and
///    take uniform_floor of them. This is the mate-hunting part: a
///    mate with prior ~1e-6 ranks last by quota and would never be
///    forced by quota alone at 128 sims (sqrt(1e-6*128) ~ 0.011);
///    the uniform floor keeps every zero-visit move reachable.
/// 5. Execution order of the selected moves is uniformly shuffled
///    (one forced visit each), so quota moves do not systematically
///    get their visit earlier (when the tree is emptier) than floor
///    moves.
///
/// Policy-target pruning is unchanged: forced visits are subtracted
/// before forming the target (pruned_delta_visits), so a forced
/// visit alone earns no target mass; only visits PUCT adds beyond
/// the forced one count.
pub fn plan_forced_playouts(
    child_visits: &[u32],
    clean_priors: &[f32],
    simulations: u32,
    budget: u32,
    uniform_floor: u32,
    rng: &mut Rng,
) -> Vec<usize> {
    let mut candidates: Vec<usize> = child_visits
        .iter()
        .enumerate()
        .filter(|(_, v)| **v == 0)
        .map(|(i, _)| i)
        .collect();
    if candidates.len() <= budget as usize {
        shuffle(&mut candidates, rng);
        return candidates;
    }
    let uniform_floor = uniform_floor.min(budget);
    let quota_slots = (budget - uniform_floor) as usize;
    // Rank by sqrt(P_clean * N_sims) desc; sqrt is monotone, but keep
    // the literal quota score so the code matches the documentation.
    candidates.sort_by(|&a, &b| {
        let score = |i: usize| {
            (clean_priors.get(i).copied().unwrap_or(0.0) * simulations as f32).sqrt()
        };
        score(b)
            .partial_cmp(&score(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut selected: Vec<usize> = candidates.drain(..quota_slots).collect();
    // Uniform floor from the remaining candidates.
    shuffle(&mut candidates, rng);
    selected.extend(candidates.into_iter().take(uniform_floor as usize));
    // Random execution order.
    shuffle(&mut selected, rng);
    selected
}

fn shuffle(values: &mut [usize], rng: &mut Rng) {
    for i in (1..values.len()).rev() {
        let j = rng.below(i + 1);
        values.swap(i, j);
    }
}

/// Policy-target pruning on raw visits: subtract forced visits
/// (floor 0). If that would erase every visit (degenerate:
/// sims <= forced budget), fall back to raw visits so the target is
/// never all-zero.
pub fn pruned_visits(visits: &[u32], forced_counts: &[u32]) -> Vec<u32> {
    let pruned: Vec<u32> = visits
        .iter()
        .enumerate()
        .map(|(i, v)| v.saturating_sub(forced_counts.get(i).copied().unwrap_or(0)))
        .collect();
    if pruned.iter().sum::<u32>() == 0 && visits.iter().sum::<u32>() > 0 {
        visits.to_vec()
    } else {
        pruned
    }
}

/// Fresh (delta) child visits this search: current minus snapshot.
/// Carried visits from tree reuse are excluded.
pub fn delta_visits(snapshot_visits: &[u32], current_visits: &[u32]) -> Vec<u32> {
    current_visits
        .iter()
        .enumerate()
        .map(|(i, v)| v.saturating_sub(snapshot_visits.get(i).copied().unwrap_or(0)))
        .collect()
}

/// Policy-target / move-choice visits: delta visits with forced
/// visits pruned. Falls back to plain delta visits if pruning would
/// erase everything (sims <= forced budget), so the target is never
/// all-zero while fresh visits exist.
pub fn pruned_delta_visits(
    snapshot_visits: &[u32],
    current_visits: &[u32],
    forced_counts: &[u32],
) -> Vec<u32> {
    let delta = delta_visits(snapshot_visits, current_visits);
    pruned_visits(&delta, forced_counts)
}

/// Fresh root value for resignation / last-root-value logging, from
/// the root side-to-move perspective.
///
/// Computed ONLY from this search's non-forced simulations:
/// for each child, fresh non-forced visits
/// `n_i = delta_visits_i - forced_counts_i` and fresh non-forced
/// value `-(delta_value_sum_i - forced_value_sums_i)` (negated from
/// child perspective to root perspective); the result is the
/// visit-weighted mean `sum_i n_i * Q_i / sum_i n_i`, which equals
/// `sum_i -(delta_value_sum_i - forced_value_sums_i) / sum_i n_i`
/// over children with n_i > 0. Carried visits/values (stale, from
/// the opponent's search) and forced backups (deliberate exploration
/// of possibly-blunder moves, which dragged the old root mean down
/// and caused premature, self-fulfilling resignations) are both
/// excluded. Returns None when there were no non-forced fresh
/// simulations (no resignation evidence this ply).
pub fn fresh_root_value(
    snapshot_visits: &[u32],
    current_visits: &[u32],
    snapshot_value_sums: &[f32],
    current_value_sums: &[f32],
    forced_counts: &[u32],
    forced_value_sums: &[f32],
) -> Option<f32> {
    let mut numerator = 0.0f32;
    let mut denominator = 0u32;
    for i in 0..current_visits.len() {
        let delta = current_visits[i].saturating_sub(snapshot_visits.get(i).copied().unwrap_or(0));
        let n = delta.saturating_sub(forced_counts.get(i).copied().unwrap_or(0));
        if n == 0 {
            continue;
        }
        let delta_value = current_value_sums.get(i).copied().unwrap_or(0.0)
            - snapshot_value_sums.get(i).copied().unwrap_or(0.0);
        let fresh_value = delta_value - forced_value_sums.get(i).copied().unwrap_or(0.0);
        numerator += -fresh_value;
        denominator += n;
    }
    if denominator == 0 {
        None
    } else {
        Some(numerator / denominator as f32)
    }
}

/// KL(target || base_prior) in nats. Priors are clamped below at
/// 1e-12 (softmax underflow) and renormalized; target entries of 0
/// contribute 0.
pub fn prior_visit_kl(target_probs: &[f64], base_priors: &[f32]) -> f64 {
    let prior_sum: f64 = base_priors.iter().map(|p| (*p as f64).max(1e-12)).sum();
    if prior_sum <= 0.0 {
        return 0.0;
    }
    target_probs
        .iter()
        .enumerate()
        .filter(|(_, p)| **p > 0.0)
        .map(|(i, p)| {
            let q = (base_priors.get(i).copied().unwrap_or(0.0) as f64).max(1e-12) / prior_sum;
            p * (p / q).ln()
        })
        .sum()
}

/// Deterministic uniform in [0, 1) from (seed, game_index, salt):
/// no-resign / pool assignment is a pure function of the run seed
/// and the game's index within this worker, independent of refill
/// timing or thread scheduling.
fn deterministic_uniform(seed: u64, game_index: u64, salt: u64) -> f64 {
    let mut z = seed
        ^ game_index.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

const SALT_NO_RESIGN: u64 = 0xA24B_AED4_963E_E407;
const SALT_POOL_GAME: u64 = 0x9FB2_1C65_1E98_DF25;
const SALT_POOL_COLOR: u64 = 0xC2B2_AE3D_27D4_EB4F;

pub struct ParallelSelfPlay<E: BatchEvaluator> {
    pub evaluator: E,
    /// Opponent-pool evaluator. When set, `pool_fraction` of games
    /// have one color played by this network: same simulations /
    /// c_puct / FPU / temperature as the current net, but NO
    /// Dirichlet noise and NO forced playouts on the pool side
    /// (exploration machinery exists to generate training signal for
    /// the current net; the pool is an anchor opponent, and noising
    /// it would only weaken the anchor). Temperature move choice is
    /// kept on the pool side for opening diversity. Both sides'
    /// positions are recorded; pool-side examples are value-only
    /// (policy_weight 0). Tree reuse is disabled in pool games (fresh root
    /// every ply): a carried subtree's interior priors were produced
    /// by whichever net searched last, and reusing pool-expanded
    /// priors for the current net (or vice versa) would contaminate
    /// both searches. Cost: pool games lose the reuse speedup.
    /// Pending leaves are still batched together per evaluator each
    /// simulation round, so continuous refill is unchanged; pool-side
    /// leaves simply form their own (smaller) batch.
    pub pool_evaluator: Option<Box<dyn BatchEvaluator + Send>>,
    pub config: SelfPlayConfig,
    pub rng: Rng,
    pub seed: u64,
    pub stats: SelfPlayStats,
}

impl<E: BatchEvaluator> ParallelSelfPlay<E> {
    pub fn new(evaluator: E, config: SelfPlayConfig, seed: u64) -> Self {
        if let Err(e) = config.validate() {
            panic!("invalid SelfPlayConfig: {e}");
        }
        ParallelSelfPlay {
            evaluator,
            pool_evaluator: None,
            config,
            rng: Rng::new(seed),
            seed,
            stats: SelfPlayStats::default(),
        }
    }

    pub fn set_pool_evaluator(&mut self, pool: Box<dyn BatchEvaluator + Send>) {
        self.pool_evaluator = Some(pool);
    }

    pub fn play_games(&mut self, games: usize, parallel_games: usize) -> Vec<SelfPlayGame> {
        self.play_games_progress(games, parallel_games, None)
    }

    /// `on_game_done` fires once per finished game (progress bar).
    pub fn play_games_progress(
        &mut self,
        games: usize,
        parallel_games: usize,
        on_game_done: Option<&(dyn Fn() + Send + Sync)>,
    ) -> Vec<SelfPlayGame> {
        if games == 0 {
            return vec![];
        }
        let parallel_games = parallel_games.max(1).min(games);
        let mut started = 0usize;
        self.play_games_from_source(parallel_games, on_game_done, &mut || {
            if started < games {
                let index = started as u64;
                started += 1;
                Some(index)
            } else {
                None
            }
        })
    }

    /// Play games claimed from a shared queue (v6 worker-tail
    /// refill, review v4 finding 10): `next_game` is an atomic
    /// counter over `total_games` game indices shared by all
    /// workers; each worker claims a new game index whenever one
    /// of its `parallel_games` slots frees, instead of owning a
    /// static share.  A worker whose games finish early takes
    /// more games; the makespan stops being the slowest static
    /// share.  NOTE: this only refills when
    /// workers * parallel_games < total_games -- at the current
    /// recipe (6 x 17 = 102 slots, 100 games) every game starts
    /// immediately and the tail is the longest game either way;
    /// the queue pays off combined with parallel 8-12 (batch
    /// stays full until the end), which is recipe-guarded and
    /// needs a bench + Omar's call, so the CLI flag is opt-in
    /// (--dynamic-queue) and defaults off.  Game index still
    /// determines no-resign/pool assignment deterministically;
    /// which worker/RNG stream plays a given index becomes
    /// timing-dependent (distribution unchanged, exact stream
    /// not reproducible -- another reason it is opt-in).
    pub fn play_games_queued(
        &mut self,
        total_games: usize,
        parallel_games: usize,
        next_game: &std::sync::atomic::AtomicUsize,
        on_game_done: Option<&(dyn Fn() + Send + Sync)>,
    ) -> Vec<SelfPlayGame> {
        use std::sync::atomic::Ordering;
        let parallel_games = parallel_games.max(1);
        self.play_games_from_source(parallel_games, on_game_done, &mut || {
            let index = next_game.fetch_add(1, Ordering::Relaxed);
            if index < total_games {
                Some(index as u64)
            } else {
                None
            }
        })
    }

    /// Shared game loop: keep up to `parallel_games` games active,
    /// refilling from `source` (game indices) as games finish.
    /// One iteration = one ply round for every active game
    /// (root init, `simulations` batched sim rounds, advance).
    fn play_games_from_source(
        &mut self,
        parallel_games: usize,
        on_game_done: Option<&(dyn Fn() + Send + Sync)>,
        source: &mut dyn FnMut() -> Option<u64>,
    ) -> Vec<SelfPlayGame> {
        let mut completed: Vec<SelfPlayGame> = Vec::new();
        let mut active: Vec<GameState> = Vec::new();
        loop {
            while active.len() < parallel_games {
                match source() {
                    Some(game_index) => active.push(self.new_state(game_index)),
                    None => break,
                }
            }
            if active.is_empty() {
                break;
            }
            self.initialize_roots(&mut active);
            for _ in 0..self.config.simulations {
                self.simulate_once(&mut active);
            }
            let mut still_active = Vec::with_capacity(active.len());
            for mut state in active {
                self.advance(&mut state);
                if state.finished {
                    completed.push(Self::finish(state, self.config.draw_contempt));
                    if let Some(cb) = on_game_done {
                        cb();
                    }
                } else {
                    still_active.push(state);
                }
            }
            active = still_active;
        }
        completed
    }

    fn new_state(&mut self, game_index: u64) -> GameState {
        let mut pos = Chess::default();
        let mut history = vec![HistEntry::new(&pos, false)];
        for _ in 0..self.config.random_opening_plies {
            if game_outcome(&pos, &history).is_some() {
                break;
            }
            let moves = legal_moves_python_order(&pos);
            if moves.is_empty() {
                break;
            }
            let m = moves[self.rng.below(moves.len())];
            let mut next = pos.clone();
            next.play_unchecked(m);
            history.push(entry_after(&pos, m, &next));
            pos = next;
        }
        let no_resign = deterministic_uniform(self.seed, game_index, SALT_NO_RESIGN)
            < self.config.no_resign_fraction as f64;
        let pool_game = self.pool_evaluator.is_some()
            && deterministic_uniform(self.seed, game_index, SALT_POOL_GAME)
                < self.config.pool_fraction as f64;
        let pool_color = if pool_game {
            Some(
                if deterministic_uniform(self.seed, game_index, SALT_POOL_COLOR) < 0.5 {
                    Color::White
                } else {
                    Color::Black
                },
            )
        } else {
            None
        };
        GameState {
            pos,
            history,
            examples: vec![],
            root: None,
            finished: false,
            result: 0.0,
            termination: String::new(),
            resign_streak: [0, 0],
            forced_queue: vec![],
            forced_counts: vec![],
            forced_value_sums: vec![],
            snapshot_visits: vec![],
            snapshot_value_sums: vec![],
            no_resign,
            would_have_resigned: false,
            would_resigner: None,
            pool_game,
            pool_color,
            last_root_value: None,
            pool_would_resign: false,
            resigned_by: None,
            exact_terminal_example: None,
        }
    }

    fn initialize_roots(&mut self, states: &mut [GameState]) {
        // Fresh roots evaluated in one batch per evaluator (current
        // vs pool side to move); tree-reused roots keep subtree/visits.
        for pool_side in [false, true] {
            let fresh: Vec<usize> = states
                .iter()
                .enumerate()
                .filter(|(_, s)| s.root.is_none() && s.is_pool_side() == pool_side)
                .map(|(i, _)| i)
                .collect();
            if fresh.is_empty() {
                continue;
            }
            let positions: Vec<(Chess, RepetitionState)> = fresh
                .iter()
                .map(|&i| {
                    (
                        states[i].pos.clone(),
                        repetition_state(&states[i].pos, &states[i].history),
                    )
                })
                .collect();
            // With-moves variant (v6): expand roots with the legal
            // moves the evaluator already generated instead of
            // regenerating them here.
            let evaluations = if pool_side {
                self.pool_evaluator
                    .as_mut()
                    .expect("pool side implies pool evaluator")
                    .evaluate_batch_with_state_with_moves(&positions)
            } else {
                self.evaluator
                    .evaluate_batch_with_state_with_moves(&positions)
            };
            assert_eq!(
                evaluations.len(),
                positions.len(),
                "evaluator returned {} evaluations for {} root positions",
                evaluations.len(),
                positions.len()
            );
            for (&i, (priors, value, moves)) in fresh.iter().zip(evaluations) {
                assert_eq!(
                    priors.len(),
                    moves.len(),
                    "evaluator priors length {} != legal moves {} at root",
                    priors.len(),
                    moves.len()
                );
                if !moves.is_empty() {
                    validate_priors_value(&priors, value, "root evaluation");
                }
                let mut root = Node::default();
                // Anchor fresh-root FPU at the net's root value
                // (v6 finding 5); previously discarded, leaving
                // unvisited Q at -fpu_reduction on every fresh
                // root (all pool plies, ply 0).
                root.expand_with_value(moves, priors, value);
                states[i].root = Some(root);
            }
        }
        for state in states.iter_mut() {
            let pool_side = state.is_pool_side();
            let root = state.root.as_mut().expect("root initialized");
            root.reset_priors_to_base();
            if !pool_side {
                add_dirichlet_noise(
                    root,
                    self.config.dirichlet_alpha,
                    self.config.dirichlet_fraction,
                    &mut self.rng,
                );
            }
            // Delta snapshot: after tree-reuse advance, before sims.
            state.snapshot_visits = root.child_visits();
            state.snapshot_value_sums = root.child_value_sums();
            let n_moves = root.moves.as_ref().map_or(0, |m| m.len());
            state.forced_counts = vec![0; n_moves];
            state.forced_value_sums = vec![0.0; n_moves];
            state.forced_queue = if self.config.forced_playouts && !pool_side {
                // Rank quota by CLEAN base priors (v6 finding 8):
                // noised priors double-counted Dirichlet noise.
                // Borrowed directly, no clone.
                plan_forced_playouts(
                    &state.snapshot_visits,
                    root.base_priors.as_deref().unwrap_or(&[]),
                    self.config.simulations,
                    self.config.forced_budget,
                    self.config.forced_uniform_floor,
                    &mut self.rng,
                )
            } else {
                vec![]
            };
        }
    }

    fn simulate_once(&mut self, states: &mut [GameState]) {
        struct Pending {
            state_index: usize,
            path: Vec<usize>, // child indices from root to leaf
            leaf_pos: Chess,
            /// Repetition/claim state of the leaf in game history
            /// + tree path (input planes 18/19).  Claimable leaves
            /// are search terminals (fixed-v5) and never reach here.
            leaf_state: RepetitionState,
            forced_root_index: Option<usize>,
            pool_side: bool,
        }
        let mut pending: Vec<Pending> = Vec::new();
        for (state_index, state) in states.iter_mut().enumerate() {
            // Forced playout: first simulations go to queued root moves.
            let forced_root_index = state.forced_queue.pop();
            if let Some(idx) = forced_root_index {
                if let Some(count) = state.forced_counts.get_mut(idx) {
                    *count += 1;
                }
            }
            let pool_side = state.is_pool_side();
            let root = state.root.as_mut().expect("root initialized");
            let mut pos = state.pos.clone();
            // Take the game history instead of cloning it per
            // simulation (v6 speed: ~16 GB/chunk of memcpy);
            // descent pushes tree-path entries, truncated back to
            // game length before the history is restored below.
            let hist_len = state.history.len();
            let mut hist = std::mem::take(&mut state.history);
            let mut path: Vec<usize> = Vec::new();
            // Descend expanded nodes until terminal or unexpanded leaf.
            // Node access is by path indices so pending leaves can be
            // expanded after the batch.
            let terminal = loop {
                let node = node_at_mut(root, &path);
                if !node.is_expanded() {
                    break search_terminal_value(&pos, &hist);
                }
                if let Some(v) = search_terminal_value(&pos, &hist) {
                    break Some(v);
                }
                let idx = match forced_root_index {
                    Some(forced) if path.is_empty() => forced,
                    _ => select_child(node, self.config.c_puct, self.config.fpu_reduction),
                };
                let mv = node.moves.as_ref().unwrap()[idx];
                if node.children[idx].is_none() {
                    node.children[idx] = Some(Box::new(Node::default()));
                }
                let mut next = pos.clone();
                next.play_unchecked(mv);
                hist.push(entry_after(&pos, mv, &next));
                pos = next;
                path.push(idx);
            };
            let leaf_state = if terminal.is_none() {
                Some(repetition_state(&pos, &hist))
            } else {
                None
            };
            hist.truncate(hist_len);
            state.history = hist;
            match terminal {
                Some(value) => {
                    let child_increment = backup(root, &path, value);
                    if let (Some(idx), Some(inc)) = (forced_root_index, child_increment) {
                        state.forced_value_sums[idx] += inc;
                    }
                }
                None => pending.push(Pending {
                    state_index,
                    path,
                    leaf_state: leaf_state.expect("non-terminal leaf has state"),
                    leaf_pos: pos,
                    forced_root_index,
                    pool_side,
                }),
            }
        }
        if pending.is_empty() {
            return;
        }
        // Evaluate pending leaves together, one batch per evaluator.
        // With-moves variant (v6): leaves expand with the
        // evaluator's legal moves, no regeneration here.
        let mut evaluations: Vec<Option<crate::evaluator::Evaluation>> =
            (0..pending.len()).map(|_| None).collect();
        for pool_side in [false, true] {
            let indices: Vec<usize> = pending
                .iter()
                .enumerate()
                .filter(|(_, p)| p.pool_side == pool_side)
                .map(|(i, _)| i)
                .collect();
            if indices.is_empty() {
                continue;
            }
            let positions: Vec<(Chess, RepetitionState)> = indices
                .iter()
                .map(|&i| (pending[i].leaf_pos.clone(), pending[i].leaf_state))
                .collect();
            let batch = if pool_side {
                self.pool_evaluator
                    .as_mut()
                    .expect("pool side implies pool evaluator")
                    .evaluate_batch_with_state_with_moves(&positions)
            } else {
                self.evaluator
                    .evaluate_batch_with_state_with_moves(&positions)
            };
            assert_eq!(
                batch.len(),
                positions.len(),
                "evaluator returned {} evaluations for {} leaf positions",
                batch.len(),
                positions.len()
            );
            for (&i, evaluation) in indices.iter().zip(batch) {
                evaluations[i] = Some(evaluation);
            }
        }
        for (p, evaluation) in pending.iter().zip(evaluations) {
            let (priors, value, moves) =
                evaluation.expect("every pending leaf evaluated");
            assert_eq!(
                priors.len(),
                moves.len(),
                "evaluator priors length {} != legal moves {} at leaf",
                priors.len(),
                moves.len()
            );
            if !moves.is_empty() {
                validate_priors_value(&priors, value, "leaf evaluation");
            }
            let state = &mut states[p.state_index];
            let root = state.root.as_mut().unwrap();
            let leaf = node_at_mut(root, &p.path);
            if !leaf.is_expanded() {
                leaf.expand_with_value(moves, priors, value);
            }
            let child_increment = backup(root, &p.path, value);
            if let (Some(idx), Some(inc)) = (p.forced_root_index, child_increment) {
                state.forced_value_sums[idx] += inc;
            }
        }
    }

    /// Record the current position value-only (fixed-v6 finding
    /// 6): policy_weight 0, value_weight 1, root_q invalid so the
    /// lambda blend never touches the exact label.  Uniform probs
    /// over legal moves are placeholders keeping probs-sum
    /// validation exact; checkmate/stalemate have no legal moves
    /// and record empty indices/probs (Python replay/train handle
    /// width-0 policy rows).  Player is the side to move, so
    /// finish() sign assignment is exact (mated side -1, draws 0,
    /// resigner -1).  Returns the example index.
    fn record_value_only_example(state: &mut GameState) -> usize {
        let moves = legal_moves_python_order(&state.pos);
        let n = moves.len();
        state.examples.push(TrainingExample {
            planes: encode_board_with_state(
                &state.pos,
                repetition_state(&state.pos, &state.history),
            ),
            policy_indices: moves
                .iter()
                .map(|m| encode_move(&state.pos, *m) as i64)
                .collect(),
            policy_probabilities: if n == 0 {
                Vec::new()
            } else {
                vec![1.0 / n as f32; n]
            },
            player: state.pos.turn(),
            result: 0.0,
            policy_weight: 0.0,
            value_weight: 1.0,
            root_q: 0.0,
            root_q_valid: false,
        });
        state.examples.len() - 1
    }

    fn advance(&mut self, state: &mut GameState) {
        let config = self.config.clone();
        let ply = state.ply();
        let side = state.pos.turn();
        // Fixed-v4: record every ply.  Pool-side examples are
        // value-only (policy_weight 0); instrumentation below still
        // covers current-net searches only.
        let pool_side = state.is_pool_side();
        // Extract root data in a scope so the borrow ends before
        // the resign/terminal branches mutate state.examples.
        let (moves, child_visits, child_value_sums, base_priors,
             noisy_priors) = {
            let root = state.root.as_mut().expect("root initialized");
            (
                root.moves.clone().expect("root expanded"),
                root.child_visits(),
                root.child_value_sums(),
                root.base_priors.clone().unwrap_or_default(),
                root.priors.clone().unwrap_or_default(),
            )
        };

        // Fresh root value (delta, forced backups excluded).
        let root_value = fresh_root_value(
            &state.snapshot_visits,
            &child_visits,
            &state.snapshot_value_sums,
            &child_value_sums,
            &state.forced_counts,
            &state.forced_value_sums,
        );
        if let Some(v) = root_value {
            state.last_root_value = Some(v);
        }

        // Resignation, checked before recording the example / playing
        // the move. No-resign calibration games log would-have-
        // resigned (first side only) and play on.  The POOL side is
        // exempt (fixed-v4 F11): a pool resignation hands the
        // current net a win label the position did not earn and
        // pollutes value calibration; pool would-resign is logged.
        if config.resign_value < 0.0 && ply >= config.resign_min_ply {
            if let Some(v) = root_value {
                let slot = if side == Color::White { 0 } else { 1 };
                if v < config.resign_value {
                    state.resign_streak[slot] += 1;
                } else {
                    state.resign_streak[slot] = 0;
                }
                if state.resign_streak[slot] >= config.resign_plies {
                    if pool_side {
                        state.pool_would_resign = true;
                    } else if state.no_resign {
                        if !state.would_have_resigned {
                            state.would_have_resigned = true;
                            state.would_resigner = Some(side);
                        }
                    } else {
                        state.finished = true;
                        state.termination = "resignation".to_string();
                        state.resigned_by = Some(side);
                        state.result = if side == Color::White { -1.0 } else { 1.0 };
                        // Fixed-v6: record the resign root value-only
                        // (exact -1 for the resigner via finish());
                        // pre-v6 it returned unrecorded.
                        Self::record_value_only_example(state);
                        return;
                    }
                }
            }
        }

        if moves.is_empty() {
            // Terminal root (e.g. random-opening mate/stalemate):
            // label by the real outcome, not a blanket draw, and
            // record it value-only like every terminal (fixed-v6).
            state.finished = true;
            match game_outcome(&state.pos, &state.history) {
                Some((termination, result)) => {
                    state.termination = termination.to_string();
                    state.result = result;
                }
                None => {
                    state.termination = "no_legal_moves".to_string();
                    state.result = 0.0;
                }
            }
            state.exact_terminal_example =
                Some(Self::record_value_only_example(state));
            return;
        }

        // Policy target / move choice from pruned DELTA visits.
        let visits = pruned_delta_visits(
            &state.snapshot_visits,
            &child_visits,
            &state.forced_counts,
        );
        let total_visits: u32 = visits.iter().sum();
        let mut probs: Vec<f64> = if total_visits == 0 {
            let total_prior: f32 = noisy_priors.iter().sum();
            let total_prior = if total_prior == 0.0 { 1.0 } else { total_prior };
            noisy_priors
                .iter()
                .map(|p| (*p / total_prior) as f64)
                .collect()
        } else {
            visits
                .iter()
                .map(|v| *v as f64 / total_visits as f64)
                .collect()
        };
        let sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }

        if !pool_side {
            // Instrumentation over current-net searches only.
            let carried: u32 = state.snapshot_visits.iter().sum();
            let fresh: u32 = delta_visits(&state.snapshot_visits, &child_visits)
                .iter()
                .sum();
            let denom = carried + fresh;
            self.stats.recorded_searches += 1;
            self.stats.carried_fraction_sum += if denom == 0 {
                0.0
            } else {
                carried as f64 / denom as f64
            };
            self.stats.prior_visit_kl_sum += prior_visit_kl(&probs, &base_priors);
            // v6 instrumentation (review v4 findings 4/8), pure
            // observation -- target/move choice above unchanged.
            // Only when pruned delta visits exist (else probs fell
            // back to priors and argmax comparisons are noise).
            if total_visits > 0 {
                self.stats.delta_instrumented_searches += 1;
                if carried > 0 {
                    self.stats.searches_with_carried += 1;
                    // What total (carried+fresh, forced pruned)
                    // visits would have picked vs delta's pick.
                    let total = pruned_visits(&child_visits, &state.forced_counts);
                    if argmax_first_u32(&total) != argmax_first_u32(&visits) {
                        self.stats.delta_total_disagreements += 1;
                    }
                }
                // Total Q argmax (forced backups excluded so a
                // one-visit forced blunder/mate cannot win Q by
                // construction; carried visits included -- that
                // is the "total" the delta target discards).
                if let Some(q_best) = total_q_argmax(
                    &child_visits,
                    &child_value_sums,
                    &state.forced_counts,
                    &state.forced_value_sums,
                ) {
                    if q_best != argmax_first_u32(&visits) {
                        self.stats.delta_q_disagreements += 1;
                    }
                }
            }
            // Forced revisit: PUCT added visits beyond the forced
            // one (pruned delta visits > 0 on a forced move).
            // Counted for every current-net search, instrumented
            // or not.
            for (i, &forced) in state.forced_counts.iter().enumerate() {
                if forced > 0 {
                    self.stats.forced_moves += 1;
                    let extra = visits.get(i).copied().unwrap_or(0);
                    if extra > 0 {
                        self.stats.forced_revisited_moves += 1;
                        self.stats.forced_revisit_extra_visits += extra as u64;
                    }
                }
            }
        }
        state.examples.push(TrainingExample {
            planes: encode_board_with_state(
                &state.pos,
                repetition_state(&state.pos, &state.history),
            ),
            policy_indices: moves
                .iter()
                .map(|m| encode_move(&state.pos, *m) as i64)
                .collect(),
            policy_probabilities: probs.iter().map(|p| *p as f32).collect(),
            player: side,
            result: 0.0,
            policy_weight: if pool_side { 0.0 } else { 1.0 },
            value_weight: 1.0,
            // Fixed-v6 finding 7: pool-side root_q is the lagged
            // pool net's search value; recording it valid blended
            // it into the current net's value target (lambda 0.25).
            // Invalid (and zeroed) on the pool side.
            root_q: if pool_side {
                0.0
            } else {
                root_value.unwrap_or(0.0)
            },
            root_q_valid: root_value.is_some() && !pool_side,
        });

        let move_index = choose_move_index(&probs, ply, &config, &mut self.rng);
        let mv: Move = moves[move_index];
        let mut next = state.pos.clone();
        next.play_unchecked(mv);
        state.history.push(entry_after(&state.pos, mv, &next));
        state.pos = next;
        // Tree reuse: carry the played child's subtree if expanded.
        // Disabled in pool games (cross-net prior contamination).
        state.root = if state.pool_game {
            None
        } else {
            state
                .root
                .as_mut()
                .expect("root initialized")
                .take_expanded_child(move_index)
        };

        if let Some((termination, result)) = game_outcome(&state.pos, &state.history) {
            state.finished = true;
            state.termination = termination.to_string();
            state.result = result;
            // Fixed-v6 (finding 6, generalizing fixed-v5 claimable
            // recording): record EVERY terminal final position
            // value-only with its exact label -- checkmate
            // side-to-move -1, stalemate/insufficient/claimable/
            // seventyfive/fivefold draws 0.  Pre-v6 only claimable
            // draws were recorded, so the value head never saw a
            // checkmated side to move labeled -1 (mate value 0.36,
            // P(draw) ~0.50 at 78,200) and the value scale stayed
            // compressed for FPU/resign/root-Q.  Claimable finals
            // keep plane 19 set via repetition_state, as in v5.
            // One extra example per game ending in a chess
            // terminal; examples.len() can be plies + 1.
            state.exact_terminal_example =
                Some(Self::record_value_only_example(state));
        } else if state.ply() >= config.max_plies {
            // Adjudicated draw, not a chess terminal: no extra
            // value-only example (the position's exact value is
            // unknown; labeling it 0 would teach a false exact).
            state.finished = true;
            state.termination = "max_plies".to_string();
            state.result = 0.0;
        }
    }

    fn finish(mut state: GameState, draw_contempt: f32) -> SelfPlayGame {
        for (index, example) in state.examples.iter_mut().enumerate() {
            example.result =
                if state.result == 0.0
                    && Some(index) == state.exact_terminal_example
                {
                    // Exact terminal draw: contempt must not move it.
                    0.0
                } else if state.result == 0.0 {
                    -draw_contempt
                } else if example.player == Color::White {
                    state.result
                } else {
                    -state.result
                };
        }
        let winning_threefold = state.termination.contains("THREEFOLD")
            && state
                .last_root_value
                .map_or(false, |v| v.abs() > 0.5);
        SelfPlayGame {
            plies: state.ply(),
            examples: state.examples,
            result: state.result,
            termination: state.termination,
            no_resign: state.no_resign,
            would_have_resigned: state.would_have_resigned,
            would_resigner: state.would_resigner,
            pool_game: state.pool_game,
            pool_color: state.pool_color,
            last_root_value: state.last_root_value,
            winning_threefold,
            pool_would_resign: state.pool_would_resign,
            resigned_by: state.resigned_by,
        }
    }
}

fn node_at_mut<'a>(root: &'a mut Node, path: &[usize]) -> &'a mut Node {
    let mut node = root;
    for &idx in path {
        node = node.children[idx]
            .as_mut()
            .expect("path child materialized during selection");
    }
    node
}

/// Back up `value` (leaf side-to-move perspective) flipping per ply,
/// incrementing root and every node on the path. Returns the value
/// increment applied to the root's child on the path (child
/// side-to-move perspective), or None for an empty path (root itself
/// is the leaf/terminal). Used to track forced backups exactly.
fn backup(root: &mut Node, path: &[usize], value: f32) -> Option<f32> {
    fn rec(node: &mut Node, path: &[usize], leaf_value: f32) -> f32 {
        let v = match path.split_first() {
            None => leaf_value,
            Some((&idx, rest)) => {
                let child = node.children[idx]
                    .as_mut()
                    .expect("path child materialized during selection");
                -rec(child, rest, leaf_value)
            }
        };
        node.visit_count += 1;
        node.value_sum += v;
        v
    }
    if path.is_empty() {
        rec(root, path, value);
        None
    } else {
        // Root increment is the negation of the child increment.
        Some(-rec(root, path, value))
    }
}

pub fn argmax_first(values: &[f64]) -> usize {
    let mut best = 0usize;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

/// First-max argmax over visit counts (same tie-breaking as
/// argmax_first / PUCT selection).
pub fn argmax_first_u32(values: &[u32]) -> usize {
    let mut best = 0usize;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

/// Argmax of total child Q from the root side-to-move
/// perspective, forced backups excluded: for each child with
/// non-forced visits `n = visits - forced_counts > 0`,
/// `Q = -(value_sum - forced_value_sum) / n` (child value_sums
/// are child-perspective, hence negation; carried visits are
/// included).  None when no child has non-forced visits.
/// First-max tie-breaking.  v6 delta-disagreement
/// instrumentation only; never used for move choice.
pub fn total_q_argmax(
    child_visits: &[u32],
    child_value_sums: &[f32],
    forced_counts: &[u32],
    forced_value_sums: &[f32],
) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_q = f32::NEG_INFINITY;
    for i in 0..child_visits.len() {
        let n = child_visits[i]
            .saturating_sub(forced_counts.get(i).copied().unwrap_or(0));
        if n == 0 {
            continue;
        }
        let value = child_value_sums.get(i).copied().unwrap_or(0.0)
            - forced_value_sums.get(i).copied().unwrap_or(0.0);
        let q = -value / n as f32;
        if q > best_q {
            best_q = q;
            best = Some(i);
        }
    }
    best
}

/// Move choice for a ply: temperature sampling before
/// `temperature_plies`, argmax (first max) after.
pub fn choose_move_index(
    probs: &[f64],
    ply: u32,
    config: &SelfPlayConfig,
    rng: &mut Rng,
) -> usize {
    if ply < config.temperature_plies && config.temperature > 0.0 {
        if config.temperature == 1.0 {
            // Recipe temperature: p^(1/1) == p exactly; skip the
            // per-move powf + allocation (v6 sampling glue).
            // Same distribution, same RNG consumption.
            return rng.weighted_choice(probs);
        }
        let adjusted: Vec<f64> = probs
            .iter()
            .map(|p| p.powf(1.0 / config.temperature))
            .collect();
        rng.weighted_choice(&adjusted)
    } else {
        argmax_first(probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluator::UniformBatchEvaluator;

    /// Small, isolated config: no forced/no-resign/pool interference
    /// unless a test opts in.
    fn config() -> SelfPlayConfig {
        SelfPlayConfig {
            simulations: 8,
            forced_playouts: false,
            forced_budget: 4,
            forced_uniform_floor: 2,
            no_resign_fraction: 0.0,
            pool_fraction: 0.0,
            ..SelfPlayConfig::default()
        }
    }

    fn bare_state(pos: Chess) -> GameState {
        GameState {
            history: vec![HistEntry::new(&pos, false)],
            pos,
            examples: vec![],
            root: None,
            finished: false,
            result: 0.0,
            termination: String::new(),
            resign_streak: [0, 0],
            forced_queue: vec![],
            forced_counts: vec![],
            forced_value_sums: vec![],
            snapshot_visits: vec![],
            snapshot_value_sums: vec![],
            no_resign: false,
            would_have_resigned: false,
            would_resigner: None,
            pool_game: false,
            pool_color: None,
            last_root_value: None,
            pool_would_resign: false,
            resigned_by: None,
            exact_terminal_example: None,
        }
    }

    #[test]
    fn default_config_is_post_review_recipe_and_valid() {
        let cfg = SelfPlayConfig::default();
        assert_eq!(cfg.simulations, 128);
        assert_eq!(cfg.c_puct, 0.8);
        assert_eq!(cfg.fpu_reduction, 0.2);
        assert_eq!(cfg.dirichlet_fraction, 0.1);
        assert_eq!(cfg.temperature_plies, 20);
        assert_eq!(cfg.forced_budget, 12);
        assert_eq!(cfg.forced_uniform_floor, 4);
        assert_eq!(cfg.no_resign_fraction, 0.1);
        assert_eq!(cfg.pool_fraction, 0.15);
        // Fixed-v5 resign / temperature / plane-19 defaults.
        assert_eq!(cfg.temperature, 1.0);
        assert_eq!(cfg.max_plies, 256);
        assert_eq!(cfg.resign_value, -0.95);
        assert_eq!(cfg.resign_plies, 8);
        assert_eq!(cfg.resign_min_ply, 40);
        assert_eq!(cfg.plane19_semantics, PLANE19_SEMANTICS);
        cfg.validate().unwrap();
    }

    #[test]
    fn config_validation_rejects_degenerate_configs() {
        let base = SelfPlayConfig::default();
        let bad = |mutate: &dyn Fn(&mut SelfPlayConfig)| {
            let mut cfg = base.clone();
            mutate(&mut cfg);
            assert!(cfg.validate().is_err(), "expected invalid: {cfg:?}");
        };
        bad(&|c| c.simulations = 0);
        bad(&|c| c.forced_budget = c.simulations + 1);
        bad(&|c| c.forced_uniform_floor = c.forced_budget + 1);
        bad(&|c| c.c_puct = 0.0);
        bad(&|c| c.c_puct = f32::NAN);
        bad(&|c| c.dirichlet_fraction = 1.5);
        bad(&|c| c.no_resign_fraction = -0.1);
        bad(&|c| c.pool_fraction = 2.0);
        bad(&|c| c.fpu_reduction = -0.2);
        bad(&|c| c.temperature = -0.5);
        bad(&|c| c.max_plies = 0);
        bad(&|c| c.resign_value = -1.5);
        bad(&|c| c.resign_value = 1.5);
        bad(&|c| c.resign_plies = 0);
        bad(&|c| c.plane19_semantics = "repetition_count_ge3".to_string());
    }

    #[test]
    fn temperature_sampling_then_argmax() {
        let cfg = SelfPlayConfig::default(); // temp 1.0, 20 plies
        let probs = [0.7, 0.2, 0.1];
        let mut rng = Rng::new(3);
        for ply in [20, 21, 100] {
            assert_eq!(choose_move_index(&probs, ply, &cfg, &mut rng), 0);
        }
        let mut counts = [0usize; 3];
        for _ in 0..6000 {
            counts[choose_move_index(&probs, 0, &cfg, &mut rng)] += 1;
        }
        assert!((counts[0] as f64 / 6000.0 - 0.7).abs() < 0.04, "{counts:?}");
        assert!(counts[2] > 200, "{counts:?}");
    }

    /// Engineered root whose fresh (delta) root value is -0.96
    /// (below the fixed-v5 -0.95 resign threshold): child 0 has
    /// 10 fresh visits, child value_sum +9.6 (child
    /// perspective), snapshot zero, no forced visits.
    fn engineered_losing_root(pos: &Chess) -> Node {
        let moves = legal_moves_python_order(pos);
        let n = moves.len();
        let mut root = Node::default();
        root.expand(moves, vec![1.0 / n as f32; n]);
        let mut child = Node::default();
        child.visit_count = 10;
        child.value_sum = 9.6;
        root.children[0] = Some(Box::new(child));
        root.visit_count = 10;
        root.value_sum = -9.6;
        root
    }

    fn engineered_state(no_resign: bool) -> GameState {
        let mut state = bare_state(Chess::default());
        state.no_resign = no_resign;
        state
    }

    /// One advance() at an even ply >= 40 with fresh root value
    /// -0.96 for White, resetting position/history each time so only
    /// the resign streak carries over.
    fn advance_losing(sp: &mut ParallelSelfPlay<UniformBatchEvaluator>, state: &mut GameState, ply: u32) {
        state.pos = Chess::default();
        state.history = (0..=ply).map(|_| HistEntry::new(&state.pos, false)).collect();
        let root = engineered_losing_root(&state.pos);
        let n = root.moves.as_ref().unwrap().len();
        state.snapshot_visits = vec![0; n];
        state.snapshot_value_sums = vec![0.0; n];
        state.forced_counts = vec![0; n];
        state.forced_value_sums = vec![0.0; n];
        state.root = Some(root);
        state.finished = false;
        sp.advance(state);
    }

    #[test]
    fn resignation_after_eight_own_moves_below_threshold() {
        // Fixed-v5: fresh root value -0.96 (< -0.95) at White plies
        // 40,42,...,54: streak reaches 8 at ply 54 and White
        // resigns.  Fixed-v6: the resign root IS recorded,
        // value-only.  The old -0.9 x 5 rule would have resigned
        // at ply 48.
        let mut sp = ParallelSelfPlay::new(UniformBatchEvaluator { value: 0.0 }, config(), 11);
        let mut state = engineered_state(false);
        for ply in [40, 42, 44, 46, 48, 50, 52] {
            advance_losing(&mut sp, &mut state, ply);
            assert!(!state.finished, "resigned early at ply {ply}");
        }
        let examples_before = state.examples.len();
        advance_losing(&mut sp, &mut state, 54);
        assert!(state.finished);
        assert_eq!(state.termination, "resignation");
        assert_eq!(state.result, -1.0); // White resigns
        assert_eq!(state.examples.len(), examples_before + 1);
        let resign_root = state.examples.last().unwrap();
        assert_eq!(resign_root.player, Color::White);
        assert_eq!(resign_root.policy_weight, 0.0);
        assert_eq!(resign_root.value_weight, 1.0);
        assert!(!resign_root.root_q_valid);
        assert!(!state.would_have_resigned);
        // finish() labels the resign root exactly -1.
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(
            state, 0.0);
        assert_eq!(game.examples.last().unwrap().result, -1.0);
    }

    #[test]
    fn no_resign_games_log_would_have_resigned_and_play_on() {
        let mut sp = ParallelSelfPlay::new(UniformBatchEvaluator { value: 0.0 }, config(), 11);
        let mut state = engineered_state(true);
        for ply in [40, 42, 44, 46, 48, 50, 52, 54] {
            advance_losing(&mut sp, &mut state, ply);
            assert!(!state.finished, "no-resign game ended at ply {ply}");
        }
        assert!(state.would_have_resigned);
        assert_eq!(state.would_resigner, Some(Color::White));
        // Flag is first-side only and sticky.
        advance_losing(&mut sp, &mut state, 56);
        assert!(state.would_have_resigned);
        assert_eq!(state.would_resigner, Some(Color::White));
    }

    #[test]
    fn pool_side_exempt_from_resigning() {
        // Same engineered losing streak, but White is the pool side:
        // never resigns, pool_would_resign logged, examples recorded
        // value-only.
        let mut sp = ParallelSelfPlay::new(UniformBatchEvaluator { value: 0.0 }, config(), 11);
        let mut state = engineered_state(false);
        state.pool_game = true;
        state.pool_color = Some(Color::White);
        for ply in [40, 42, 44, 46, 48, 50, 52, 54, 56] {
            advance_losing(&mut sp, &mut state, ply);
            assert!(!state.finished, "pool side resigned at ply {ply}");
        }
        assert!(state.pool_would_resign);
        assert!(state.resigned_by.is_none());
        assert!(!state.examples.is_empty());
        assert!(state
            .examples
            .iter()
            .all(|e| e.policy_weight == 0.0 && e.value_weight == 1.0));
        // Fixed-v6 finding 7: pool-side root_q invalid (lagged
        // pool net's value must not blend into current target).
        assert!(state.examples.iter().all(|e| !e.root_q_valid));
        assert!(state.examples.iter().all(|e| e.root_q == 0.0));
    }

    #[test]
    fn no_resignation_when_value_above_threshold() {
        let eval = UniformBatchEvaluator { value: -0.5 };
        let mut cfg = config();
        cfg.max_plies = 50;
        let mut sp = ParallelSelfPlay::new(eval, cfg, 5);
        let games = sp.play_games(1, 1);
        assert_ne!(games[0].termination, "resignation");
    }

    #[test]
    fn self_play_game_structure_and_policy_targets() {
        let eval = UniformBatchEvaluator { value: 0.0 };
        let mut cfg = config();
        cfg.simulations = 16;
        cfg.max_plies = 60;
        let mut sp = ParallelSelfPlay::new(eval, cfg, 99);
        let games = sp.play_games(4, 4);
        assert_eq!(games.len(), 4);
        // Instrumentation populated and sane.
        assert!(sp.stats.recorded_searches > 0);
        let carried = sp.stats.carried_visit_fraction_mean();
        assert!((0.0..=1.0).contains(&carried), "carried {carried}");
        let kl = sp.stats.prior_visit_kl_mean();
        assert!(kl.is_finite() && kl >= 0.0, "kl {kl}");
        for game in &games {
            assert!(!game.examples.is_empty());
            assert!(game.plies <= 60);
            assert!(!game.pool_game);
            for (i, ex) in game.examples.iter().enumerate() {
                assert_eq!(ex.policy_indices.len(), ex.policy_probabilities.len());
                // Fixed-v6: a terminal value-only example may have
                // empty indices (mate/stalemate); every searched
                // root has legal moves and probs summing to 1.
                let sum: f32 = ex.policy_probabilities.iter().sum();
                if ex.policy_indices.is_empty() {
                    assert_eq!(ex.policy_weight, 0.0);
                    assert!(!ex.root_q_valid);
                    assert_eq!(sum, 0.0);
                } else {
                    assert!((sum - 1.0).abs() < 1e-5, "ply {i} sum {sum}");
                }
                assert!(ex.policy_probabilities.iter().all(|p| *p >= 0.0));
                assert_eq!(
                    ex.player,
                    if i % 2 == 0 { Color::White } else { Color::Black }
                );
                assert!(ex.policy_indices.iter().all(|idx| (0..4672).contains(idx)));
            }
        }
    }


    #[test]
    fn claimable_final_position_recorded_value_only_plane19() {
        // Real shuffle sequence: after 6 plies White plays Ng1
        // (ply 7), reaching the position where Black can claim
        // threefold (...Ng8 reaches startpos a 3rd time).  The game
        // ends there; fixed-v5 records that final claimable
        // position value-only with plane 19 set, or the channel
        // would never train (roots are never claimable, claimable
        // search nodes are exact terminals).
        let mut sp = ParallelSelfPlay::new(
            UniformBatchEvaluator { value: 0.0 }, config(), 13);
        let mut pos = Chess::default();
        let mut hist = vec![HistEntry::new(&pos, false)];
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"] {
            let m = legal_moves_python_order(&pos)
                .into_iter()
                .find(|m| crate::move_uci(*m) == uci)
                .unwrap();
            let mut next = pos.clone();
            next.play_unchecked(m);
            hist.push(entry_after(&pos, m, &next));
            pos = next;
        }
        let mut state = bare_state(pos.clone());
        state.history = hist;
        // Root with all fresh visits on f3g1: advance() must play it.
        let moves = legal_moves_python_order(&pos);
        let n = moves.len();
        let ng1 = moves
            .iter()
            .position(|m| crate::move_uci(*m) == "f3g1")
            .unwrap();
        let mut root = Node::default();
        root.expand(moves, vec![1.0 / n as f32; n]);
        let mut child = Node::default();
        child.visit_count = 10;
        child.value_sum = 0.0;
        root.children[ng1] = Some(Box::new(child));
        root.visit_count = 10;
        state.snapshot_visits = vec![0; n];
        state.snapshot_value_sums = vec![0.0; n];
        state.forced_counts = vec![0; n];
        state.forced_value_sums = vec![0.0; n];
        state.root = Some(root);
        sp.advance(&mut state);
        assert!(state.finished);
        assert_eq!(state.termination, "Termination.THREEFOLD_REPETITION");
        assert_eq!(state.result, 0.0);
        // Root example (ply 6, not claimable: plane 19 zero) plus
        // terminal claimable example (plane 19 set).
        assert_eq!(state.examples.len(), 2);
        let root_ex = &state.examples[0];
        assert!(root_ex.planes[19 * 64..20 * 64].iter().all(|v| *v == 0.0));
        let term = &state.examples[1];
        assert!(term.planes[18 * 64..20 * 64].iter().all(|v| *v == 1.0),
            "terminal example planes 18/19 set");
        assert_eq!(term.policy_weight, 0.0);
        assert_eq!(term.value_weight, 1.0);
        assert!(!term.root_q_valid);
        assert_eq!(term.player, Color::Black); // side to move claims
        let sum: f32 = term.policy_probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "placeholder probs sum {sum}");
        assert_eq!(term.policy_indices.len(), term.policy_probabilities.len());
        // Exact terminal draw bypasses draw contempt in finish();
        // the searched root still gets -contempt.
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(
            state, 0.25);
        assert_eq!(game.examples[0].result, -0.25);
        assert_eq!(game.examples[1].result, 0.0);
    }

    #[test]
    fn checkmate_final_position_recorded_value_only_empty_policy() {
        // Fixed-v6 finding 6: Ra8# -- the mated side to move must
        // train value with exact -1.  Terminal example has empty
        // policy indices/probs (no legal moves), policy_weight 0,
        // root_q invalid, player = mated side.
        let mut sp = ParallelSelfPlay::new(
            UniformBatchEvaluator { value: 0.0 }, config(), 17);
        let pos = crate::parse_fen("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1")
            .unwrap();
        let mut state = bare_state(pos.clone());
        let moves = legal_moves_python_order(&pos);
        let n = moves.len();
        let mate = moves
            .iter()
            .position(|m| crate::move_uci(*m) == "a1a8")
            .unwrap();
        let mut root = Node::default();
        root.expand(moves, vec![1.0 / n as f32; n]);
        let mut child = Node::default();
        child.visit_count = 10;
        root.children[mate] = Some(Box::new(child));
        root.visit_count = 10;
        state.snapshot_visits = vec![0; n];
        state.snapshot_value_sums = vec![0.0; n];
        state.forced_counts = vec![0; n];
        state.forced_value_sums = vec![0.0; n];
        state.root = Some(root);
        sp.advance(&mut state);
        assert!(state.finished);
        assert_eq!(state.termination, "Termination.CHECKMATE");
        assert_eq!(state.result, 1.0); // White mates
        assert_eq!(state.examples.len(), 2);
        let term = &state.examples[1];
        assert_eq!(term.player, Color::Black); // mated side to move
        assert!(term.policy_indices.is_empty());
        assert!(term.policy_probabilities.is_empty());
        assert_eq!(term.policy_weight, 0.0);
        assert_eq!(term.value_weight, 1.0);
        assert!(!term.root_q_valid);
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(
            state, 0.0);
        assert_eq!(game.examples[0].result, 1.0);
        assert_eq!(game.examples[1].result, -1.0);
    }

    #[test]
    fn pool_games_record_pool_side_value_only() {
        let eval = UniformBatchEvaluator { value: 0.0 };
        let mut cfg = config();
        cfg.pool_fraction = 1.0;
        cfg.max_plies = 24;
        cfg.resign_value = 0.0;
        let mut sp = ParallelSelfPlay::new(eval, cfg, 7);
        sp.set_pool_evaluator(Box::new(UniformBatchEvaluator { value: 0.0 }));
        let games = sp.play_games(4, 4);
        assert_eq!(games.len(), 4);
        for game in &games {
            assert!(game.pool_game);
            let pool_color = game.pool_color.expect("pool color set");
            let current = pool_color.other();
            assert!(!game.examples.is_empty());
            // Fixed-v4: both sides recorded; pool-side examples are
            // value-only (policy_weight 0, value_weight 1), current
            // examples are 1/1.  This unbiases value labels (F4).
            let mut pool_examples = 0;
            let n_examples = game.examples.len();
            for (i, ex) in game.examples.iter().enumerate() {
                assert_eq!(ex.value_weight, 1.0);
                // Fixed-v6 terminal example: last, policy_weight 0
                // for either player, root_q invalid.  (max_plies
                // endings record none; resign is disabled here.)
                let terminal = i + 1 == n_examples
                    && ex.policy_weight == 0.0
                    && !ex.root_q_valid
                    && game.termination != "max_plies";
                if terminal {
                    // either player; nothing more to assert
                } else if ex.player == pool_color {
                    assert_eq!(ex.policy_weight, 0.0, "pool side value-only");
                    // Finding 7: pool root_q never valid.
                    assert!(!ex.root_q_valid, "pool root_q must be invalid");
                    pool_examples += 1;
                } else {
                    assert_eq!(ex.player, current);
                    assert_eq!(ex.policy_weight, 1.0);
                }
            }
            assert!(pool_examples > 0, "pool-side positions recorded");
            // Every ply recorded (minus a possible resign ply).
            assert!(game.examples.len() >= game.plies as usize - 1);
        }
        // No pool evaluator => no pool games even at fraction 1.
        let mut cfg = config();
        cfg.pool_fraction = 1.0;
        cfg.max_plies = 10;
        cfg.resign_value = 0.0;
        let mut sp = ParallelSelfPlay::new(UniformBatchEvaluator { value: 0.0 }, cfg, 7);
        let games = sp.play_games(2, 2);
        assert!(games.iter().all(|g| !g.pool_game && g.pool_color.is_none()));
    }

    /// Priors: Ra8# gets 1e-6 (observed mate-blindness prior), all
    /// other legal moves share the rest; value 0 everywhere.
    struct MateBlindEvaluator;
    impl BatchEvaluator for MateBlindEvaluator {
        fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)> {
            positions
                .iter()
                .map(|pos| {
                    let moves = legal_moves_python_order(pos);
                    let n = moves.len();
                    let priors = moves
                        .iter()
                        .map(|m| {
                            if crate::move_uci(*m) == "a1a8" {
                                1e-6
                            } else {
                                (1.0 - 1e-6) / (n - 1).max(1) as f32
                            }
                        })
                        .collect();
                    (priors, 0.0)
                })
                .collect()
        }
    }

    fn mate_search(forced: bool) -> (Vec<u32>, Vec<u32>, usize) {
        // Ra8# position; no Dirichlet noise, so plain PUCT faces the
        // raw 1e-6 mate prior exactly as in the tactical suite.
        let pos = crate::parse_fen("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1").unwrap();
        let moves = legal_moves_python_order(&pos);
        let mate_index = moves
            .iter()
            .position(|m| crate::move_uci(*m) == "a1a8")
            .expect("Ra8 legal");
        let mut cfg = SelfPlayConfig::default();
        cfg.simulations = 64;
        cfg.dirichlet_fraction = 0.0;
        cfg.forced_playouts = forced;
        // Force every zero-visit move (budget >= legal moves) so this
        // tests the forced mechanism itself, not hybrid selection
        // luck; hybrid selection has its own tests below.
        cfg.forced_budget = 24;
        cfg.forced_uniform_floor = 24;
        let mut sp = ParallelSelfPlay::new(MateBlindEvaluator, cfg, 12345);
        let mut states = vec![bare_state(pos)];
        sp.initialize_roots(&mut states);
        for _ in 0..64 {
            sp.simulate_once(&mut states);
        }
        let state = states.pop().unwrap();
        let root = state.root.as_ref().unwrap();
        (
            root.child_visits(),
            pruned_delta_visits(
                &state.snapshot_visits,
                &root.child_visits(),
                &state.forced_counts,
            ),
            mate_index,
        )
    }

    #[test]
    fn forced_playouts_find_mate_plain_search_misses() {
        let (plain_visits, _, mate) = mate_search(false);
        assert_eq!(plain_visits[mate], 0, "plain 64-sim PUCT must miss Ra8#");
        let (visits, pruned, mate) = mate_search(true);
        assert!(visits[mate] > 1, "mate visited beyond forced visit: {visits:?}");
        let best = pruned.iter().enumerate().max_by_key(|(_, v)| **v).unwrap().0;
        assert_eq!(best, mate, "pruned visits {pruned:?}");
        assert!(pruned[mate] >= 10, "PUCT exploited mate: {pruned:?}");
    }

    #[test]
    fn pruning_removes_forced_visits_only() {
        assert_eq!(pruned_visits(&[1, 10, 5], &[1, 1, 0]), vec![0, 9, 5]);
        assert_eq!(pruned_visits(&[1, 1], &[1, 1]), vec![1, 1]);
        assert_eq!(pruned_visits(&[0, 0], &[0, 0]), vec![0, 0]);
    }

    #[test]
    fn delta_targets_exclude_carried_and_forced() {
        // Snapshot (carried): move0 40 visits, move1 10. Fresh:
        // move0 +5 (1 forced), move1 +20 (1 forced), move2 +3 forced
        // only. Target visits: [4, 19, 0] — carried 50 excluded.
        let snapshot = [40, 10, 0];
        let current = [45, 30, 3];
        let forced = [1, 1, 3];
        assert_eq!(delta_visits(&snapshot, &current), vec![5, 20, 3]);
        assert_eq!(
            pruned_delta_visits(&snapshot, &current, &forced),
            vec![4, 19, 0]
        );
    }

    #[test]
    fn fresh_root_value_excludes_carried_and_forced_backups() {
        // Child value_sums are child-perspective. Carried: move0
        // snapshot 40 visits / +36 value (looks great for opponent,
        // i.e. terrible stale root value). Fresh non-forced: move0
        // 4 visits with child value -3.2 (root Q +0.8), move1 19
        // visits child value +9.5 (root Q -0.5). Forced backups:
        // move0 1 forced child value +1 (blunder), move2 only forced.
        let snapshot_visits = [40, 10, 0];
        let current_visits = [45, 30, 1];
        let snapshot_vs = [36.0, 0.0, 0.0];
        // move0 delta value = -3.2 + 1.0 = -2.2; move1 delta = 9.5
        // (forced child value 0.5 included, so non-forced = 9.0...
        // set forced_vs[1] = 0.5 => fresh = 9.0, Q = -9/19).
        let current_vs = [36.0 - 2.2, 9.5, 1.0];
        let forced_counts = [1, 1, 1];
        let forced_vs = [1.0, 0.5, 1.0];
        let v = fresh_root_value(
            &snapshot_visits,
            &current_visits,
            &snapshot_vs,
            &current_vs,
            &forced_counts,
            &forced_vs,
        )
        .expect("fresh non-forced sims exist");
        // (3.2 - 9.0) / (4 + 19) = -5.8/23.
        assert!((v - (-5.8 / 23.0)).abs() < 1e-6, "v {v}");
        // No non-forced fresh sims => None (no resign evidence).
        assert_eq!(
            fresh_root_value(&[0, 0], &[1, 1], &[0.0, 0.0], &[1.0, -1.0], &[1, 1], &[1.0, -1.0]),
            None
        );
    }

    #[test]
    fn forced_plan_hybrid_quota_plus_uniform_floor() {
        // 10 zero-visit moves, priors strictly decreasing by index,
        // plus 2 carried moves that must never be forced.
        let mut visits = vec![0u32; 10];
        visits.extend([5, 3]);
        let priors: Vec<f32> = (0..12).map(|i| (12 - i) as f32 / 78.0).collect();
        let mut rng = Rng::new(7);
        // Budget 6, floor 2 => quota top-4 by prior (indices 0..3)
        // guaranteed; 2 uniform from remaining zero-visit (4..9).
        let plan = plan_forced_playouts(&visits, &priors, 128, 6, 2, &mut rng);
        assert_eq!(plan.len(), 6);
        for i in 0..4 {
            assert!(plan.contains(&i), "quota move {i} missing: {plan:?}");
        }
        let floor_picks: Vec<usize> = plan.iter().copied().filter(|i| *i >= 4).collect();
        assert_eq!(floor_picks.len(), 2);
        assert!(floor_picks.iter().all(|i| (4..10).contains(i)));
        assert!(!plan.contains(&10) && !plan.contains(&11), "carried forced");
        let mut sorted = plan.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 6, "no duplicates");
        // Budget above zero-visit count forces all zero-visit moves.
        let plan = plan_forced_playouts(&visits, &priors, 128, 24, 4, &mut rng);
        assert_eq!(plan.len(), 10);
        assert!(plan.iter().all(|&i| visits[i] == 0));
        // Floor = budget => purely uniform (old behavior).
        let plan = plan_forced_playouts(&visits, &priors, 128, 6, 6, &mut rng);
        assert_eq!(plan.len(), 6);
        assert!(plan.iter().all(|&i| visits[i] == 0));
    }

    #[test]
    fn winning_threefold_flag_from_last_root_value() {
        let mut state = bare_state(Chess::default());
        state.termination = "Termination.THREEFOLD_REPETITION".to_string();
        state.last_root_value = Some(0.8);
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(state, 0.0);
        assert!(game.winning_threefold);
        let mut state = bare_state(Chess::default());
        state.termination = "Termination.THREEFOLD_REPETITION".to_string();
        state.last_root_value = Some(0.3);
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(state, 0.0);
        assert!(!game.winning_threefold);
        let mut state = bare_state(Chess::default());
        state.termination = "Termination.CHECKMATE".to_string();
        state.last_root_value = Some(-0.9);
        let game = ParallelSelfPlay::<UniformBatchEvaluator>::finish(state, 0.0);
        assert!(!game.winning_threefold);
    }

    #[test]
    fn delta_disagreement_and_forced_revisit_instrumentation() {
        // Engineered root: move0 carried 50 + fresh 10, move1
        // fresh 10 (1 forced, revisited 9 extra), move2 forced
        // only (1 forced, never revisited).  Delta argmax ties
        // move0/move1 at 9 pruned... make move1 fresh 11 so
        // pruned delta = [10, 10, 0] tie -> first-max move0;
        // total pruned = [60, 10, 0] -> move0: no total
        // disagreement.  Q: move0 child value_sum +30/60 (root Q
        // -0.5), move1 child value_sum -5/11 (root Q ~+0.45
        // after forced exclusion) -> Q argmax move1 != delta
        // move0: Q disagreement counted.
        let mut sp = ParallelSelfPlay::new(
            UniformBatchEvaluator { value: 0.0 }, config(), 3);
        let pos = Chess::default();
        let moves = legal_moves_python_order(&pos);
        let n = moves.len();
        let mut root = Node::default();
        root.expand(moves, vec![1.0 / n as f32; n]);
        let set_child = |root: &mut Node, i: usize, visits: u32, value_sum: f32| {
            let mut child = Node::default();
            child.visit_count = visits;
            child.value_sum = value_sum;
            root.children[i] = Some(Box::new(child));
        };
        set_child(&mut root, 0, 60, 30.0);
        set_child(&mut root, 1, 11, -5.0);
        set_child(&mut root, 2, 1, 1.0);
        root.visit_count = 72;
        let mut state = bare_state(pos);
        state.snapshot_visits = vec![0; n];
        state.snapshot_visits[0] = 50;
        state.snapshot_value_sums = vec![0.0; n];
        state.snapshot_value_sums[0] = 25.0;
        state.forced_counts = vec![0; n];
        state.forced_counts[1] = 1;
        state.forced_counts[2] = 1;
        state.forced_value_sums = vec![0.0; n];
        state.forced_value_sums[1] = 0.0;
        state.forced_value_sums[2] = 1.0;
        state.root = Some(root);
        sp.advance(&mut state);
        let s = &sp.stats;
        assert_eq!(s.delta_instrumented_searches, 1);
        assert_eq!(s.searches_with_carried, 1);
        assert_eq!(s.delta_total_disagreements, 0);
        assert_eq!(s.delta_q_disagreements, 1);
        assert_eq!(s.forced_moves, 2);
        assert_eq!(s.forced_revisited_moves, 1, "move1 revisited, move2 not");
        assert_eq!(s.forced_revisit_extra_visits, 10);
        assert!((s.forced_revisit_rate() - 0.5).abs() < 1e-9);
        assert!((s.delta_q_disagreement_rate() - 1.0).abs() < 1e-9);
        // Merge sums every counter.
        let mut merged = SelfPlayStats::default();
        merged.merge(s);
        merged.merge(s);
        assert_eq!(merged.forced_moves, 4);
        assert_eq!(merged.delta_q_disagreements, 2);
    }

    #[test]
    fn total_q_argmax_excludes_forced_backups() {
        // Move0: 1 forced visit, child value -1 (root Q +1 if
        // counted) -- excluded, no non-forced visits.  Move1: 4
        // visits child value +2 (root Q -0.5).  Argmax = move1.
        assert_eq!(
            total_q_argmax(&[1, 4], &[-1.0, 2.0], &[1, 0], &[-1.0, 0.0]),
            Some(1)
        );
        assert_eq!(total_q_argmax(&[1], &[-1.0], &[1], &[-1.0]), None);
        assert_eq!(argmax_first_u32(&[5, 9, 9, 1]), 1);
    }

    #[test]
    fn queued_play_claims_exactly_total_games() {
        // Shared-queue refill: two workers, parallel 2 each, 7
        // games total claimed from one atomic counter.
        use std::sync::atomic::AtomicUsize;
        let counter = AtomicUsize::new(0);
        let mut cfg = config();
        cfg.max_plies = 12;
        cfg.resign_value = 0.0;
        let mut played = 0usize;
        for w in 0..2 {
            let mut sp = ParallelSelfPlay::new(
                UniformBatchEvaluator { value: 0.0 }, cfg.clone(), 100 + w);
            let games = sp.play_games_queued(7, 2, &counter, None);
            played += games.len();
        }
        assert_eq!(played, 7);
        // Static path unchanged: exact share.
        let mut sp = ParallelSelfPlay::new(
            UniformBatchEvaluator { value: 0.0 }, cfg, 5);
        assert_eq!(sp.play_games(3, 2).len(), 3);
    }

    #[test]
    fn fresh_root_anchor_set_from_evaluator_value() {
        // initialize_roots must anchor fresh-root FPU at the
        // evaluator's root value (v6 finding 5), incl. pool side.
        let mut sp = ParallelSelfPlay::new(
            UniformBatchEvaluator { value: 0.9 }, config(), 9);
        let mut states = vec![bare_state(Chess::default())];
        sp.initialize_roots(&mut states);
        let root = states[0].root.as_ref().unwrap();
        assert_eq!(root.visit_count, 0);
        assert_eq!(root.fpu_anchor, Some(0.9));
        assert!((root.fpu_parent_q() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn max_plies_termination() {
        let eval = UniformBatchEvaluator { value: 0.0 };
        let mut cfg = config();
        cfg.max_plies = 10;
        cfg.resign_value = 0.0; // disabled
        let mut sp = ParallelSelfPlay::new(eval, cfg, 1);
        let games = sp.play_games(1, 1);
        assert!(games[0].plies <= 10);
        if games[0].plies == 10 {
            assert_eq!(games[0].termination, "max_plies");
            assert_eq!(games[0].result, 0.0);
            assert!(games[0].examples.iter().all(|e| e.result == 0.0));
        }
    }
}
