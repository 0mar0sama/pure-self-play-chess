//! Rust prototype for Omar's pure self-play chess engine.
//!
//! Board/movegen: shakmaty 0.30 (crates.io, fetched 2026-12-21).
//! Encoding and move indices mirror `src/azchess/encoding.py` exactly:
//! 20 planes side-to-move perspective (18 legacy + plane 18
//! 2nd-occurrence / plane 19 claimable-draw, fixed-v5), 4672
//! AlphaZero policy indices.
//! Equivalence proven against Python vectors in tests/fixtures/vectors.json
//! (scripts/gen_rust_vectors.py). Pure recipe unchanged; Stockfish
//! never teaches, measurement only.

use shakmaty::{CastlingSide, Chess, Color, EnPassantMode, Move, Position, Role};

pub mod evaluator;
pub mod history;
pub mod progress;
pub mod replay;
pub mod rng;
pub mod selfplay;

pub const INPUT_PLANES: usize = 20;
pub const LEGACY_INPUT_PLANES: usize = 18;
pub const POLICY_SIZE: usize = 8 * 8 * 73;

const QUEEN_DIRECTIONS: [(i32, i32); 8] = [
    (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1),
];
const KNIGHT_OFFSETS: [(i32, i32); 8] = [
    (1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2),
];
const UNDER_PROMOTIONS: [Role; 3] = [Role::Knight, Role::Bishop, Role::Rook];

pub fn parse_fen(fen: &str) -> Result<Chess, String> {
    let parsed: shakmaty::fen::Fen = fen.parse().map_err(|e| format!("{e}"))?;
    parsed
        .into_position(shakmaty::CastlingMode::Standard)
        .map_err(|e| format!("{e:?}"))
}

/// 20x8x8 f32 planes, side-to-move, identical layout to Python
/// encode_board.  No history: plane 18 = 0 (first occurrence),
/// plane 19 = fifty-move claimable only (Python can_claim_draw on
/// a FEN board).  Self-play uses encode_board_with_state.
pub fn encode_board(pos: &Chess) -> [f32; INPUT_PLANES * 64] {
    encode_board_with_state(
        pos,
        history::RepetitionState::from_pos_no_history(pos),
    )
}

/// encode_board with repetition/claim planes from the position's
/// state in the game history (fixed-v5): plane 18 = occurrence
/// count >= 2, plane 19 = side to move can claim a draw now
/// (threefold or fifty-move claimable), constant 1.0/0.0.
/// Mirrors Python encode_board exactly.
pub fn encode_board_with_state(
    pos: &Chess,
    state: history::RepetitionState,
) -> [f32; INPUT_PLANES * 64] {
    let mut planes = [0f32; INPUT_PLANES * 64];
    let turn = pos.turn();
    let flip: u32 = if turn == Color::White { 0 } else { 56 };
    let board = pos.board();
    let roles = [
        board.pawns().0, board.knights().0, board.bishops().0,
        board.rooks().0, board.queens().0, board.kings().0,
    ];
    let own = if turn == Color::White { board.white().0 } else { board.black().0 };
    let opp_bb = if turn == Color::White { board.black().0 } else { board.white().0 };
    for (offset, color_bb) in [(0usize, own), (6usize, opp_bb)] {
        for (piece_index, role_bb) in roles.iter().enumerate() {
            let mut bb = role_bb & color_bb;
            while bb != 0 {
                let square = bb.trailing_zeros() ^ flip;
                planes[(offset + piece_index) * 64 + square as usize] = 1.0;
                bb &= bb - 1;
            }
        }
    }
    let castles = pos.castles();
    let opp = turn.other();
    if castles.has(turn, CastlingSide::KingSide) { planes[12*64..13*64].fill(1.0); }
    if castles.has(turn, CastlingSide::QueenSide) { planes[13*64..14*64].fill(1.0); }
    if castles.has(opp, CastlingSide::KingSide) { planes[14*64..15*64].fill(1.0); }
    if castles.has(opp, CastlingSide::QueenSide) { planes[15*64..16*64].fill(1.0); }
    // Python raw ep_square (any double push) = Always mode.
    if let Some(ep) = pos.ep_square(EnPassantMode::Always) {
        planes[16 * 64 + ((ep as u32) ^ flip) as usize] = 1.0;
    }
    planes[17*64..18*64].fill(pos.halfmoves().min(100) as f32 / 100.0);
    if state.count >= 2 {
        planes[18*64..19*64].fill(1.0);
    }
    if state.claimable_draw {
        planes[19*64..20*64].fill(1.0);
    }
    planes
}

/// Legacy count-only encoding (fixed-v4 plane semantics minus
/// plane 19, which is always 0 here).  Kept so out-of-tree
/// callers (examples/, benches) still compile; new code must use
/// encode_board_with_state -- this wrapper cannot represent a
/// claimable position.
pub fn encode_board_with_repetition(
    pos: &Chess,
    repetition_count: usize,
) -> [f32; INPUT_PLANES * 64] {
    encode_board_with_state(
        pos,
        history::RepetitionState {
            count: repetition_count,
            claimable_draw: false,
        },
    )
}

/// shakmaty Castle to() = rook square; python-chess = king g/c square.
fn move_to_square(m: Move) -> u32 {
    match m {
        Move::Castle { king, rook } => {
            let rank = (king as u32) & 56;
            if (rook as u32 & 7) > (king as u32 & 7) { rank | 6 } else { rank | 2 }
        }
        _ => m.to() as u32,
    }
}

pub fn encode_move(pos: &Chess, m: Move) -> usize {
    let flip: u32 = if pos.turn() == Color::White { 0 } else { 56 };
    let from = (m.from().expect("no drops") as u32) ^ flip;
    let to = move_to_square(m) ^ flip;
    let dx = (to & 7) as i32 - (from & 7) as i32;
    let dy = (to >> 3) as i32 - (from >> 3) as i32;
    let promotion = match m { Move::Normal { promotion, .. } => promotion, _ => None };
    let plane: usize =
        if let Some(p) = promotion.filter(|p| UNDER_PROMOTIONS.contains(p)) {
            assert!(dy == 1 && (-1..=1).contains(&dx));
            64 + UNDER_PROMOTIONS.iter().position(|r| *r == p).unwrap() * 3 + (dx + 1) as usize
        } else if let Some(i) = KNIGHT_OFFSETS.iter().position(|o| *o == (dx, dy)) {
            56 + i
        } else {
            let distance = dx.abs().max(dy.abs());
            assert!((1..=7).contains(&distance));
            assert!(dx == 0 || dy == 0 || dx.abs() == dy.abs());
            let dir = (dx.signum(), dy.signum());
            QUEEN_DIRECTIONS.iter().position(|d| *d == dir).unwrap() * 7
                + (distance - 1) as usize
        };
    from as usize * 73 + plane
}

pub fn move_uci(m: Move) -> String {
    let sq = |s: u32| format!("{}{}", (b'a' + (s & 7) as u8) as char, (b'1' + (s >> 3) as u8) as char);
    let promo = match m {
        Move::Normal { promotion: Some(p), .. } => match p {
            Role::Queen => "q", Role::Rook => "r", Role::Bishop => "b", Role::Knight => "n", _ => "",
        },
        _ => "",
    };
    format!("{}{}{}", sq(m.from().expect("no drops") as u32), sq(move_to_square(m)), promo)
}

pub fn legal_move_indices(pos: &Chess) -> Vec<(Move, usize)> {
    pos.legal_moves().into_iter().map(|m| (m, encode_move(pos, m))).collect()
}

/// Legal moves in python-chess `generate_legal_moves` order.
///
/// Move order matters beyond cosmetics: PUCT selection and argmax break
/// ties by first occurrence, and Dirichlet noise is assigned per index,
/// so matching Python's order removes a needless distribution difference.
///
/// python-chess order (not in check): non-pawn moves (from-square
/// descending, then to-square descending), castling (kingside rook
/// first), pawn captures (from desc, to desc, promotions Q/R/B/N),
/// pawn single pushes (to desc, promotions Q/R/B/N), pawn double
/// pushes (to desc), en-passant captures (from desc).
/// In check (`_generate_evasions`): king moves first (to desc), then
/// the same pseudo-legal categories for non-king moves, en passant last.
pub fn legal_moves_python_order(pos: &Chess) -> Vec<Move> {
    let mut moves: Vec<Move> = pos.legal_moves().into_iter().collect();
    let in_check = pos.is_check();
    moves.sort_by_key(|m| python_order_key(*m, in_check));
    moves
}

fn python_order_key(m: Move, in_check: bool) -> (u8, i32, i32, u8) {
    // Sort ascending; descending squares via negation.
    let from = m.from().map(|s| s as i32).unwrap_or(0);
    let to = move_to_square(m) as i32;
    let promo_rank = match m {
        Move::Normal { promotion: Some(p), .. } => match p {
            Role::Queen => 0,
            Role::Rook => 1,
            Role::Bishop => 2,
            Role::Knight => 3,
            _ => 4,
        },
        _ => 0,
    };
    match m {
        Move::Castle { rook, .. } => (1, -(rook as i32), 0, 0),
        Move::EnPassant { .. } => (5, -from, 0, 0),
        Move::Normal { role, capture, .. } => {
            if role == Role::King && in_check {
                (0, -to, 0, 0) // evasions: king moves first, to desc
            } else if role != Role::Pawn {
                // Non-pawn (incl. king when not in check): from desc, to desc.
                // In check these come after king moves but keep category
                // order relative to pawn moves, so shift by +1 via base 1
                // is wrong for castling (impossible in check); use 1.
                (if in_check { 1 } else { 0 }, -from, -to, 0)
            } else if capture.is_some() {
                (2, -from, -to, promo_rank)
            } else if (to - from).abs() == 16 {
                (4, -to, 0, 0) // double push
            } else {
                (3, -to, 0, promo_rank) // single push
            }
        }
        Move::Put { .. } => (6, 0, 0, 0),
    }
}

pub fn legal_move_indices_python_order(pos: &Chess) -> Vec<(Move, usize)> {
    legal_moves_python_order(pos)
        .into_iter()
        .map(|m| (m, encode_move(pos, m)))
        .collect()
}

/// Mate/stalemate/insufficient + fifty-move, without history.
/// Self-play uses history::search_terminal_value (adds threefold).
pub fn is_terminal(pos: &Chess) -> bool {
    pos.is_checkmate() || pos.is_stalemate() || pos.is_insufficient_material()
        || pos.halfmoves() >= 100
}

pub fn terminal_value(pos: &Chess) -> Option<f32> {
    if pos.is_checkmate() { Some(-1.0) }
    else if is_terminal(pos) { Some(0.0) }
    else { None }
}

pub mod mcts {
    //! PUCT with low-simulation constants (2026-12-23 review, Omar
    //! approved "fix all"): c_puct=0.8 (was AlphaZero's 1.5, which at
    //! 64-128 sims made the exploration bonus larger than the whole Q
    //! range so search just sharpened the prior), FPU reduction 0.2
    //! (was Q=0 for unvisited children), Dirichlet alpha 0.3 with
    //! fraction 0.1 (was 0.25). Lazy children, tree reuse by carrying
    //! the played child. Search semantics: root expanded once (value
    //! discarded), each simulation selects down expanded nodes until a
    //! terminal position or an unexpanded leaf, evaluates/expands the
    //! leaf, backs the value up flipping sign per ply.
    //!
    //! Sign convention (load-bearing for FPU): every node's
    //! `value_sum / visit_count` is the mean value from the perspective
    //! of the side to move AT THAT NODE (backup flips sign per ply).
    //! So a visited child's Q from the parent's perspective is
    //! `-child.mean_value()`, and the parent's own mean value
    //! `node.mean_value()` is already in the parent side-to-move
    //! perspective that child Qs are compared in.
    use super::*;
    use crate::history::{
        entry_after, repetition_state, search_terminal_value, HistEntry,
        RepetitionState,
    };
    use crate::rng::Rng;

    pub const C_PUCT: f32 = 0.8;
    pub const FPU_REDUCTION: f32 = 0.2;
    pub const DIRICHLET_ALPHA: f32 = 0.3;
    pub const DIRICHLET_FRACTION: f32 = 0.1;

    pub trait Evaluator {
        /// Priors aligned to legal_moves_python_order(pos), value for
        /// the side to move.
        fn evaluate(&self, pos: &Chess) -> (Vec<f32>, f32);

        /// Evaluate with repetition occurrence count (legacy);
        /// default ignores it (uniform/test doubles).
        fn evaluate_with_repetition(
            &self,
            pos: &Chess,
            _repetition_count: usize,
        ) -> (Vec<f32>, f32) {
            self.evaluate(pos)
        }

        /// Evaluate with full repetition/claim state (fixed-v5
        /// planes 18/19).  Default forwards only the count to the
        /// legacy method; real evaluators override this so plane
        /// 19 (claimable draw) reaches the net.
        fn evaluate_with_state(
            &self,
            pos: &Chess,
            state: RepetitionState,
        ) -> (Vec<f32>, f32) {
            self.evaluate_with_repetition(pos, state.count)
        }
    }
    pub struct UniformEvaluator;
    impl Evaluator for UniformEvaluator {
        fn evaluate(&self, pos: &Chess) -> (Vec<f32>, f32) {
            let n = pos.legal_moves().len();
            (vec![1.0 / n.max(1) as f32; n], 0.0)
        }
    }

    #[derive(Default)]
    pub struct Node {
        pub visit_count: u32,
        pub value_sum: f32,
        /// Network value at expansion (side-to-move perspective),
        /// used as the FPU anchor while `visit_count == 0` (v6,
        /// review v4 finding 5).  A freshly expanded root has no
        /// backups yet, so without this its unvisited children got
        /// Q = 0 - fpu_reduction regardless of how won/lost the
        /// position is; interior/reused nodes were anchored by
        /// their mean.  Once backups land, `mean_value` takes over
        /// and the anchor is ignored.  Deliberately NOT a seeded
        /// visit: visit counts, delta snapshots and sqrt(N) PUCT
        /// terms keep their existing semantics.
        pub fpu_anchor: Option<f32>,
        pub moves: Option<Vec<Move>>,
        pub priors: Option<Vec<f32>>,
        pub base_priors: Option<Vec<f32>>,
        /// Materialized children only, indexed like `moves`.
        pub children: Vec<Option<Box<Node>>>,
    }
    impl Node {
        pub fn mean_value(&self) -> f32 {
            if self.visit_count == 0 { 0.0 } else { self.value_sum / self.visit_count as f32 }
        }
        /// Parent Q for FPU: mean of backups once any exist, else
        /// the expansion value anchor, else 0 (never evaluated).
        pub fn fpu_parent_q(&self) -> f32 {
            if self.visit_count > 0 {
                self.value_sum / self.visit_count as f32
            } else {
                self.fpu_anchor.unwrap_or(0.0)
            }
        }
        /// Expand and record the evaluating net's value as the FPU
        /// anchor.  Every fresh-root expansion must use this (or
        /// set `fpu_anchor` after `expand`) so root FPU is anchored
        /// like interior nodes.
        pub fn expand_with_value(&mut self, moves: Vec<Move>, priors: Vec<f32>, value: f32) {
            self.expand(moves, priors);
            self.fpu_anchor = Some(value);
        }
        pub fn is_expanded(&self) -> bool { self.moves.is_some() }
        pub fn expand(&mut self, moves: Vec<Move>, priors: Vec<f32>) {
            debug_assert_eq!(moves.len(), priors.len());
            self.children = (0..moves.len()).map(|_| None).collect();
            self.base_priors = Some(priors.clone());
            self.priors = Some(priors);
            self.moves = Some(moves);
        }
        pub fn reset_priors_to_base(&mut self) { self.priors = self.base_priors.clone(); }
        pub fn child_visits(&self) -> Vec<u32> {
            match &self.moves {
                None => vec![],
                Some(m) => (0..m.len())
                    .map(|i| self.children.get(i).and_then(|c| c.as_ref()).map_or(0, |c| c.visit_count))
                    .collect(),
            }
        }
        /// Child `value_sum`s (each in the child's side-to-move
        /// perspective), 0.0 for unmaterialized children. Used for
        /// delta-target snapshots in self-play.
        pub fn child_value_sums(&self) -> Vec<f32> {
            match &self.moves {
                None => vec![],
                Some(m) => (0..m.len())
                    .map(|i| self.children.get(i).and_then(|c| c.as_ref()).map_or(0.0, |c| c.value_sum))
                    .collect(),
            }
        }
        /// Take the played child for tree reuse if it was expanded
        /// (Python: child if child is not None and child.is_expanded).
        pub fn take_expanded_child(&mut self, index: usize) -> Option<Node> {
            match self.children.get_mut(index) {
                Some(slot) => match slot.take() {
                    Some(child) if child.is_expanded() => Some(*child),
                    _ => None,
                },
                None => None,
            }
        }
    }

    /// Q of child `i` from the parent side-to-move perspective.
    ///
    /// Visited child: `-child.mean_value()` (child values are stored
    /// from the child's side-to-move perspective, hence the flip).
    /// Unvisited child (FPU, first-play urgency): `parent_q -
    /// fpu_reduction`, where `parent_q = node.fpu_parent_q()` is the
    /// parent node's mean backup value in the parent side-to-move
    /// perspective, or -- before any backup, i.e. a freshly expanded
    /// root -- the net value recorded at expansion (`fpu_anchor`,
    /// v6).  The shift is uniform across unvisited children, but it
    /// is NOT ranking-neutral once some children are visited: with
    /// the old discarded root value every unvisited move scored
    /// -0.2 even in a +0.9 position, so search over-exploited the
    /// first-visited moves at fresh roots (all pool plies, ply 0,
    /// every arena/UCI search) while interior nodes were anchored
    /// correctly. The old FPU Q=0 was
    /// asymmetric: in a lost position (parent_q ~ -0.9) every
    /// unvisited move looked like a draw and search sprayed visits
    /// into junk; in a won position unvisited moves looked worse than
    /// they were. Anchoring to parent_q - 0.2 keeps unvisited moves
    /// slightly pessimistic relative to what search currently believes
    /// about the position, in both directions.
    pub fn child_q(node: &Node, i: usize, fpu_reduction: f32) -> f32 {
        match node.children.get(i).and_then(|c| c.as_ref()) {
            Some(c) if c.visit_count > 0 => -(c.value_sum / c.visit_count as f32),
            _ => node.fpu_parent_q() - fpu_reduction,
        }
    }

    /// PUCT selection, first-max tie-breaking.
    pub fn select_child(node: &Node, c_puct: f32, fpu_reduction: f32) -> usize {
        let moves = node.moves.as_ref().unwrap();
        let priors = node.priors.as_ref().unwrap();
        let sqrt_parent = (node.visit_count.max(1) as f32).sqrt();
        let (mut best, mut best_score) = (0usize, f32::NEG_INFINITY);
        for i in 0..moves.len() {
            let visits = node.children.get(i).and_then(|c| c.as_ref()).map_or(0, |c| c.visit_count);
            let q = child_q(node, i, fpu_reduction);
            let score = q + c_puct * priors[i] * sqrt_parent / (1 + visits) as f32;
            if score > best_score { best_score = score; best = i; }
        }
        best
    }

    /// Root Dirichlet noise: priors = (1-fraction)*prior + fraction*noise.
    pub fn add_dirichlet_noise(node: &mut Node, alpha: f64, fraction: f32, rng: &mut Rng) {
        let n = match &node.moves { Some(m) if !m.is_empty() => m.len(), _ => return };
        let noise = rng.dirichlet(alpha, n);
        let priors = node.priors.as_mut().unwrap();
        for (p, noise_value) in priors.iter_mut().zip(noise) {
            *p = (1.0 - fraction) * *p + fraction * noise_value as f32;
        }
    }

    /// Single-position search (arena/UCI style). Self-play uses the
    /// batched loop in crate::selfplay, which shares Node/select_child.
    /// `hist` is the game history ending at `pos` (for threefold).
    pub fn search<E: Evaluator>(root: &mut Node, pos: &Chess, hist: &[HistEntry], sims: u32, eval: &E) {
        if search_terminal_value(pos, hist).is_some() { return; }
        if root.moves.is_none() {
            let moves = legal_moves_python_order(pos);
            let (priors, value) =
                eval.evaluate_with_state(pos, repetition_state(pos, hist));
            // Anchor fresh-root FPU at the net's root value (v6);
            // discarding it left unvisited Q at -fpu_reduction.
            root.expand_with_value(moves, priors, value);
        }
        let mut hist = hist.to_vec();
        for _ in 0..sims { simulate(root, pos.clone(), &mut hist, eval); }
    }

    fn simulate<E: Evaluator>(node: &mut Node, pos: Chess, hist: &mut Vec<HistEntry>, eval: &E) -> f32 {
        if let Some(v) = search_terminal_value(&pos, hist) {
            node.visit_count += 1; node.value_sum += v; return v;
        }
        if node.moves.is_none() {
            let moves = legal_moves_python_order(&pos);
            let (priors, value) =
                eval.evaluate_with_state(&pos, repetition_state(&pos, hist));
            node.expand_with_value(moves, priors, value);
            node.visit_count += 1; node.value_sum += value; return value;
        }
        let idx = select_child(node, C_PUCT, FPU_REDUCTION);
        let mv = node.moves.as_ref().unwrap()[idx];
        let mut child_pos = pos.clone();
        child_pos.play_unchecked(mv);
        hist.push(entry_after(&pos, mv, &child_pos));
        let child = node.children[idx].get_or_insert_with(|| Box::new(Node::default()));
        let value = -simulate(child, child_pos, hist, eval);
        hist.pop();
        node.visit_count += 1; node.value_sum += value; value
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn node_with(parent_visits: u32, parent_value_sum: f32) -> Node {
            let pos = Chess::default();
            let moves = legal_moves_python_order(&pos);
            let n = moves.len();
            let mut node = Node::default();
            node.expand(moves, vec![1.0 / n as f32; n]);
            node.visit_count = parent_visits;
            node.value_sum = parent_value_sum;
            node
        }

        #[test]
        fn fpu_unvisited_child_q_is_parent_q_minus_reduction() {
            // Parent mean +0.5 (parent side to move is winning):
            // unvisited child Q = 0.5 - 0.2 = 0.3, NOT the old 0.0.
            let node = node_with(10, 5.0);
            assert!((child_q(&node, 0, 0.2) - 0.3).abs() < 1e-6);
            // Parent mean -0.9 (lost): unvisited Q = -1.1, so junk
            // moves no longer look like draws in a lost position.
            let node = node_with(10, -9.0);
            assert!((child_q(&node, 0, 0.2) - (-1.1)).abs() < 1e-6);
            // Unvisited parent without an anchor (never evaluated):
            // parent_q = 0, Q = -0.2 uniformly for every child.
            let node = node_with(0, 0.0);
            assert!((child_q(&node, 0, 0.2) - (-0.2)).abs() < 1e-6);
            assert!((child_q(&node, 5, 0.2) - (-0.2)).abs() < 1e-6);
        }

        #[test]
        fn fresh_root_fpu_anchored_at_expansion_value() {
            // v6 (review v4 finding 5): fresh root, no backups yet,
            // net says +0.9: unvisited Q = 0.9 - 0.2 = 0.7, not the
            // old discarded-value -0.2.  Lost root -0.9: Q = -1.1.
            let pos = Chess::default();
            let moves = legal_moves_python_order(&pos);
            let n = moves.len();
            let mut root = Node::default();
            root.expand_with_value(moves.clone(), vec![1.0 / n as f32; n], 0.9);
            assert_eq!(root.visit_count, 0, "anchor is not a seeded visit");
            assert!((child_q(&root, 0, 0.2) - 0.7).abs() < 1e-6);
            // First backup lands: mean takes over from the anchor.
            root.visit_count = 1;
            root.value_sum = 0.5;
            assert!((child_q(&root, 0, 0.2) - 0.3).abs() < 1e-6);
            let mut root = Node::default();
            root.expand_with_value(moves, vec![1.0 / n as f32; n], -0.9);
            assert!((child_q(&root, 0, 0.2) - (-1.1)).abs() < 1e-6);
        }

        #[test]
        fn visited_child_q_flips_child_perspective() {
            // Child mean -0.4 from the child's side-to-move
            // perspective = +0.4 for the parent.
            let mut node = node_with(10, 5.0);
            let mut child = Node::default();
            child.visit_count = 4;
            child.value_sum = -1.6;
            node.children[0] = Some(Box::new(child));
            assert!((child_q(&node, 0, 0.2) - 0.4).abs() < 1e-6);
            // Materialized but unvisited child still gets FPU.
            node.children[1] = Some(Box::new(Node::default()));
            assert!((child_q(&node, 1, 0.2) - 0.3).abs() < 1e-6);
        }
    }
}
