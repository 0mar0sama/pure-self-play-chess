//! Position history, repetition, and terminal/outcome logic mirroring
//! python-chess semantics as used by the Python recipe:
//!
//! - Search terminal: checkmate, stalemate, insufficient material,
//!   seventyfive-move, fivefold repetition, halfmove clock >= 100,
//!   or a claimable draw (fixed-v5: aligned with the game claim
//!   rule below; previously only the actual third occurrence was
//!   terminal in search, so claimable positions were net-evaluated
//!   as leaves and never scored as the exact draws the game rules
//!   say they are -- review v3 #2). Terminal value: -1 for
//!   checkmate (side to move is mated), else 0. Checkmate takes
//!   precedence over a simultaneous draw claim, as in
//!   `outcome(claim_draw=True)` order.
//! - Game end (`board.outcome(claim_draw=True)` after each played move),
//!   in python-chess order: checkmate, insufficient material, stalemate,
//!   seventyfive-move, fivefold, fifty-move CLAIM, threefold CLAIM.
//!   The claim rules are python-chess's: fifty is claimable at halfmove
//!   99 if a non-zeroing legal move reaches 100, and threefold is
//!   claimable if the current position occurred 3 times OR a legal move
//!   reaches a position that already occurred twice. That ends games one
//!   ply before the third occurrence is actually played. Replicated
//!   exactly (it is the current Python behavior), flagged in README.
//! - Repetition counting (`is_repetition` / claim counter): counts the
//!   current position plus earlier positions back to (and including) the
//!   position reached by the last irreversible move; positions before
//!   that move are not counted. Irreversible (python-chess
//!   `is_irreversible`, evaluated in the position before the move): pawn
//!   move, capture, move reducing castling rights, or any move made
//!   while a legal en-passant capture exists.
//! - Transposition key (python-chess `_transposition_key`): piece
//!   bitboards by role and color, side to move, clean castling rights,
//!   en-passant square only if a legal en-passant capture exists.

use shakmaty::{Chess, Color, EnPassantMode, Move, Position, Role, Square};

use crate::legal_moves_python_order;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PositionKey {
    pub roles: [u64; 6], // pawns, knights, bishops, rooks, queens, kings
    pub colors: [u64; 2], // white, black
    pub white_to_move: bool,
    pub castling_rights: u64, // rook squares, python-chess clean rights
    pub ep_square: i8,        // -1 if none / no legal ep capture
}

impl PositionKey {
    pub fn from_pos(pos: &Chess) -> PositionKey {
        let board = pos.board();
        PositionKey {
            roles: [
                board.pawns().0,
                board.knights().0,
                board.bishops().0,
                board.rooks().0,
                board.queens().0,
                board.kings().0,
            ],
            colors: [board.white().0, board.black().0],
            white_to_move: pos.turn() == Color::White,
            castling_rights: pos.castles().castling_rights().0,
            ep_square: match legal_ep_square(pos) {
                Some(sq) => sq as i8,
                None => -1,
            },
        }
    }

    fn hash64(&self) -> u64 {
        // FxHash-style mixing; only a pre-filter, equality is exact.
        let mut h = 0x51_7c_c1_b7_27_22_0a_95u64;
        let mut mix = |x: u64| {
            h = (h.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        };
        for v in self.roles {
            mix(v);
        }
        for v in self.colors {
            mix(v);
        }
        mix(self.castling_rights);
        mix(((self.white_to_move as u64) << 8) | (self.ep_square as i64 + 1) as u64);
        h
    }
}

/// En-passant square if a legal en-passant capture exists
/// (python-chess `ep_square if has_legal_en_passant()`).
pub fn legal_ep_square(pos: &Chess) -> Option<Square> {
    let ep = pos.ep_square(EnPassantMode::Always)?;
    let turn = pos.turn();
    let ep_idx = ep as i32;
    let file = ep_idx & 7;
    // Candidate capturer squares.
    let candidates: [Option<i32>; 2] = match turn {
        Color::White => [
            if file > 0 { Some(ep_idx - 9) } else { None },
            if file < 7 { Some(ep_idx - 7) } else { None },
        ],
        Color::Black => [
            if file > 0 { Some(ep_idx + 7) } else { None },
            if file < 7 { Some(ep_idx + 9) } else { None },
        ],
    };
    let own_pawns = pos.board().pawns().0
        & if turn == Color::White {
            pos.board().white().0
        } else {
            pos.board().black().0
        };
    for cand in candidates.into_iter().flatten() {
        if own_pawns & (1u64 << cand) != 0 {
            let from = Square::new(cand as u32);
            if pos.is_legal(Move::EnPassant { from, to: ep }) {
                return Some(ep);
            }
        }
    }
    None
}

pub fn has_legal_en_passant(pos: &Chess) -> bool {
    legal_ep_square(pos).is_some()
}

/// python-chess `is_zeroing`: pawn move or capture.
pub fn is_zeroing(m: Move) -> bool {
    match m {
        Move::Normal { role, capture, .. } => role == Role::Pawn || capture.is_some(),
        Move::EnPassant { .. } => true,
        Move::Castle { .. } | Move::Put { .. } => false,
    }
}

/// python-chess `_reduces_castling_rights`, evaluated before the move.
fn reduces_castling_rights(pos: &Chess, m: Move) -> bool {
    let cr = pos.castles().castling_rights().0;
    if cr == 0 {
        return false;
    }
    let from = m.from().map(|s| s as u32).unwrap_or(64);
    // python-chess to_square: king destination for castling. Using the
    // rook square instead also intersects `cr` for castling itself, and
    // the king-move clause below covers it either way.
    let to = m.to() as u32;
    let touched = (1u64 << from) | (1u64 << to);
    if touched & cr != 0 {
        return true;
    }
    // King move by a color that still has rights on its back rank.
    if m.role() == Role::King {
        let turn = pos.turn();
        let backrank: u64 = if turn == Color::White { 0xff } else { 0xff << 56 };
        if cr & backrank != 0 {
            return true;
        }
    }
    false
}

/// python-chess `is_irreversible(move)`, evaluated in the position
/// before the move.
pub fn is_irreversible(pos_before: &Chess, m: Move) -> bool {
    is_zeroing(m) || reduces_castling_rights(pos_before, m) || has_legal_en_passant(pos_before)
}

#[derive(Clone, Copy, Debug)]
pub struct HistEntry {
    pub key: PositionKey,
    pub hash: u64,
    /// The move that reached this position was irreversible, so
    /// repetition counting starts at this entry (earlier positions are
    /// not counted).
    pub irreversible_to_reach: bool,
}

impl HistEntry {
    pub fn new(pos: &Chess, irreversible_to_reach: bool) -> HistEntry {
        let key = PositionKey::from_pos(pos);
        HistEntry {
            hash: key.hash64(),
            key,
            irreversible_to_reach,
        }
    }
}

/// Index where repetition counting starts within `hist`
/// (hist's last entry is the current position).
fn segment_start(hist: &[HistEntry]) -> usize {
    hist.iter()
        .rposition(|e| e.irreversible_to_reach)
        .unwrap_or(0)
}

/// Occurrences of `key` in the counted segment of `hist`
/// (python-chess repetition counting; current position included when
/// `key` is the last entry's key).
pub fn repetition_count(hist: &[HistEntry], key: &PositionKey) -> usize {
    let hash = key.hash64();
    hist[segment_start(hist)..]
        .iter()
        .filter(|e| e.hash == hash && &e.key == key)
        .count()
}

/// Occurrences of the current (last) position in the counted
/// segment of `hist` — the repetition count fed to input plane 18.
/// Same counting as search_terminal_value / game_outcome, so the
/// net sees exactly the repetition state the rules use.
pub fn current_repetition_count(hist: &[HistEntry]) -> usize {
    match hist.last() {
        Some(entry) => repetition_count(hist, &entry.key),
        None => 1,
    }
}

/// Repetition/claim state fed to input planes 18/19 (fixed-v5):
/// plane 18 = count >= 2, plane 19 = claimable_draw.  Plane 19
/// was count >= 3 in fixed-v4 and dead by construction (the game
/// ends on the claimable position one ply before the third
/// occurrence is played, so no recorded root or evaluated leaf
/// ever set it; channel norm exactly 0.0 at 72,800).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RepetitionState {
    pub count: usize,
    pub claimable_draw: bool,
}

impl RepetitionState {
    /// No-history state (FEN position): count 1, claimable only
    /// via the fifty-move rule, matching Python encode_board on a
    /// FEN board (can_claim_draw with an empty move stack).
    pub fn from_pos_no_history(pos: &Chess) -> RepetitionState {
        RepetitionState {
            count: 1,
            claimable_draw: pos.halfmoves() >= 99
                && can_claim_fifty(pos, &legal_moves_python_order(pos)),
        }
    }
}

/// Full repetition/claim state of `pos` given game+search history
/// `hist` (last entry must be `pos`).  Mirrors Python
/// repetition_count + claimable_draw (can_claim_draw).
pub fn repetition_state(pos: &Chess, hist: &[HistEntry]) -> RepetitionState {
    RepetitionState {
        count: current_repetition_count(hist),
        claimable_draw: can_claim_draw(pos, hist),
    }
}

/// python-chess `can_claim_draw`: fifty-move claimable or
/// threefold claimable, for the side to move at `pos`.
pub fn can_claim_draw(pos: &Chess, hist: &[HistEntry]) -> bool {
    // Cheap gates first: fifty needs halfmove >= 99; threefold
    // needs a duplicate somewhere in the counted segment (checked
    // inside can_claim_threefold).  Legal moves are only generated
    // when a claim is actually possible.
    if pos.halfmoves() >= 99 {
        let legal = legal_moves_python_order(pos);
        if can_claim_fifty(pos, &legal) {
            return true;
        }
        return can_claim_threefold(pos, hist, &legal);
    }
    if !segment_has_duplicate(hist) {
        return false;
    }
    let legal = legal_moves_python_order(pos);
    can_claim_threefold(pos, hist, &legal)
}

/// True iff some position key occurs at least twice in the counted
/// segment.  Necessary condition for a threefold claim (current
/// count >= 3, or a move reaching a position counted twice), used
/// as an exact precheck so the common no-repetition node pays one
/// hash scan instead of legal-move generation + per-move counts.
/// Hash collisions only cause a false "possible" (the exact check
/// still runs); equal keys always have equal hashes, so a real
/// duplicate is never missed.
fn segment_has_duplicate(hist: &[HistEntry]) -> bool {
    let segment = &hist[segment_start(hist)..];
    // No parity shortcut: real histories alternate side to move,
    // but this must stay exact for any history a caller builds.
    for i in 0..segment.len() {
        for j in (i + 1)..segment.len() {
            if segment[i].hash == segment[j].hash {
                return true;
            }
        }
    }
    false
}

/// Search terminal value.  `hist` last entry must be `pos`.
/// Returns Some(-1) checkmate, Some(0) other terminal (including
/// fixed-v5 claimable draws, aligned with game_outcome's claim
/// rule), None otherwise.
pub fn search_terminal_value(pos: &Chess, hist: &[HistEntry]) -> Option<f32> {
    if pos.halfmoves() >= 100 {
        // Still checkmate first: outcome(claim_draw=True) checks
        // mate before seventyfive-move/fifty-move claims.
        if pos.is_checkmate() {
            return Some(-1.0);
        }
        return Some(0.0);
    }
    if pos.is_insufficient_material() {
        return Some(0.0);
    }
    if pos.legal_moves().is_empty() {
        return Some(if pos.is_check() { -1.0 } else { 0.0 });
    }
    // Claimable draw = exact draw terminal (fixed-v5).  Mate /
    // stalemate / insufficient material above take precedence,
    // matching game_outcome order; a claimable position is never
    // net-evaluated as a leaf again.
    if can_claim_draw(pos, hist) {
        return Some(0.0);
    }
    None
}

/// Game outcome with claim_draw=True, python-chess order.
/// Returns (termination string as Python `str(Termination.X)`,
/// result from White's perspective).
pub fn game_outcome(pos: &Chess, hist: &[HistEntry]) -> Option<(&'static str, f32)> {
    let legal = legal_moves_python_order(pos);
    if legal.is_empty() && pos.is_check() {
        let result = if pos.turn() == Color::White { -1.0 } else { 1.0 };
        return Some(("Termination.CHECKMATE", result));
    }
    if pos.is_insufficient_material() {
        return Some(("Termination.INSUFFICIENT_MATERIAL", 0.0));
    }
    if legal.is_empty() {
        return Some(("Termination.STALEMATE", 0.0));
    }
    // Seventyfive-move: halfmove >= 150 and a legal move exists
    // (legal non-empty here).
    if pos.halfmoves() >= 150 {
        return Some(("Termination.SEVENTYFIVE_MOVES", 0.0));
    }
    let key = hist.last().expect("history non-empty").key;
    if repetition_count(hist, &key) >= 5 {
        return Some(("Termination.FIVEFOLD_REPETITION", 0.0));
    }
    if can_claim_fifty(pos, &legal) {
        return Some(("Termination.FIFTY_MOVES", 0.0));
    }
    if can_claim_threefold(pos, hist, &legal) {
        return Some(("Termination.THREEFOLD_REPETITION", 0.0));
    }
    None
}

fn can_claim_fifty(pos: &Chess, legal: &[Move]) -> bool {
    // is_fifty_moves: halfmove >= 100 and a legal move exists.
    if pos.halfmoves() >= 100 {
        return !legal.is_empty();
    }
    if pos.halfmoves() >= 99 {
        for &m in legal {
            if !is_zeroing(m) {
                let mut next = pos.clone();
                next.play_unchecked(m);
                // is_fifty_moves() on the resulting position.
                if next.halfmoves() >= 100 && !next.legal_moves().is_empty() {
                    return true;
                }
            }
        }
    }
    false
}

fn can_claim_threefold(pos: &Chess, hist: &[HistEntry], legal: &[Move]) -> bool {
    // Exact precheck: a claim needs the current position counted
    // >= 3 or a reached position counted >= 2, either way some key
    // duplicated in the counted segment.
    if !segment_has_duplicate(hist) {
        return false;
    }
    let key = hist.last().expect("history non-empty").key;
    if repetition_count(hist, &key) >= 3 {
        return true;
    }
    // A legal move reaching a position already counted twice.
    for &m in legal {
        // Irreversible moves reset the repetition segment: after such
        // a move the resulting position's count in the NEW segment is
        // 1, however often it occurred before, so it can never be a
        // threefold claim. This includes EVERY move made while a
        // legal en-passant capture exists (python-chess
        // `is_irreversible` returns True for any move in that case,
        // because the ep opportunity is lost forever). The old code
        // counted the pre-move segment for those moves too and
        // over-claimed threefold when the reached position had
        // occurred twice earlier (2026-12-23 review). python-chess
        // semantics: `can_claim_threefold_repetition` counts only
        // the segment back to the last irreversible move, and a
        // claim via the next move requires that move to keep the
        // segment alive.
        if is_irreversible(pos, m) {
            continue;
        }
        let mut next = pos.clone();
        next.play_unchecked(m);
        let next_key = PositionKey::from_pos(&next);
        if repetition_count(hist, &next_key) >= 2 {
            return true;
        }
    }
    false
}

/// Convenience: play a move and return the history entry for the
/// resulting position.
pub fn entry_after(pos_before: &Chess, m: Move, pos_after: &Chess) -> HistEntry {
    HistEntry::new(pos_after, is_irreversible(pos_before, m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_fen;

    fn play_uci(pos: &Chess, uci: &str) -> (Chess, Move) {
        let m = legal_moves_python_order(pos)
            .into_iter()
            .find(|m| crate::move_uci(*m) == uci)
            .unwrap_or_else(|| panic!("illegal {uci}"));
        { let mut n = pos.clone(); n.play_unchecked(m); (n, m) }
    }

    fn game(uci_moves: &[&str]) -> (Chess, Vec<HistEntry>) {
        let mut pos = Chess::default();
        let mut hist = vec![HistEntry::new(&pos, false)];
        for uci in uci_moves {
            let (next, m) = play_uci(&pos, uci);
            hist.push(entry_after(&pos, m, &next));
            pos = next;
        }
        (pos, hist)
    }

    #[test]
    fn threefold_claim_ends_game_one_ply_early_like_python() {
        // After 3...Nf6 4.Ng1 (ply 7), Black can play ...Ng8 reaching the
        // start position for the third time, so python-chess
        // outcome(claim_draw=True) is already THREEFOLD_REPETITION,
        // while is_repetition(3) is still False. Verified vs Python.
        let (pos, hist) = game(&[
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1",
        ]);
        let key = hist.last().unwrap().key;
        // Current position occurred at ply 3 and ply 7; the claim is
        // because ...Ng8 reaches the start position (ply 0 and 4).
        assert_eq!(repetition_count(&hist, &key), 2);
        assert_eq!(
            game_outcome(&pos, &hist),
            Some(("Termination.THREEFOLD_REPETITION", 0.0))
        );
        // Fixed-v5: search terminal IS aligned with the claim rule
        // (was None: claimable leaves were net-evaluated, never
        // scored as exact draws -- review v3 #2).
        assert!(can_claim_draw(&pos, &hist));
        assert_eq!(search_terminal_value(&pos, &hist), Some(0.0));
        // Plane 19 (claimable) is set in this reachable position;
        // plane 18 (2nd occurrence) too.
        let state = repetition_state(&pos, &hist);
        assert_eq!(state, RepetitionState { count: 2, claimable_draw: true });
        let planes = crate::encode_board_with_state(&pos, state);
        assert!(planes[18 * 64..20 * 64].iter().all(|v| *v == 1.0));
    }

    #[test]
    fn threefold_actual_third_occurrence_is_search_terminal() {
        let (pos, hist) = game(&[
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ]);
        let key = hist.last().unwrap().key;
        assert_eq!(repetition_count(&hist, &key), 3);
        assert_eq!(search_terminal_value(&pos, &hist), Some(0.0));
        assert_eq!(
            game_outcome(&pos, &hist),
            Some(("Termination.THREEFOLD_REPETITION", 0.0))
        );
    }

    #[test]
    fn repetition_segment_stops_at_irreversible_move() {
        // Pawn move e4 is irreversible: start position no longer counted
        // even if pieces shuffle back to a similar setup.
        let (pos, hist) = game(&["e2e4", "g8f6", "g1f3", "f6g8", "f3g1"]);
        // Position after e4 (black to move, pawn e4) vs current (black to
        // move, pawn e4, knights home): same key, counted twice.
        let key = hist.last().unwrap().key;
        assert_eq!(repetition_count(&hist, &key), 2);
        let _ = pos;
    }

    #[test]
    fn current_repetition_count_and_planes() {
        // Startpos: 1st occurrence, not claimable -> planes 18/19 zero.
        let (pos, hist) = game(&[]);
        assert_eq!(current_repetition_count(&hist), 1);
        let planes = crate::encode_board_with_state(
            &pos, repetition_state(&pos, &hist));
        assert!(planes[18 * 64..20 * 64].iter().all(|v| *v == 0.0));
        // 2nd occurrence after one knight shuffle cycle: plane 18
        // set, not yet claimable (a move reaches a position counted
        // only once), so plane 19 zero.
        let (pos, hist) = game(&["g1f3", "g8f6", "f3g1", "f6g8"]);
        assert_eq!(current_repetition_count(&hist), 2);
        assert!(!can_claim_draw(&pos, &hist));
        let planes = crate::encode_board_with_state(
            &pos, repetition_state(&pos, &hist));
        assert!(planes[18 * 64..19 * 64].iter().all(|v| *v == 1.0));
        assert!(planes[19 * 64..20 * 64].iter().all(|v| *v == 0.0));
        // Claimable one ply before the 3rd occurrence (ply 7):
        // both planes set.  This is the reachable position fixed-v4
        // plane 19 (count >= 3) could never represent in training.
        let (pos, hist) = game(&[
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1",
        ]);
        let planes = crate::encode_board_with_state(
            &pos, repetition_state(&pos, &hist));
        assert!(planes[18 * 64..20 * 64].iter().all(|v| *v == 1.0));
        // 3rd occurrence: claimable as well.
        let (pos, hist) = game(&[
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ]);
        assert_eq!(current_repetition_count(&hist), 3);
        let planes = crate::encode_board_with_state(
            &pos, repetition_state(&pos, &hist));
        assert!(planes[18 * 64..20 * 64].iter().all(|v| *v == 1.0));
        // First 18 planes identical to legacy encoding of the board.
        let legacy = crate::encode_board(&pos);
        assert_eq!(&planes[..18 * 64], &legacy[..18 * 64]);
    }

    #[test]
    fn fifty_move_claim_at_99_like_python() {
        // Halfmove 99, quiet moves exist: claimable now.
        let pos = parse_fen("7k/8/6K1/8/8/8/8/R7 w - - 99 80").unwrap();
        let hist = vec![HistEntry::new(&pos, false)];
        assert_eq!(
            game_outcome(&pos, &hist),
            Some(("Termination.FIFTY_MOVES", 0.0))
        );
        // Fixed-v5: fifty-claimable at 99 is also a search terminal
        // (was None until halfmove >= 100) and sets plane 19 even
        // with no history (FEN parity with Python can_claim_draw).
        assert!(can_claim_draw(&pos, &hist));
        assert_eq!(search_terminal_value(&pos, &hist), Some(0.0));
        assert!(RepetitionState::from_pos_no_history(&pos).claimable_draw);
        let planes = crate::encode_board(&pos);
        assert!(planes[19 * 64..20 * 64].iter().all(|v| *v == 1.0));
        assert!(planes[18 * 64..19 * 64].iter().all(|v| *v == 0.0));
        let pos100 = parse_fen("7k/8/6K1/8/8/8/8/R7 w - - 100 80").unwrap();
        let hist100 = vec![HistEntry::new(&pos100, false)];
        assert_eq!(search_terminal_value(&pos100, &hist100), Some(0.0));
    }

    #[test]
    fn checkmate_and_stalemate_values() {
        // Fool's mate final: white to move is mated.
        let (pos, hist) = game(&["f2f3", "e7e5", "g2g4", "d8h4"]);
        assert_eq!(search_terminal_value(&pos, &hist), Some(-1.0));
        assert_eq!(
            game_outcome(&pos, &hist),
            Some(("Termination.CHECKMATE", -1.0))
        );
        let stale = parse_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let hist = vec![HistEntry::new(&stale, false)];
        assert_eq!(search_terminal_value(&stale, &hist), Some(0.0));
        assert_eq!(
            game_outcome(&stale, &hist),
            Some(("Termination.STALEMATE", 0.0))
        );
    }

    #[test]
    fn insufficient_material() {
        let pos = parse_fen("8/8/4k3/8/8/3NK3/8/8 w - - 0 1").unwrap();
        let hist = vec![HistEntry::new(&pos, false)];
        assert_eq!(
            game_outcome(&pos, &hist),
            Some(("Termination.INSUFFICIENT_MATERIAL", 0.0))
        );
    }

    #[test]
    fn threefold_claim_not_overclaimed_with_legal_en_passant() {
        // Regression (2026-12-23 review): current position has a legal
        // en-passant capture (white pawn e5, black just played d7d5).
        // Every legal move from here is irreversible in python-chess
        // semantics (the ep opportunity dies with any move), so no
        // move can claim threefold by reaching a position that
        // occurred twice before — the repetition segment resets.
        // Construct a history where the position after Ng1-f3 is
        // counted twice; the old code claimed threefold, python-chess
        // `can_claim_threefold_repetition` on this board (ep legal)
        // is False.
        let pos = parse_fen(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        )
        .unwrap();
        assert!(has_legal_en_passant(&pos));
        let (after_nf3, _) = play_uci(&pos, "g1f3");
        let hist = vec![
            HistEntry::new(&after_nf3, false),
            HistEntry::new(&after_nf3, false),
            HistEntry::new(&pos, false),
        ];
        // Sanity: the reached position really is counted twice, so
        // only the irreversibility guard prevents the claim.
        assert_eq!(
            repetition_count(&hist, &PositionKey::from_pos(&after_nf3)),
            2
        );
        let legal = legal_moves_python_order(&pos);
        assert!(!can_claim_threefold(&pos, &hist, &legal));
        assert_eq!(game_outcome(&pos, &hist), None);
        // Control: same counted-twice history WITHOUT legal ep (ep
        // square absent) and a reversible move reaching it DOES claim.
        let pos_no_ep = parse_fen(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3",
        )
        .unwrap();
        assert!(!has_legal_en_passant(&pos_no_ep));
        let (after_nf3_no_ep, _) = play_uci(&pos_no_ep, "g1f3");
        let hist_no_ep = vec![
            HistEntry::new(&after_nf3_no_ep, false),
            HistEntry::new(&after_nf3_no_ep, false),
            HistEntry::new(&pos_no_ep, false),
        ];
        let legal_no_ep = legal_moves_python_order(&pos_no_ep);
        assert!(can_claim_threefold(&pos_no_ep, &hist_no_ep, &legal_no_ep));
    }

    #[test]
    fn can_claim_draw_matches_brute_force_on_shuffles() {
        // Brute-force reference with NO duplicate precheck: claim
        // iff current count >= 3, or a reversible legal move reaches
        // a position counted >= 2, or fifty-claimable.  Compared
        // against can_claim_draw (precheck + gates) at every ply of
        // deterministic pseudo-random knight/king shuffles, so the
        // speed precheck can never silently eat a claim.
        fn brute(pos: &Chess, hist: &[HistEntry]) -> bool {
            let legal = legal_moves_python_order(pos);
            if can_claim_fifty(pos, &legal) {
                return true;
            }
            let key = hist.last().unwrap().key;
            if repetition_count(hist, &key) >= 3 {
                return true;
            }
            for &m in &legal {
                if is_irreversible(pos, m) {
                    continue;
                }
                let mut next = pos.clone();
                next.play_unchecked(m);
                if repetition_count(hist, &PositionKey::from_pos(&next)) >= 2 {
                    return true;
                }
            }
            false
        }
        // xorshift64, fixed seed: deterministic across runs.
        let mut rng: u64 = 0x2026_1223_0000_0001;
        let mut next_rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut claims = 0usize;
        for _game in 0..40 {
            let mut pos = Chess::default();
            let mut hist = vec![HistEntry::new(&pos, false)];
            for _ply in 0..60 {
                assert_eq!(
                    can_claim_draw(&pos, &hist),
                    brute(&pos, &hist),
                    "claim mismatch at ply {}",
                    hist.len() - 1
                );
                if can_claim_draw(&pos, &hist) {
                    claims += 1;
                    break;
                }
                // Knight/king moves only: reversible shuffles that
                // actually produce repetitions.
                let legal: Vec<Move> = legal_moves_python_order(&pos)
                    .into_iter()
                    .filter(|m| matches!(m.role(), Role::Knight | Role::King))
                    .collect();
                if legal.is_empty() {
                    break;
                }
                let m = legal[(next_rand() % legal.len() as u64) as usize];
                let mut next = pos.clone();
                next.play_unchecked(m);
                hist.push(entry_after(&pos, m, &next));
                pos = next;
            }
        }
        assert!(claims > 0, "shuffle games never reached a claim");
    }

    #[test]
    fn legal_ep_square_only_when_capture_legal() {
        // Pawn on e5, black just played d7d5: ep capture legal.
        let pos = parse_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3").unwrap();
        assert_eq!(legal_ep_square(&pos).map(|s| s as u32), Some(43)); // d6
        // No pawn can capture: ep square excluded from key.
        let pos2 = parse_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2").unwrap();
        assert_eq!(legal_ep_square(&pos2), None);
        assert_eq!(PositionKey::from_pos(&pos2).ep_square, -1);
    }
}
