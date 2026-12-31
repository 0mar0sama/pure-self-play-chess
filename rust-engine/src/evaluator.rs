//! Batched ONNX evaluator via tract (pure Rust; `ort` prebuilt binary
//! download is blocked with HTTP 403 in this environment).
//!
//! One fixed-shape runnable+state is cached per batch size (compile is
//! ~15 ms per size on the VM, measured). Two modes:
//! - `Batched`: pending leaf positions go through tract as one batch.
//! - `Serial`: the same pending positions are evaluated one by one with
//!   the batch-1 runnable. Same math, same recipe; on this VM tract's
//!   batch>1 path is slower per position than batch 1 (see README
//!   benchmark), so Serial exists to measure/use whichever is faster on
//!   a given machine. Parallelism across games/workers is unaffected.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use shakmaty::{Chess, Move};
use tract_onnx::prelude::*;

/// One position's evaluation with the legal moves the priors are
/// aligned to (legal_moves_python_order).  Returning the moves
/// (v6 speed) lets self-play expand the node without regenerating
/// legal moves it just paid the evaluator to generate -- legal-move
/// generation ran 3x per evaluated position (evaluator, root/leaf
/// expansion, plus encoding indices).
pub type Evaluation = (Vec<f32>, f32, Vec<Move>);

use crate::history::RepetitionState;
use crate::{
    encode_board_with_state, encode_move, legal_moves_python_order,
    INPUT_PLANES, POLICY_SIZE,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EvalMode {
    Batched,
    Serial,
}

pub struct TractEvaluator {
    model_path: PathBuf,
    states: HashMap<usize, TypedSimpleState>,
    pub mode: EvalMode,
    /// Model input planes: 20 (fixed-v4) or 18 (legacy pool
    /// opponent until the lag window crosses the surgery seam).
    pub input_planes: usize,
    /// Total positions evaluated (for benchmarks).
    pub positions_evaluated: u64,
    /// Total tract runs (batches) executed.
    pub runs: u64,
}

impl TractEvaluator {
    pub fn new(model_path: impl AsRef<Path>, mode: EvalMode) -> TractEvaluator {
        Self::new_with_planes(model_path, mode, INPUT_PLANES)
    }

    pub fn new_with_planes(
        model_path: impl AsRef<Path>,
        mode: EvalMode,
        input_planes: usize,
    ) -> TractEvaluator {
        assert!(
            input_planes == 18 || input_planes == INPUT_PLANES,
            "input_planes must be 18 (legacy) or {INPUT_PLANES} (fixed-v4), got {input_planes}"
        );
        TractEvaluator {
            model_path: model_path.as_ref().to_path_buf(),
            states: HashMap::new(),
            mode,
            input_planes,
            positions_evaluated: 0,
            runs: 0,
        }
    }

    fn state_for(&mut self, batch: usize) -> TractResult<&mut TypedSimpleState> {
        if !self.states.contains_key(&batch) {
            let model = tract_onnx::onnx()
                .model_for_path(&self.model_path)?
                .with_input_fact(0, f32::fact([batch, self.input_planes, 8, 8]).into())?
                .into_optimized()?
                .into_runnable()?;
            let state = model.spawn()?;
            self.states.insert(batch, state);
        }
        Ok(self.states.get_mut(&batch).unwrap())
    }

    /// Raw forward pass. `planes` is batch*input_planes*64 f32.
    /// Returns (policy logits batch*4672, values batch).
    pub fn run_batch(&mut self, planes: &[f32]) -> TractResult<(Vec<f32>, Vec<f32>)> {
        let batch = planes.len() / (self.input_planes * 64);
        assert_eq!(planes.len(), batch * self.input_planes * 64);
        assert!(batch > 0);
        self.positions_evaluated += batch as u64;
        self.runs += 1;
        let input = Tensor::from_shape(&[batch, self.input_planes, 8, 8], planes)?;
        let state = self.state_for(batch)?;
        let outputs = state.run(tvec!(input.into()))?;
        let logits = outputs[0].to_plain_array_view::<f32>()?;
        let values = outputs[1].to_plain_array_view::<f32>()?;
        let logits: Vec<f32> = logits.iter().copied().collect();
        let values: Vec<f32> = values.iter().copied().collect();
        // v6 speed: no full 4,672-logit finite scan here (it ran
        // twice per position, ~29.7 GB/chunk scanned for ~35 used
        // logits).  Shape + values are checked; the legal-move
        // logits actually consumed are finite-checked in
        // softmax_legal.  validate_raw_outputs remains available
        // for bench/diagnostic callers that want the full scan.
        assert_eq!(logits.len(), batch * POLICY_SIZE);
        validate_values(&values, batch);
        Ok((logits, values))
    }

    /// Evaluate positions: priors aligned to legal_moves_python_order,
    /// value for the side to move. Mirrors NeuralEvaluator.evaluate_batch
    /// (softmax over legal-move logits only).
    pub fn evaluate_batch(
        &mut self,
        positions: &[Chess],
    ) -> TractResult<Vec<(Vec<f32>, f32)>> {
        let with_state: Vec<(Chess, RepetitionState)> = positions
            .iter()
            .cloned()
            .map(|p| {
                let state = RepetitionState::from_pos_no_history(&p);
                (p, state)
            })
            .collect();
        self.evaluate_batch_with_state(&with_state)
    }

    /// Legacy count-only entry (plane 19 always 0); kept for
    /// out-of-tree callers.  Self-play uses evaluate_batch_with_state.
    pub fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> TractResult<Vec<(Vec<f32>, f32)>> {
        let with_state: Vec<(Chess, RepetitionState)> = positions
            .iter()
            .cloned()
            .map(|(p, count)| {
                (p, RepetitionState { count, claimable_draw: false })
            })
            .collect();
        self.evaluate_batch_with_state(&with_state)
    }

    pub fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> TractResult<Vec<(Vec<f32>, f32)>> {
        Ok(self
            .evaluate_batch_with_state_with_moves(positions)?
            .into_iter()
            .map(|(priors, value, _moves)| (priors, value))
            .collect())
    }

    /// As evaluate_batch_with_state, plus the legal moves each
    /// prior vector is aligned to (v6 pass-through: self-play
    /// expands nodes with these instead of regenerating).
    pub fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> TractResult<Vec<Evaluation>> {
        if positions.is_empty() {
            return Ok(vec![]);
        }
        match self.mode {
            EvalMode::Batched => self.evaluate_batch_together(positions),
            EvalMode::Serial => {
                let mut out = Vec::with_capacity(positions.len());
                for pos in positions {
                    out.extend(self.evaluate_batch_together(std::slice::from_ref(pos))?);
                }
                Ok(out)
            }
        }
    }

    fn evaluate_batch_together(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> TractResult<Vec<Evaluation>> {
        let mut planes = Vec::with_capacity(positions.len() * self.input_planes * 64);
        for (pos, state) in positions {
            let encoded = encode_board_with_state(pos, *state);
            planes.extend_from_slice(&encoded[..self.input_planes * 64]);
        }
        // Forward inline (not run_batch) so priors are read from
        // the output tensor view without copying all 4,672 logits
        // per position (v6 speed; only ~35 are ever used).
        let batch = positions.len();
        self.positions_evaluated += batch as u64;
        self.runs += 1;
        let input = Tensor::from_shape(&[batch, self.input_planes, 8, 8], &planes)?;
        let state = self.state_for(batch)?;
        let outputs = state.run(tvec!(input.into()))?;
        let logits = outputs[0].to_plain_array_view::<f32>()?;
        let values: Vec<f32> = outputs[1]
            .to_plain_array_view::<f32>()?
            .iter()
            .copied()
            .collect();
        let boards: Vec<Chess> = positions.iter().map(|(p, _)| p.clone()).collect();
        match logits.as_slice() {
            Some(slice) => Ok(priors_from_logits(&boards, slice, &values)),
            None => {
                let flat: Vec<f32> = logits.iter().copied().collect();
                Ok(priors_from_logits(&boards, &flat, &values))
            }
        }
    }
}

/// Fail-loud validation of the value output (hot path, v6):
/// length == batch, every value finite and within [-1, 1] (tanh
/// head; outside that the model/export is broken and clamping
/// would hide it).  Policy logits are validated only where they
/// are consumed: softmax_legal finite-checks the ~35 legal-move
/// logits per position.  The old hot path additionally scanned
/// all 4,672 logits twice per position (run_batch +
/// priors_from_logits) -- 29.7 GB/chunk to check logits that are
/// masked out anyway.  A NaN in an illegal-move logit cannot
/// reach priors, targets or training, so not scanning it loses
/// no safety.
pub fn validate_values(values: &[f32], batch: usize) {
    assert_eq!(
        values.len(),
        batch,
        "evaluator validation: value length {} != batch {batch}",
        values.len()
    );
    for (i, v) in values.iter().enumerate() {
        assert!(
            v.is_finite() && v.abs() <= 1.0 + 1e-6,
            "evaluator validation: value[{i}] = {v} is non-finite or outside [-1, 1]"
        );
    }
}

/// Full raw-output validation including every policy logit.
/// Diagnostic/bench use only -- NOT called on the self-play hot
/// path since v6 (see validate_values).
pub fn validate_raw_outputs(logits: &[f32], values: &[f32], batch: usize) {
    assert_eq!(
        logits.len(),
        batch * POLICY_SIZE,
        "evaluator validation: policy logits length {} != batch {batch} * {POLICY_SIZE}",
        logits.len()
    );
    for (i, l) in logits.iter().enumerate() {
        assert!(
            l.is_finite(),
            "evaluator validation: non-finite policy logit at flat index {i}: {l}"
        );
    }
    validate_values(values, batch);
}

/// Validate one position's priors/value as returned by any
/// BatchEvaluator (including test doubles / future evaluators):
/// priors finite, non-negative, sum > 0; value finite, |value| <= 1+eps.
pub fn validate_priors_value(priors: &[f32], value: f32, context: &str) {
    assert!(
        value.is_finite() && value.abs() <= 1.0 + 1e-6,
        "evaluator validation ({context}): value {value} is non-finite or outside [-1, 1]"
    );
    let mut sum = 0.0f32;
    for (i, p) in priors.iter().enumerate() {
        assert!(
            p.is_finite() && *p >= 0.0,
            "evaluator validation ({context}): prior[{i}] = {p} is non-finite or negative"
        );
        sum += p;
    }
    assert!(
        sum.is_finite() && sum > 0.0,
        "evaluator validation ({context}): priors sum to {sum}, must be finite and > 0"
    );
}

pub fn softmax_legal(logits: &[f32], pos: &Chess, moves: &[shakmaty::Move]) -> Vec<f32> {
    assert_eq!(
        logits.len(),
        POLICY_SIZE,
        "evaluator validation: softmax_legal got {} logits, expected {POLICY_SIZE}",
        logits.len()
    );
    if moves.is_empty() {
        return vec![];
    }
    let legal_logits: Vec<f32> = moves.iter().map(|m| logits[encode_move(pos, *m)]).collect();
    for (i, l) in legal_logits.iter().enumerate() {
        assert!(
            l.is_finite(),
            "evaluator validation: non-finite legal-move logit at index {i}: {l}"
        );
    }
    let max = legal_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = legal_logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    assert!(
        sum.is_finite() && sum > 0.0,
        "evaluator validation: legal-move softmax sum is {sum}, must be finite and > 0"
    );
    for p in &mut probs {
        *p /= sum;
    }
    probs
}

fn priors_from_logits(
    positions: &[Chess],
    logits: &[f32],
    values: &[f32],
) -> Vec<Evaluation> {
    // Shape + values only (v6): legal logits are finite-checked
    // inside softmax_legal, and priors built there are finite,
    // non-negative and sum to 1 by construction (exp of finite,
    // checked positive sum), so the old per-position
    // validate_priors_value re-scan was redundant here.  Self-play
    // still validate_priors_value-checks at the trait boundary,
    // where test doubles / future evaluators could lie.
    assert_eq!(
        logits.len(),
        positions.len() * POLICY_SIZE,
        "evaluator validation: policy logits length {} != batch {} * {POLICY_SIZE}",
        logits.len(),
        positions.len()
    );
    validate_values(values, positions.len());
    positions
        .iter()
        .enumerate()
        .map(|(i, pos)| {
            let row = &logits[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
            let moves = legal_moves_python_order(pos);
            let priors = softmax_legal(row, pos, &moves);
            (priors, values[i], moves)
        })
        .collect()
}

/// ONNX Runtime evaluator (feature `ort`): same ONNX model, same math
/// as tract, faster runner. One session per worker, intra-op threads
/// pinned to 1 so 6 workers do not oversubscribe the laptop cores.
/// `Batched` runs pending leaves as one batch; `Serial` is batch-1.
#[cfg(feature = "ort")]
pub struct OrtEvaluator {
    session: ort::session::Session,
    pub mode: EvalMode,
    pub input_planes: usize,
    pub positions_evaluated: u64,
    pub runs: u64,
}

#[cfg(feature = "ort")]
impl OrtEvaluator {
    pub fn new(model_path: impl AsRef<Path>, mode: EvalMode) -> OrtEvaluator {
        Self::new_with_planes(model_path, mode, INPUT_PLANES)
    }

    pub fn new_with_planes(
        model_path: impl AsRef<Path>,
        mode: EvalMode,
        input_planes: usize,
    ) -> OrtEvaluator {
        assert!(
            input_planes == 18 || input_planes == INPUT_PLANES,
            "input_planes must be 18 (legacy) or {INPUT_PLANES} (fixed-v4), got {input_planes}"
        );
        // ort allows only one environment per process; 6 workers each
        // build a session, so the environment is a global singleton.
        static ENV: std::sync::OnceLock<ort::environment::Environment> =
            std::sync::OnceLock::new();
        let env = ENV.get_or_init(|| ort::init().build().expect("ort init failed"));
        let session = ort::session::Session::builder(env)
            .expect("ort session builder failed")
            .with_intra_threads(1)
            .expect("ort intra threads failed")
            .commit_from_file(model_path.as_ref())
            .expect("ort model load failed");
        OrtEvaluator {
            session,
            mode,
            input_planes,
            positions_evaluated: 0,
            runs: 0,
        }
    }

    /// Raw forward pass. `planes` is batch*input_planes*64 f32.
    /// Returns (policy logits batch*4672, values batch).
    pub fn run_batch(&mut self, planes: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let batch = planes.len() / (self.input_planes * 64);
        assert_eq!(planes.len(), batch * self.input_planes * 64);
        assert!(batch > 0);
        self.positions_evaluated += batch as u64;
        self.runs += 1;
        let input = ort::value::Tensor::from_array(
            ([batch, self.input_planes, 8, 8], planes.to_vec()),
        )
            .expect("ort input tensor failed");
        let outputs = self
            .session
            .run(ort::inputs!["planes" => input])
            .expect("ort run failed");
        let (_, logits) = outputs["policy_logits"]
            .try_extract_tensor::<f32>()
            .expect("ort policy extract failed");
        let (_, values) = outputs["value"]
            .try_extract_tensor::<f32>()
            .expect("ort value extract failed");
        let logits = logits.to_vec();
        let values = values.to_vec();
        // Shape + values only; legal logits checked in
        // softmax_legal (v6, see validate_values).
        assert_eq!(logits.len(), batch * POLICY_SIZE);
        validate_values(&values, batch);
        (logits, values)
    }

    fn evaluate_batch_together(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        let mut planes = Vec::with_capacity(positions.len() * self.input_planes * 64);
        for (pos, state) in positions {
            let encoded = encode_board_with_state(pos, *state);
            planes.extend_from_slice(&encoded[..self.input_planes * 64]);
        }
        // Forward inline (not run_batch) so priors are read from
        // the borrowed output slice without copying all 4,672
        // logits per position (v6 speed, ~38 GB/chunk of memcpy).
        let batch = positions.len();
        self.positions_evaluated += batch as u64;
        self.runs += 1;
        let input = ort::value::Tensor::from_array(
            ([batch, self.input_planes, 8, 8], planes),
        )
            .expect("ort input tensor failed");
        let outputs = self
            .session
            .run(ort::inputs!["planes" => input])
            .expect("ort run failed");
        let (_, logits) = outputs["policy_logits"]
            .try_extract_tensor::<f32>()
            .expect("ort policy extract failed");
        let (_, values) = outputs["value"]
            .try_extract_tensor::<f32>()
            .expect("ort value extract failed");
        let boards: Vec<Chess> = positions.iter().map(|(p, _)| p.clone()).collect();
        // &logits/&values deref-coerce whether ort hands back
        // &[f32] or Cow<[f32]>.
        priors_from_logits(&boards, &logits, &values)
    }

    /// Legacy count-only entry (plane 19 always 0).
    pub fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        let with_state: Vec<(Chess, RepetitionState)> = positions
            .iter()
            .cloned()
            .map(|(p, count)| {
                (p, RepetitionState { count, claimable_draw: false })
            })
            .collect();
        self.evaluate_batch_with_state(&with_state)
    }

    pub fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        self.evaluate_batch_with_state_with_moves(positions)
            .into_iter()
            .map(|(priors, value, _moves)| (priors, value))
            .collect()
    }

    /// As evaluate_batch_with_state, plus aligned legal moves
    /// (v6 pass-through for self-play node expansion).
    pub fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        if positions.is_empty() {
            return vec![];
        }
        match self.mode {
            EvalMode::Batched => self.evaluate_batch_together(positions),
            EvalMode::Serial => {
                let mut out = Vec::with_capacity(positions.len());
                for pos in positions {
                    out.extend(self.evaluate_batch_together(std::slice::from_ref(pos)));
                }
                out
            }
        }
    }
}

#[cfg(feature = "ort")]
impl BatchEvaluator for OrtEvaluator {
    fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)> {
        let with_state: Vec<(Chess, RepetitionState)> = positions
            .iter()
            .cloned()
            .map(|p| {
                let state = RepetitionState::from_pos_no_history(&p);
                (p, state)
            })
            .collect();
        self.evaluate_batch_with_state(&with_state)
    }

    fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        OrtEvaluator::evaluate_batch_with_repetition(self, positions)
    }

    fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        OrtEvaluator::evaluate_batch_with_state(self, positions)
    }

    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        OrtEvaluator::evaluate_batch_with_state_with_moves(self, positions)
    }
}

/// Batch evaluator interface used by self-play (tract or test doubles).
pub trait BatchEvaluator {
    fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)>;

    /// Evaluate with each position's repetition occurrence count
    /// (legacy).  Default ignores the count (test doubles / legacy
    /// evaluators); real ONNX evaluators override it.
    fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        let boards: Vec<Chess> = positions.iter().map(|(p, _)| p.clone()).collect();
        self.evaluate_batch(&boards)
    }

    /// Evaluate with each position's repetition/claim state
    /// (fixed-v5 input planes 18/19).  Self-play always calls this
    /// version so the state the rules use is what the net sees.
    /// Default forwards only the count to the legacy method --
    /// wrappers must override this to forward the claimable flag
    /// (the counting wrapper in examples/selfplay.rs does);
    /// evaluated roots/leaves are never claimable (search treats
    /// claimable as terminal), so the default loses nothing in
    /// self-play, but it must not be relied on elsewhere.
    fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        let with_count: Vec<(Chess, usize)> =
            positions.iter().cloned().map(|(p, st)| (p, st.count)).collect();
        self.evaluate_batch_with_repetition(&with_count)
    }

    /// evaluate_batch_with_state plus the legal moves priors are
    /// aligned to (v6).  Self-play calls THIS version and expands
    /// nodes with the returned moves instead of regenerating legal
    /// moves per root/leaf.  Default regenerates moves here (same
    /// total work as before for test doubles); real evaluators and
    /// wrappers MUST override to forward the moves they already
    /// generated, or the pass-through saving is lost (the counting
    /// wrapper in examples/selfplay.rs does).
    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        let evaluations = self.evaluate_batch_with_state(positions);
        assert_eq!(
            evaluations.len(),
            positions.len(),
            "evaluator returned {} evaluations for {} positions",
            evaluations.len(),
            positions.len()
        );
        evaluations
            .into_iter()
            .zip(positions)
            .map(|((priors, value), (pos, _state))| {
                (priors, value, legal_moves_python_order(pos))
            })
            .collect()
    }
}

impl BatchEvaluator for Box<dyn BatchEvaluator + Send> {
    fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)> {
        (**self).evaluate_batch(positions)
    }

    fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        (**self).evaluate_batch_with_repetition(positions)
    }

    fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        (**self).evaluate_batch_with_state(positions)
    }

    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        (**self).evaluate_batch_with_state_with_moves(positions)
    }
}

impl BatchEvaluator for TractEvaluator {
    fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)> {
        TractEvaluator::evaluate_batch(self, positions).expect("tract evaluation failed")
    }

    fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        TractEvaluator::evaluate_batch_with_repetition(self, positions)
            .expect("tract evaluation failed")
    }

    fn evaluate_batch_with_state(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        TractEvaluator::evaluate_batch_with_state(self, positions)
            .expect("tract evaluation failed")
    }

    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        TractEvaluator::evaluate_batch_with_state_with_moves(self, positions)
            .expect("tract evaluation failed")
    }
}

/// Uniform priors, constant value. For tests / recipe-logic checks.
pub struct UniformBatchEvaluator {
    pub value: f32,
}

impl BatchEvaluator for UniformBatchEvaluator {
    fn evaluate_batch(&mut self, positions: &[Chess]) -> Vec<(Vec<f32>, f32)> {
        positions
            .iter()
            .map(|pos| {
                let n = legal_moves_python_order(pos).len();
                (vec![1.0 / n.max(1) as f32; n], self.value)
            })
            .collect()
    }

    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(Chess, RepetitionState)],
    ) -> Vec<Evaluation> {
        positions
            .iter()
            .map(|(pos, _state)| {
                let moves = legal_moves_python_order(pos);
                let n = moves.len();
                (vec![1.0 / n.max(1) as f32; n], self.value, moves)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_raw_outputs_accepts_sane_outputs() {
        validate_raw_outputs(&vec![0.0; POLICY_SIZE], &[0.5], 1);
        validate_raw_outputs(&vec![-3.0; 2 * POLICY_SIZE], &[-1.0, 1.0], 2);
    }

    #[test]
    #[should_panic(expected = "non-finite policy logit")]
    fn validate_raw_outputs_panics_on_nan_logit() {
        let mut logits = vec![0.0; POLICY_SIZE];
        logits[123] = f32::NAN;
        validate_raw_outputs(&logits, &[0.0], 1);
    }

    #[test]
    #[should_panic(expected = "outside [-1, 1]")]
    fn validate_raw_outputs_panics_on_value_out_of_range() {
        validate_raw_outputs(&vec![0.0; POLICY_SIZE], &[1.5], 1);
    }

    #[test]
    #[should_panic(expected = "policy logits length")]
    fn validate_raw_outputs_panics_on_wrong_logits_length() {
        validate_raw_outputs(&vec![0.0; 100], &[0.0], 1);
    }

    #[test]
    #[should_panic(expected = "priors sum to 0")]
    fn validate_priors_value_panics_on_zero_sum() {
        validate_priors_value(&[0.0, 0.0], 0.0, "test");
    }

    #[test]
    fn priors_from_logits_returns_aligned_moves_and_ignores_illegal_nan() {
        // v6: hot path validates only consumed (legal) logits.  A
        // NaN in an illegal-move slot is masked out and must not
        // panic; returned moves align 1:1 with priors.
        let pos = Chess::default();
        let moves = legal_moves_python_order(&pos);
        let legal: std::collections::HashSet<usize> =
            moves.iter().map(|m| encode_move(&pos, *m)).collect();
        let mut logits = vec![0.0f32; POLICY_SIZE];
        let illegal = (0..POLICY_SIZE).find(|i| !legal.contains(i)).unwrap();
        logits[illegal] = f32::NAN;
        let out = priors_from_logits(&[pos], &logits, &[0.25]);
        assert_eq!(out.len(), 1);
        let (priors, value, returned_moves) = &out[0];
        assert_eq!(*value, 0.25);
        assert_eq!(returned_moves, &moves);
        assert_eq!(priors.len(), moves.len());
        assert!(priors.iter().all(|p| p.is_finite() && *p > 0.0));
        let sum: f32 = priors.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum {sum}");
    }

    #[test]
    #[should_panic(expected = "non-finite legal-move logit")]
    fn priors_from_logits_panics_on_legal_nan() {
        let pos = Chess::default();
        let moves = legal_moves_python_order(&pos);
        let mut logits = vec![0.0f32; POLICY_SIZE];
        logits[encode_move(&pos, moves[0])] = f32::NAN;
        let _ = priors_from_logits(&[pos], &logits, &[0.0]);
    }
}
