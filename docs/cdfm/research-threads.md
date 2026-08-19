## Thread 1: Autoencoders already have everything we said we need

**This is the thread I want to flag hardest.** Fumero et al. 2026 ([[latent-vector-field]], [[neural-attractor-dynamics]], [[ae-training-induces-contractive-latent-field]]):

- Any trained autoencoder induces a vector field $V(z) = f(z) - z$ where $f = E \circ D$.
- This field is provably contractive near the data manifold — attractors exist (Banach fixed-point).
- $V(z) \propto \nabla \log q(z)$ — **the field is a score field.** The AE is an implicit score-based model, for free, with no extra training.
- Iterating $f$ from random noise converges to attractors. The attractors ARE the concepts the model has learned.

The memorization-generalization diagnostic ([[attractors-diagnose-memorization-generalization]]): under strong regularization, the model has few broad attractors (class prototypes). Under weak regularization, many narrow attractors (individual training examples). Attractor count, basin width, and rank of the attractor matrix directly measure where the model is on the spectrum.

**What this says about your problem:** "rule" as an attractor is not a speculative metaphor. In a trained encoder-decoder, concepts literally ARE attractors of the induced latent dynamics. The question is not "should rules be attractors" but "what does the encoder-decoder need to look like so that demo-conditioned attractors correspond to transformation rules?"

Open question directly relevant ([[do-latent-fields-generalize-to-discriminative-models]]): does this framework extend past AEs? Preliminary evidence says yes — LLMs (Qwen 3, SmolLM 2) and SSL models (DINOv 2) all show contractive residual-stream behavior. No semantic analysis of their attractors yet.

---

## Thread 2: Recurrent-depth already beats vanilla on systematic compositional generalization

This is the sharpest empirical result in the wiki for our problem.

[[recurrent-depth-enables-systematic-generalization]]: on a controlled 2-hop KG task with 95%/5% OOD split, vanilla transformer ($R=1$) achieves **zero OOD accuracy at any training duration**. $R=4$ looped transformer reaches near-perfect OOD. Logit lens shows the bridge entity becomes decodable at intermediate effective depths — genuine two-step reasoning, not memorized lookup.

[[systematic-generalization-three-stage-grokking]]: three stages, not two — memorization ($\sim 10^2$ epochs), ID generalization ($\sim 10^2$ epochs later), systematic OOD generalization ($\sim 10^4$ epochs). Stage 3 requires ~100× more training than Stage 2.

[[inference-time-recurrence-unlocks-depth-extrapolation]]: train at $R=8$, evaluate at $R=16$ — model solves chains 50% deeper than training. But only if training $R > 4$ first. There's a training-time prerequisite that unlocks inference-time scaling.

[[overthinking-degrades-recurrent-depth-performance]]: past optimal iteration count, logit margin decays. Dynamic recurrence training is more robust than fixed. Input injection doesn't solve it; KL + entropy adaptive halting does.

**What this says about your problem:** Iteration isn't optional. Vanilla forward passes fail at compositional generalization in principle, not in practice. The loop is what carves the rule into a working computation. And the loop needs genuine training signal at variable recurrence counts to work.

---

## Thread 3: Input injection is the mechanism that makes loops actually work

[[input-injection-promotes-fixed-point-convergence]]: without input injection, looped transformers either diverge or collapse to degenerate fixed points (all layers identical, zero contribution — convergence but computationally vacuous). With it, they reach stable _cyclic_ fixed points where attention patterns remain stable across iterations.

[[latent-loop-geometry]] — and this is the striking one: the loop dynamics are **not radial descent**. They form a spiral. Step norms shrink, but consecutive step directions have cosine similarity ~0.5–0.65 — orthogonalizing, not collinear. Pure step-norm halting is fooled by stable spirals at constant-small radius; the "acceleration exit criterion" (second-difference of steps) detects when the spiral truly stabilizes.

[[looped-lm-stages-mirror-feedforward]]: fixed-point convergence predicts OOD recurrence generalization. Models that reach stable fixed points extrapolate to unseen recurrence counts; those that don't, degrade.

**What this says about your problem:** Whatever iterative dynamics you design, the demos should not just be an initial condition — they should be **re-injected at every iteration**. This is structurally different from "encode demos, process query." It's "the demos are part of every step." And the geometry of the dynamics will likely be richer than "descend toward target" — there's rotational structure that simple energy-descent frameworks don't predict.

---

## Thread 4: Attention is the adiabatic limit of something richer

[[self-attention-is-adiabatic-hopfield]]: standard attention is exactly the MCHN update with $\tau_h \to 0$ and $\alpha = 0$. Attention throws away the hidden-state dynamics and commits in one step.

[[modern-hopfield-attention]]: keep the hidden state, propagate attention score information _across layers_ as an exponential moving average of attention logits. Suppresses rank collapse from $3^L$ to linear. Zero additional parameters. Works on GPT-2, LLaMA, ViT.

[[nrgpt-energy-descent-proven]]: NRGPT casts the GPT block itself as the gradient of an explicit energy. Weight-tied. Energy strictly decreases at each step under LayerNorm with $\eta = c \cdot \text{diag}(\gamma)$.

[[energy-based-transformer]]: EBTs do gradient descent on energy at inference; supervised System 2 Thinking emerges unsupervised.

**What this says about your problem:** There's a consistent pattern in the wiki — the most interesting architectures are variations on "keep the dynamics that attention throws away." MHA keeps attention memory across layers. NRGPT enforces the energy structure. EBTs make energy explicit. Your "iteration over dynamics" intuition is aligned with a research current the wiki documents clearly.

---

## Thread 5: The S/Z/B methodological trap

[[cot-experiments-confound-szb]] and [[reasoning-substrate-decomposition]]: most published CoT results confound three things — surface tokens ($S$), latent-state dynamics ($Z$), and serial compute budget ($B$). Any experiment that adds CoT changes all three simultaneously. Results are non-adjudicative.

[[h1-latent-trajectory-ordinary-reasoning]]: when you _do_ adjudicate (6-arm design), latent mediation wins in ordinary regimes, surface wins when traces are constitutive, compute wins in search-dominant regimes. Regime-dependent.

[[spontaneous-cot-internalization]]: RL-trained models with access to a latent pathway abandon textual CoT voluntarily. No reward pressure to do so.

**What this says about your problem:** When you evaluate your architecture vs. transformers, you'll need to separate (a) did it improve because of the new dynamics, (b) did it improve because latent space beats tokens, or (c) did it improve because of more serial compute. The wiki literally has a 6-arm experimental design for this. Don't ship without it — you'll confuse yourself about your own contribution.

---

## Thread 6: The "no explicit rule R" position is backed by recent empirical work

Your own conclusion (rule stays implicit, internal) is well-supported by the wiki:

- LatentChem, Coconut: latent reasoning beats explicit CoT for open-ended generation; models spontaneously internalize reasoning when given a latent pathway.
- Recurrent-depth: bridge entity is decodable at intermediate effective depths but never "extracted" as an explicit object.
- [[looped-lm-stages-mirror-feedforward]]: looped models self-organize into stages even when trained from scratch with constant recurrence and final-only loss. No extraction supervision needed.

The pattern: when you let the dynamics iterate with proper architecture (input injection, fixed-point convergence), the intermediate computation organizes itself. You don't need to carve it out with supervision.

---

## Thread 7: The formal transport machinery

Quick pointers since you have the SB context already:

- [[sfm-with-ot-coupling-recovers-sb]]: conditional flow matching with entropic OT coupling exactly recovers the SB path measure. For paired data (input→output), no Sinkhorn needed — the pairing _is_ the coupling (this is the I²SB move).
- [[discrete-schrodinger-bridge]]: the discrete version is DDSBM; the endpoint-conditioned generator $\mathbf{Q}^0(\mathbf{x},\mathbf{y}; \mathbf{x}_T)$ is the Doob $h$-transform — the CTMC is tilted by the log-likelihood of reaching $\mathbf{x}_T$.
- [[masked-diffusion-lm]]: "any-order modeling" + "super-density" + "MC augmentation"; >100× more training FLOPs per token than AR, but vastly more parallel at inference.

**What this says about your problem:** If you go with discrete FM, the theoretical guarantees are there, but the computational price (per the wiki) is real and not shortcut by I²SB-style data coupling — the coupling advantage is about sampling path length, not training FLOPs.

---

## The synthesis I take away

These threads aren't independent — they're pointing at the same thing from different angles.

The wiki is documenting an architectural shift: **from feedforward computation with attention as a primitive, to iterative latent dynamics with input injection and fixed-point convergence as primitives.** EBTs, NRGPT, recurrent-depth, MHA, Fumero's AE vector fields, Coconut-style latent thinking — all different faces of the same structural bet. The bet is that the next architectural primitive is an _iterated map that converges to attractors_, with the old attention mechanism being the adiabatic special case of the new thing.

For rule induction specifically, the wiki says three consistent things:

1. **Attractors are learned concepts.** Any contractive latent map has them; they emerge from training without supervision.
2. **Iteration is what enables compositional generalization.** Vanilla forward passes fail at the required class of generalization. Loops with input injection succeed.
3. **Don't extract the rule.** When the architecture is right, the rule organizes itself inside the dynamics. Making it explicit degrades things (Coconut, LatentChem).

The four most load-bearing empirical facts I didn't have before:

- Fumero's score-field equivalence: any well-trained AE is implicitly an EBM
- $R=1$ vanilla zero OOD vs. $R=4$ looped full OOD on compositional reasoning
- The loop geometry is spiral, not radial (important for halting and for how we think about what "converging to an answer" means)
- Systematic generalization needs $10^4$ epochs vs. $10^2$ for ID — expensive, but real

---

Done. Your move. I'm not going to pitch an architecture — but I'll point out that between threads 1, 2, and 3, there's a candidate primitive sitting there waiting to be named. Tell me what you want to do next.