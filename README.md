# arc-rule-induction

Teaching a model to work out the rule of an ARC puzzle from three examples, then apply it to a
new one.

ARC gives you a handful of input/output grid pairs. Some transformation maps every input to its
output. You never see it stated. You get three examples, then a fresh input, and you have to
produce the output exactly, every pixel. The transformation is closer to a small program than to
a label, so the search space is combinatorial and three examples is almost nothing.

![An ARC puzzle](docs/assets/arc_puzzle.png)

*Puzzle `d2abd087`. Three demonstrations, input on the left, output in the middle, changed cells
on the right. Every grey shape becomes red or blue. Work out the rule, then apply it to a fourth
grid you have not seen.*

---

## Headline numbers

| what was measured | result |
|---|---|
| Zeroing TRM's 50 most active latent dims, all 512 available | **no accuracy change on any of 40 puzzles** |
| TRM accuracy from 1 recurrent step vs 16 steps | 10.0% vs 12.5% exact. One step does 96% of the work |
| TRM: can it apply a rule to its own training grids but not the test grid | **24 of 40 puzzles.** Demos 33-100% exact, test 0% |
| Does `q_halt` know when the answer is right | No. P(correct given halt) = 0.22 |
| Putting the demos in context, cold start, 40 puzzles | **100% exact** by step 43k, including the two TRM never solved |
| Same architecture, train on 30 puzzles, evaluate on 10 unseen | **0% exact at all 50 checkpoints**, 2k through 100k steps |
| Cell-level nearest neighbour retrieval, best of 6 representations | ceiling of +0.10 cell accuracy over baseline. Never solved a grid |
| CDFM V0 at 5k of 100k steps | 83.1% per-cell against 6% random. Pass@1 still 0 |


---

## About TRM

TRM is a 7M parameter recurrent reasoner that scores 45% on ARC-AGI-1, which is great for
its size. I spent months trying to improve it. So I
instrumented it.

<p align="center"><img src="docs/assets/trm_sudoku.gif" width="440" alt="TRM solving Sudoku"></p>

*TRM working on a Sudoku, one recursion step per frame. Grey cells are the givens, green is
correct, red is wrong, and the shading plus the small number in each cell is that cell's entropy.
The header counts the outer and inner cycles. This is what the recursion looks like when it works.*

It turns out TRM never sees a demonstration.

```
  one training row = ONE grid, not a puzzle

  [ puzzle_emb : 16 tok ][ input grid : 900 tok ]     916 tokens, bidirectional

              z_H   916 x D    slow state. answer and halt signal read from here
              z_L   916 x D    fast state. input re-injected at every inner step

              36 transformer passes per step  (H_cycles 3 x L_cycles 6 x L_layers 2)
              up to 16 steps, so ~576 layer passes per inference

  the demo pairs are OTHER ROWS in the batch.
  they are never in the same context as the test grid.
```

So where does the rule live? In the puzzle embedding. Each augmented variant gets its own
learned vector, trained at 100x the main learning rate, frozen at eval. That is fast
memorisation of a task identifier, not induction of a rule from examples.

Once you see that, the other measurements stop looking like bugs but instead a consequence of this:

**The recurrence is mostly idle.** Step 0 gives 0% exact, step 1 gives 10%, step 16 gives 12.5%.
Fifteen extra steps, each costing 36 transformer passes, buy 2.5 points. There is no error signal
between steps, so there is nothing for the loop to correct against.

![TRM ACT step curve](docs/assets/trm_step_curve.png)

*Exact accuracy over the 16 adaptive computation steps, 40 ARC puzzles. It peaks at step 4 and is
flat from there. The red line is per-token accuracy, equally flat.*

**There is no reasoning substrate.** I ranked all 512 latent dims by activity across the 16 steps
and zeroed the top 50, patching `H_init` so even step 1 ran without them. Accuracy did not move on
a single one of the 40 puzzles. The top 50 dims carry 17.4% of total activity and the remaining
462 recompute the answer regardless. Whatever TRM is doing, it is not maintaining a compact
reasoning state.

![Active dimension ablation](docs/assets/exp9_ablation.png)

*Left: if there were a sparse manifold, the blue curve would shoot up and flatten. It barely
beats the even split. Right: every puzzle keeps the outcome it had, solved or unsolved, with the
50 most active dimensions zeroed out from step 1 onward.*

**The halt head measures the wrong thing.** `q_halt` fires on stable answers, and wrong answers
are just as stable as right ones. On one puzzle it rises exactly as accuracy falls, correlation
-0.98.

**The weights memorise grids, not rules.** For 24 of 40 puzzles the model solves the training
grids it saw and scores 0% on the held-out grid of the same puzzle, same embedding, same rule. Ten
of those sit at 100% on demos and 0% on test.

![Demo accuracy versus test accuracy](docs/assets/exp6_demo_vs_test.png)

*Each column is one puzzle. Bars up are the grids the model trained on, bars down are the
held-out grid of the same puzzle, using the same embedding and the same rule. Almost nothing
points down.*

Every one of these has the same root. The model is asked to apply a rule it was never shown.

---

## Putting the demos in context

Obvious fix: feed the demos and the test input as one sequence and let attention do the work. I
added latent THINK tokens so there was somewhere for intermediate computation to live.

```
  [ demo_1_in | demo_1_out | demo_2_in | demo_2_out | test_in | THINK x16 | test_out MASK ]
                                                                  |
                                            forced to read the demos by an auxiliary loss
                                            that reconstructs a removed demo output
```

Cold start on 40 puzzles, no pretraining. Loss crossed the ln(10) uniform-prediction floor inside
the first 1k steps, hit 21.3% exact at 15k, 89.6% at 29k, and **100% at 46k**. Sequences up to
3260 tokens. It solved `0d3d703e` and `007bbfb7`, the two TRM never cracked. Demo isolation really
was the bottleneck.

![Cold start training curve](docs/assets/expC_coldstart.png)

*Every one of the 40 puzzles, exactly right. Same puzzles at train and eval time under different
colour permutations, so this is the ceiling of the setup rather than generalisation.*

Then I checked whether the THINK tokens were doing anything, and they were not. Removing them
entirely scored **99.75%**, higher than keeping them at 97.75%. The output MASK was reading 35.1%
of its attention straight from the demos and only 5.7% from THINK. The auxiliary loss forced THINK
to read the demos, but nothing forced the answer to read from THINK, so it became a bypassed
side channel.

So I blocked the shortcut with an attention mask. MASK positions could not see demo positions at
all. The only route was MASK to THINK to demos. Mechanically it worked: MASK-to-THINK attention
jumped to 30.6%, MASK-to-demo pinned at exactly 0.0%, and zeroing THINK at inference now dropped
accuracy off a cliff, which means it was genuinely load bearing. 77.5% exact at 30k steps and
still climbing.

Then the test. Train on 30 puzzles, evaluate on 10 the model had never seen.

![Novel puzzle evaluation](docs/assets/expC_novel_eval.png)

*Blue climbs to a perfect score and stays. Red never leaves the floor, not once in 50 checkpoints
across 100k steps. The dashed line is per-token accuracy on the held-out puzzles, pinned between
0.37 and 0.40 the whole way. Even the canary, `0d3d703e`, a trivial colour swap, stayed at zero.*

The information pathway was measurably alive the whole time: MASK-to-THINK 20.6%, THINK-to-demo
77.6% at step 100k. Information flowed exactly where I built it to flow, and none of what it
carried transferred. The model learned 30 private lookup tables. Memorisation and generalisation
turned out to be completely decoupled, which is a much less comfortable result than a low score
would have been.

---

## What a cell-level representation can carry

Before rebuilding, I wanted to know whether the failure was in the prediction mechanism or in how
I was describing grid cells. Six experiments on 10 ARC-1 and 10 ARC-2 puzzles.

Hand-built operation libraries first: 185 pixel-level ops, then 335 object-level ops, composed to
depth 3. They solved 0 and 1 puzzle respectively. ARC rules are relational and these libraries
cannot say "the red one moves next to the blue one".

Then transport vectors. Describe each cell as a feature vector, define its transport as
`z_out - z_in`, and predict a new cell's transport by finding its nearest neighbour among training
cells. Two representations, 58-dim and a 29-dim object-aware one.

![Transport vectors in PCA space](docs/assets/transport_pca.png)

*Transport vectors for one puzzle, one panel per demonstration. They separate cleanly by
transformation type. The information is in there.*

The object-aware version clustered beautifully, silhouette 0.931. It also predicted slightly worse
than the crude one. Better geometry, no better answers. A learned MLP velocity field instead of
nearest neighbour changed nothing either, because it learned an almost linear field and collapsed
onto the same predictions. Adding rounds of self-attention made ARC-1 monotonically worse, from
+0.033 down to +0.003, because the dot product is dominated by the 10-dim colour one-hot, so
attention just clusters cells by colour. Background cells only ever attend to background cells,
which is precisely the information flow I was hoping to create.

![MLP trajectories](docs/assets/mlp_trajectory.png)

*The learned velocity field, traced in PCA space. Almost straight lines, which is why it lands on
the same answers as plain nearest neighbour.*

![Attention enrichment](docs/assets/attention_enrichment.png)

*Cells after 0, 1, 2 and 3 rounds of self-attention. The clusters tighten by colour instead of
mixing across objects, and accuracy falls as they do.*

Every route capped around +0.10 cell accuracy and not one solved a complete grid. The signal is
present, the clusters prove that. Cell-level retrieval cannot use it, because ARC rules are
written about objects and a cell has no way to express object identity or correspondence.

---

## CDFM, the current architecture

Conditional Discrete Flow Matching. Instead of generating the output, transport the input into it.

Put a bridge between the test input and the test output. Each cell independently sits at its
source value with probability `1-t` and its target value with probability `t`, so at `t=0` you
have the input and at `t=1` you have the output. Closed form, one line to sample. Train a
denoiser to recover the clean output from a partially transported state, conditioned on the demos.

```
   t=0            t=0.3              t=0.7             t=1
  x_in     partially transported grids                x_out
   [][][]      [][]##[]         []####[]           ########
   [][][]      []##[][]         ##[]####           ########

  per cell:   source with prob (1-t),  target with prob t
```

Everything lives in one bidirectional sequence, about 8500 tokens for 3 demos at 32x32:

```
  <demo> d1_in <grid> d1_out  <demo> d2_in <grid> d2_out  <test> x_in <grid> x_t
  '--------------------------------------------------------------'  '----'  '--'
        conditioning, re-injected on every single iteration          fixed   moves
```

At inference it runs as a loop rather than a single pass:

```
     x_k , t_k
        |
        |  f_theta( x_k, demos, x_in, t_k )   predicts the clean endpoint
        v
     x1_hat
        |
        |  advance the bridge: cells still at source flip to x1_hat
        |  with probability (t_k+1 - t_k) / (1 - t_k)
        v
     x_k+1 , t_k+1  ....  halt when the acceleration of change plateaus
```

Halting on acceleration rather than step size is deliberate. A model can keep flipping a few cells
per iteration forever while its actual prediction has stopped moving, so step size stays
stubbornly non-zero and never triggers. The rate of change settling is the better signal.

No rule is represented anywhere in this. There is no rule vector, no slot, no extraction step. The
rule is the shape of the demo-conditioned score field, and the model only ever has to act
consistently with it.

63,357,440 params. 12 layers, d=512, 8 heads, GeGLU, 2D RoPE inside each grid region, DiT-style
AdaLN for time conditioning. Trained on RE-ARC generators.

**Where V0 got to.** 5,000 steps of a planned 100,000, then stopped.

```
  cell accuracy   83.1%        against 6% for random guessing
  pass@1          0 / 40
```

![CDFM V0 training](docs/assets/cdfm_v0_training.png)

*Left: the loss over the 5k steps that ran. Right: loss split by where the bridge sits. The right
hand bars are easy because the state already carries most of the answer. The red bar on the left
is the only place the model has to work out the rule, and it is the one that has not come down.*

The loss curve is the right shape and the model has clearly learned grid structure. The 0% with
83% per-cell is informative rather than disappointing: it means the errors are correlated. If they
were independent pixel noise, small grids would occasionally come out right by luck, and they
never do. When it gets the rule wrong it gets a whole object wrong, which is what a rule-induction
failure is supposed to look like. Per-cell cross entropy is fighting rule learning.

The bottleneck is specifically the `t` near 0 bucket, loss 1.186, roughly 0.30 probability on the
correct token. That is the only regime where the model has to actually apply the rule. Every
higher `t` is easier because the bridge state is already leaking the answer.

Two things to know before trusting any number above. The eval is handed the ground-truth output
shape, which the logs flag as `gt_shape_given`, so pass@1 is shape-assisted. And the two required
baselines, a single-pass vanilla transformer and a noise-to-data masked diffusion model, were
never built, so 83.1% has nothing to sit against.

---

## Where it stands

The next architecture has to answer one question: what mechanism lets a model induce a composite
rule from three demos and apply it somewhere new? Three answers are already ruled out and the
reasoning is written up in `docs/cdfm/v1-design-space.md`.

A fixed-slot rule state was the first draft and it was wrong. Rules do not decompose into 16
slots and any fixed-shape rule object smuggles explicit rule extraction back in. Framing it as
mirror descent was wrong too, because that literature's latent variable is a point on a
low-dimensional simplex and ARC's is a program. The Schrödinger bridge framing was dropped because
none of the machinery that would justify it, Sinkhorn or entropic OT or DDSBM, was ever used.

What survives: demos should evolve on their own bridges rather than sitting as flat context,
something should persist across iterations instead of recomputing from scratch, and the test grid
should be an active query against the demos rather than a passive reader, since demos are given
and the test is unknown and that asymmetry is the entire problem.

The live idea is meet-in-the-middle. For a demo you have both endpoints, so run a trajectory from
each and see where they intersect. For the test you only have one endpoint, so the model proposes
a tentative output, runs a backward bridge from it and a forward bridge from the input, and gets
scored on how badly the two fail to meet under the same dynamics that explain the demos. That is a
consistency objective rather than a denoising one. It is not committed to yet.

`docs/cdfm/where-stuck.md` is the current edge.

---

## Layout

```
cdfm/          CDFM V0. model, data pipeline, training loop
training/      TRM and SuRe training entry points, Hydra and torchrun
models/        TRM, HRM, SuRe, transformer baseline
analysis/
  dynamics/          Sudoku and Maze interpretability probes
  trm_diagnosis/     the ARC diagnosis, EXP 3 to 9
  in_context/        the demos-in-context and THINK token line
  representation/    transport vectors, flow matching, attention enrichment
  phase1/ phase2/    observation and intervention harnesses
config/        Hydra configs      dataset/  builders      evaluators/  scorers
scripts/       run scripts and slurm submissions
docs/          start at docs/README.md
vendor/        pinned third-party repos, as submodules
```

`docs/cdfm/spec-v0.md` is the implementation contract, detailed enough to rebuild the model from.
`docs/results/` has the condensed numbers for every experiment above. `docs/archive/` holds
superseded work with a README naming which of its conclusions were later overturned.

## Setup

```bash
pip install -r requirements.txt
git submodule update --init --recursive
```

Datasets are not in the repo. ARC JSON goes in `kaggle/`, built datasets in `data/`.
Build commands are in `docs/archive/2026-03-trm/09_datasets_and_evaluation.md`.

## Running

```bash
bash cdfm/run_v0.sh                        # CDFM V0
python -m cdfm.train --help                # options

torchrun --nproc-per-node 4 training/pretrain_trm.py arch=trm \
    data_paths="[data/arc1concept-aug-1000]" arch.L_layers=2 \
    arch.H_cycles=3 arch.L_cycles=4 ema=True

python -u analysis/trm_diagnosis/exp6_demo_accuracy.py
```

Analysis scripts resolve imports against the repository root, so run them from there.

## Credit

TRM is [Jolicoeur-Martineau, 2025](https://arxiv.org/abs/2510.04871), which builds on
[HRM](https://arxiv.org/abs/2506.21734). This codebase descends from that work. `vendor/` pins the
repos I read or measured against, including [RE-ARC](https://github.com/michaelhodel/re-arc), which
generates CDFM's training data, and [mdlARC](https://github.com/mvakde/mdlARC), a 75M parameter
baseline that reaches 44% on ARC-AGI-1 for about $0.67 of compute.
