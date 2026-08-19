# 05 · v1 — what we rejected (and why)

Each rejection had a real lesson. Use these as the "design honesty" arc of the talk: we tried the obvious moves and could justify discarding them.

---

## ❌ Slot-based rule state
- First v1 draft had a fixed-slot rule tensor $\mathbf r \in \mathbb R^{16 \times 256}$ — demos *write into it*, test *reads from it*.
- **Why wrong:** rules don't decompose into 16 slots. There's no reason to commit to any fixed shape. It's a bolted-on Hopfield-style abstraction; **any** fixed-shape "rule object" hits the same problem.
- **Stronger version:** rules are **not something we generate, induce, or compose**. Treat rules as **fundamental** — the model only acts consistently with one, never *produces* one. **No rule slot anywhere in the architecture.**

## ❌ Test as passive consumer of rule state
- Original v1 had the test grid passively reading from an aggregated rule representation built by the demos.
- **Why wrong:** test should be an **active query** that probes the demos directly. The demo-vs-test asymmetry is what makes the problem ICL — flatten it and you've turned the architecture into symmetric denoising.

## ❌ Demos separated from test in attention context
- First v1 draft kept demos and test in different attention contexts.
- **Why wrong:** over-correction. Demos and test should **share** attention; the **cross-iteration coupling** is what should be different — not the per-iteration attention pattern.

## ❌ Mirror-Descent ICL framing
- We considered framing v1 around **D'Angelo & Flammarion 2026** — *Transformers Implement Mirror Descent for ICL*.
- The paper proves a **3-layer transformer** can implement **one step of EG/MD** on a synthetic mixture-of-transition-distributions task.
- **Why wrong for ARC:** ARC's "rule" is a **program**. The MD-ICL paper's latent variable is a **simplex point of fixed low dimension**. Mirror descent on a simplex says nothing about inferring programs from demonstrations.
- **The lesson, in their words:** "*just because you reframed something, doesn't mean it works for any field. you need to look at the maths.*"
- **Don't let theoretical-sounding lenses substitute for confronting actual problem structure.**

## ❌ Schrödinger-Bridge framing
- Already covered in `02_v0_cdfm.md` — we never used SB-specific machinery (Sinkhorn / entropic OT / DDSBM IMF).
- The math is **conditional masked diffusion** with data coupling.
- Renaming **CDSF → CDFM** was an act of admitting what the model actually is.
- **The lesson:** decorative framing makes the work harder to communicate honestly. Stop dressing up plain mechanisms.

---

## Slide structure suggestion
- **One page per rejection** — each slide carries the rejection, the *why*, and the lesson. The lesson is the part that compounds.
- **Or one consolidated page:** four cards (slot · test-as-passive · demos-separated · MD-ICL) with the SB rename as a bottom callout. Use the design pattern from the existing TRM-diagnosis card slides.

## Punchy callouts
> "Rules are not something we generate, induce, or compose. **No rule slot anywhere.**"

> "Don't let theoretical-sounding lenses substitute for confronting actual problem structure."

> "Test should be an **active query**, not a passive reader."

These are the headline-card lines.
