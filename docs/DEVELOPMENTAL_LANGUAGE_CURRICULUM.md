# Developmental Language Curriculum & Locked 32-Word Seed Lexicon

**Status:** Engineering Design Specification (`v1.2`, December 27, 2026)  
**Target Modules:** `holofield/grounded_language.py` & `holofield/marmoset_world.py`  
**Parent Spec:** [`../BLUEPRINT.md`](../BLUEPRINT.md) §3.5 · **License:** Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`)

---

## 1. Locked `32`-Word Seed Lexicon (`uint32` Warp-Aligned Table, Slots `0..31`)

All initial communication between two independent `CommunicatingMarmoset` brains passes strictly as **plain UTF-8 Micro-English strings** (`1–5` words per turn, zero shared weights, zero hidden-tensor telepathy) drawn from **32 grounded primitives** (occupying `25%` of one `128`-D `LexicalSemanticHolon` channel—half of the `50%` `AutoMitosis` threshold—and sustaining `SNR > 26` on an `M = 1024` unitary wave bus):

| Category (`Count`) | Slots | Exact Words | Primary Grounding Circuit |
| :--- | :---: | :--- | :--- |
| **Perception & Actions (`9`)** | `0–8` | `see`, `have`, `need`, `go`, `give`, `press`, `danger`, `?`, `where` | `ventral_what` (`see`), `basal_action_gate` (`go`/`give`/`press`), `interoceptive_drive` (`need`/`danger`), `granular_pfc_planner` (`?`/`where`) |
| **Objects & Agents (`6`)** | `9–14` | `food`, `drink`, `key`, `door`, `you`, `me` | `ventral_what` (objects) + `social_other_tracker` (`me`/`you` perspective swap via relative holonomy $Q_{AB}$) |
| **States & Colors (`5`)** | `15–19` | `red`, `blue`, `open`, `locked`, `tired` | `ventral_what` (`red`/`blue`), `cerebellar_predictor` (`open`/`locked`), `interoceptive_drive` (`tired` $\approx P_{\text{sleep}}$) |
| **Space & Deixis (`6`)** | `20–25` | `north`, `south`, `east`, `west`, `here`, `there` | `dorsal_where` allocentric `RNS-FHRR` map (`north/south/east/west`) vs. egocentric deixis (`here/there`) |
| **Time, Sequence & Turn (`6`)** | `26–31` | `wait`, `now`, `then`, `done`, `yes`, `no` | `vocal_text_production` antiphase oscillator, non-commutative GHRR ordering (`then`/`done`), confirmation/inhibition |

### Three Separate Physiological Drives & Why `hungry`/`thirsty` Are Reserved for Stage `D6`
`interoceptive_drive` tracks **three independent homeostatic meters**:
1. **Hunger** (relieved by `food`)
2. **Thirst** (relieved by `drink`)
3. **Sleep Pressure $P_{\text{sleep}}$** (relieved by NREM/REM consolidation, expressed via `tired`)

Separating Hunger and Thirst enables genuine **reciprocal barter** (Agent A holds surplus `food` while needing `drink`; Agent B holds surplus `drink` while needing `food`). Keeping `hungry` and `thirsty` *out* of the 32 base primitives is deliberate:
- **`tired`** is required because no `"sleep"` noun exists in slots `0–31`.
- **`need food`** and **`need drink`** already express hunger and thirst compositionally using the same general `need + [X]` schema as `need red key`—forcing causal understanding instead of 1-word reflex stickers.
- **Stage `D6` Live Taught-Word Benchmark:** Once all 32 base anchors are locked, a human teaches `"hungry := need food"` and `"thirsty := need drink"` live, verifying that `LexicalSemanticHolon` consolidates new compound words via `AutoMitosis` (`IMMATURE_NURSERY -> MATURE_ANCHOR`) with **`0.0` drift** on all 32 original anchors.

---

## 2. Five Developmental Design Laws (Marmoset Ontogeny + Human Toddler Research)

Synthesized from infant marmoset vocal development (Takahashi et al., 2013, 2015, 2017; Zhang & Ghazanfar, 2016; Borjon et al., 2016; Liao et al., 2018; Gültekin & Hage, 2017, 2018; Chow et al., 2015) and human toddler acquisition (Tomasello, 1992, 1995, 2003; Yu & Smith, 2007; Carey & Bartlett, 1978; Markman & Wachtel, 1988; Braine, 1963; Charney, 1980; Loveland, 1984; Chouinard & Clark, 2003; Chouinard, 2007):

1. **Interoceptive Urgency Before Syntax:** Early utterances ride on slow (`~0.1 Hz`) autonomic/homeostatic oscillations (`interoceptive_drive`), grounding speech in survival needs (`danger`, `tired`, `need food`) before compositional grammar develops.
2. **Tight Temporal Contingency ($\Delta t$ Eligibility Gate) + Active Interruption Suppression:** Social feedback only updates vocal-lexical weights when received inside a short eligibility window (`1–3` environment steps). Non-contingent passive exposure yields zero maturation (Takahashi et al., 2017 yoked twin proof). Incoming text engages `trn_thalamic_gate` motor inhibition to prevent overlap (Chow et al., 2015).
3. **Triadic Joint Attention + Nullspace Anchor Contrast:** Cross-situational co-occurrence inside a shared gaze cone establishes bedrock nouns; locking them into protected `AlphaEdit` nullspace anchors $\mathbf{K}_{\text{lex}}$ both enforces **`0.0` cipher drift** and enables 1–3 shot **mutual-exclusivity fast mapping** of residual properties (`red`, `blue`, `open`, `locked`).
4. **Scaffolded Compositional Arity (`Holophrase -> Pivot -> Verb-Island -> Full GHRR Frame`):** Restricting active non-commutative $\mathrm{SU}(2)^{M/2}$ GHRR role slots (`1 -> 2 -> 3+`) sharpens each thematic binding before multi-step plans are attempted.
5. **Deictic Speech-Role Involution & Epistemic-Gap Gating:** `me`/`you` and `here`/`there` are never static noun pointers—they invert across speaker/listener frames via `EquivariantFrameReadout` relative holonomy $Q_{AB} = \bar{Q}_A Q_B$ (Charney, 1980; Loveland, 1984). Queries (`?`, `where`) trigger solely on internal uncertainty and partner epistemic delta $\Delta_{\text{partner}}$ (Chouinard, 2007)—never via a dense "reward-for-talking" bonus.

---

## 3. Seven-Stage Developmental Communication Curriculum (`D0 -> D6`)

All 32 seed words partition cleanly across `D0–D5` (`4 + 6 + 7 + 5 + 4 + 6 = 32` unique primitives), followed by `D6` post-seed live human-taught word expansion:

| Stage | Developmental Analog | New Words (`Count` / `Cum.`) | Active GHRR Slots & Arity | Core Learning Mechanism | Promotion Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`D0`** | Marmoset PND 1–30 / Human 0–8 mo | `danger`, `tired`, `yes`, `no` (`4` / **`4`**) | `1`-token proto-calls (`ATTR` / `EPIST`) | `~0.1 Hz` autonomic drive, `Δt ∈ [1,3]` contingent window, TRN interruption suppression, corollary check | Overlap `== 0.0`, corollary `top1 == 1.0`, F1 `>= 0.98`; yoked non-contingent control shows `0` gain |
| **`D1`** | Marmoset PND 30–45 / Human 9–15 mo | `food`, `drink`, `key`, `door`, `need`, `see` (`6` / **`10`**) | `1`-word holophrases (`OBJ` / `ACT`) | Triadic joint-attention cone + cross-situational NREM-SHY SVD intersection $\to \mathbf{K}_{\text{lex}}^{(1)}$ | Disjoint 1-word grounding `top1 >= 0.95`; `D0` drift `== 0.0` |
| **`D2`** | Human 15–20 mo | `red`, `blue`, `open`, `locked`, `have`, `go`, `press` (`7` / **`17`**) | `2`-word pivots (`ACT+OBJ`, `ATTR+OBJ`, etc.) | 1–3 shot mutual-exclusivity fast mapping onto `cerebellar_predictor` residuals; non-commutative GHRR | Fast mapping `>= 0.95` in `<= 3` shots on unseen combinations (e.g., `blue key` from `red key`+`blue door`); `D0–D1` drift `== 0.0` |
| **`D3`** | Human 18–24 mo | `give`, `north`, `south`, `east`, `west` (`5` / **`22`**) | `2–3` word Verb-Islands (`give [ATTR] [OBJ]`, `see [OBJ] [WHERE]`) | Verb-Island schemas + occluded `RNS-FHRR` compass persistence + prosocial barter (`give`) | Cooperative barter/transfer `>= 0.92` on unseen room layouts; `D0–D2` drift `== 0.0` |
| **`D4`** | Human 20–26 mo | `you`, `me`, `here`, `there` (`4` / **`26`**) | `2–4` word Deictic frames (`WHO+ACT+OBJ`, `OBJ+WHERE`) | `EquivariantFrameReadout` relative holonomy $Q_{AB}$ involution ($\mathcal{J}_{\text{in}}$ vs. $\mathcal{J}_{\text{out}}$) | **`0.0%` pronoun-reversal error** across bidirectional swaps; `D0–D3` drift `== 0.0` |
| **`D5`** | Human 24–30 mo | `?`, `where`, `wait`, `now`, `then`, `done` (`6` / **`32`**) | Full `2–5` word Micro-English + repair | Chouinard epistemic-gap queries (`h3` PFC uncertainty + $\Delta_{\text{partner}}$), temporal rotors, repair recasts | Asymmetric lock-and-lever solve `>= 0.90` (vs. `< 0.25` mute/yoked controls), `0.0` overlap, `HumanTranscriptJudge` `100%` & `10/10` cipher mutants rejected |
| **`D6`** | Post-Seed Taught Word Expansion | `hungry`, `thirsty` (`+2` / **`34`**) | Compositional aliases (`hungry := need food`, `thirsty := need drink`) | Live human teaching consolidated via NREM `AutoMitosis` (`IMMATURE_NURSERY -> MATURE_ANCHOR`) | Exact compositional equivalence + **`0.0` drift** on all 32 base anchors |

### Example Grounded Micro-English Dialogues (Readable Directly by Humans)

```text
# D3/D4: Reciprocal Hunger/Thirst Barter & Perspective Swap
Marmoset-A: me need drink
Marmoset-B: me have drink here
Marmoset-A: you where ?
Marmoset-B: me east
Marmoset-A: go east
Marmoset-B: give you drink
Marmoset-A: done yes

# D5: Asymmetric Timed Lock-and-Lever + Sleep Handoff
Marmoset-A: door locked north
Marmoset-A: where blue key ?
Marmoset-B: no see blue key
Marmoset-B: press blue now ?
Marmoset-A: wait
Marmoset-A: me tired
[Marmoset-A executes NREM-SHY + Shadow-REM -> wakes]
Marmoset-A: press blue now
Marmoset-B: press blue done
Marmoset-A: door open north then go north
```

---

## 4. Verified Bibliography

- Borjon, J. I., Takahashi, D. Y., Cervantes, D. C., & Ghazanfar, A. A. (2016). *J. Neurophysiol.*, 116(2), 753–764.
- Braine, M. D. S. (1963). The ontogeny of English phrase structure: The first phase. *Language*, 39(1), 1–13.
- Carey, S., & Bartlett, E. (1978). Acquiring a single new word. *Papers and Reports on Child Language Development*, 15, 17–29.
- Charney, R. (1980). Speech roles and the development of personal pronouns. *J. Child Language*, 7(3), 509–528.
- Chouinard, M. M. (2007). Children's questions: A mechanism for cognitive development. *Monogr. SRCD*, 72(1).
- Chouinard, M. M., & Clark, E. V. (2003). Adult reformulations of child errors as negative evidence. *J. Child Language*, 30(3), 637–669.
- Chow, C. P., Mitchell, J. F., & Miller, C. T. (2015). Vocal turn-taking in a non-human primate is learned during ontogeny. *Proc. R. Soc. B*, 282(1808), 20150069.
- Eliades, S. J., & Wang, X. (2008). *Nature*, 453(7198), 1102–1106.
- Gültekin, Y. B., & Hage, S. R. (2017). *Nature Communications*, 8, 14046; (2018). *Science Advances*, 4(4), eaar4012.
- Liao, D. A., Zhang, Y. S., Cai, L. X., & Ghazanfar, A. A. (2018). *PNAS*, 115(12), 3168–3173.
- Loveland, K. A. (1984). Learning about points of view: Spatial perspective and the acquisition of "I/you". *J. Child Language*, 11(3), 535–556.
- Markman, E. M., & Wachtel, G. F. (1988). Children's use of mutual exclusivity to constrain the meanings of words. *Cognitive Psychology*, 20(2), 121–157.
- Nikolaus, M., & Fourtassi, A. (2023). Communicative feedback in language acquisition. *New Ideas in Psychology*, 68, 100985.
- Smith, L. B., & Yu, C. (2008). *Cognition*, 106(3), 1558–1568.
- Takahashi, D. Y., Narayanan, D. Z., & Ghazanfar, A. A. (2013). *Current Biology*, 23(21), 2162–2168.
- Takahashi, D. Y., Fenley, A. R., Teramoto, Y., et al. (2015). *Science*, 349(6249), 734–738.
- Takahashi, D. Y., Liao, D. A., & Ghazanfar, A. A. (2017). *Current Biology*, 27(12), 1844–1852.e6.
- Teramoto, Y., Takahashi, D. Y., Holmes, P., & Ghazanfar, A. A. (2017). *eLife*, 6, e20782.
- Tomasello, M. (1992). *First Verbs*. Cambridge University Press; (1995). *Joint Attention*; (2003). *Constructing a Language*. Harvard University Press.
- Yu, C., & Smith, L. B. (2007). *Psychological Science*, 18(5), 414–420.
- Zhang, Y. S., & Ghazanfar, A. A. (2016). *Current Biology*, 26(10), 1249–1260.
