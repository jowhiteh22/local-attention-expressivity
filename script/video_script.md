# Video script: 15-minute presentation

**Paper:** "Characterizing the Expressivity of Local Attention in Transformers" (Li & Cotterell, ACL 2026)
**Speakers:** Jordan (J) and Jacqueline (Q). The talk has the four parts the course requires. Each part is spoken entirely by one person, and the parts alternate so the speaking time is about even.
**Target length:** about 13:40. The hard limit is 15:00, interactive component included.

Start talking right away with Part 1 (no opening or intro slide). Lines in `[SHOW: ...]` say what is on screen. Lines in `[DO: ...]` are clicks in the interactive explorer. Do not read the bracketed lines out loud. Say it in your own words if that is more natural, but keep the equations and the order.

---

## Before you record

**Screen setup (one browser window, four tabs):**
1. The repo README on GitHub, with section links ready: "3.3 Temporal logic", "5. How global, local, and hybrid attention work", "6. Pseudocode and code", "8. How the paper ran its experiments", "9. Our reproduction", "10. Critique".
2. `src/local_attention.py` on GitHub, scrolled to `MaskedMultiHeadAttention.forward` (the `masked_fill` line).
3. `src/PSEUDOCODE.md` on GitHub (BUILD_MASK and HEAD blocks).
4. The interactive explorer (`docs/index.html` or the GitHub Pages link), on tab 1 "Masks", glossary closed.

**Recording tips**
* Record each part as its own take and say the part number first, so editing is easy.
* Zoom the browser to 125%. Practice the explorer clicks once so you do not hunt for buttons.
* About 140 words per minute is a calm pace.
* Test the explorer link in a private window before recording.

## Timing at a glance

| Time | Part | Rubric piece | Speaker (whole part) |
|---|---|---|---|
| 0:00 – 2:10 | 1. Problem and contribution | Problem and contribution | Jacqueline |
| 2:10 – 7:00 | 2. How it works (equations, masks, pseudocode, code) | Technical mechanism | Jordan |
| 7:00 – 8:30 | Interactive explorer, shown (start of Part 3) | Interactive component | Jacqueline |
| 8:30 – 11:55 | 3. Results, critique, application, 2026 status | Results and critique | Jacqueline |
| 11:55 – 13:40 | 4. Question, 15 s pause, then answer | Question and discussion | Jordan |

Total about 13:40, which leaves over a minute of safety under the 15:00 limit. If you finish well under 13 minutes, use the "If you run short" list.

---

## Part 1: Problem and contribution (0:00 – 2:10), spoken by Jacqueline

**[SHOW: README section "1. The idea in plain words"]**

**JACQUELINE:** This paper asks a simple question about attention: what can a transformer compute, and does the type of attention change the answer? Standard softmax attention is global. At position n, a head reads every earlier position. The cost is quadratic in the length N. So efficient models restrict some heads to a local window of the previous k tokens, as in Longformer and BigBird. Cost drops to order N times k.

**JACQUELINE:** The puzzle is that local attention is usually described as an approximation, something that trades quality for speed. But in practice hybrids with local heads often match or beat all-global models at the same compute. A pure approximation story cannot explain that, and nobody had a formal reason.

**[SHOW: README table in section "2. The problem and what the paper adds"]**

**JACQUELINE:** Here is what earlier work established. The authors' earlier paper proved that a transformer with only global, unique-hard or soft attention, with no positional encoding and fixed precision, recognizes exactly the languages definable in linear temporal logic with one operator, P, "at some earlier position." Call that LTL[P].

**JACQUELINE:** This paper adds the local half. It shows that k-local attention corresponds to a different operator, Y-up-to-k, "at one of the previous k positions." So k-local attention gives LTL[Y up to k]. The main result is that P and Y are incomparable. There are languages only P can define, for example "the string starts with a," and languages only Y can define, for example "the string ends with a." So a hybrid with both is strictly more expressive than either alone.

**JACQUELINE:** Two more results. Window k equals one is the most expressive window, given enough layers, and the hybrid class LTL[P, Y] has an exact characterization by a forbidden pattern in the minimal automaton. So the paper turns "local is a cheap approximation" into "local is a separate capability." Jordan will now show how the construction works.

---

## Part 2: How it works (2:10 – 7:00), spoken by Jordan

**[SHOW: README section "3.3 Temporal logic"]**

**JORDAN:** First the setup. The transformer is a recognizer. It reads the string w_1 to w_N plus an end token, and the yes or no answer is read from the final layer at the end-token position, N plus one. A language is the set of strings it accepts.

**JORDAN:** The logic is evaluated at that last position. Define P phi at position n to be true if there exists m less than n where phi holds. Define Y-up-to-k phi at n to be true if there exists m with n minus k at most m, and m less than n, where phi holds. Y with no subscript is k equals one: the token right before.

**JORDAN:** Examples at the end token. "Ends with a" is Y of Q_a, only a local operator. "Starts with a" is P of "Q_a and nothing is before it," only a global one. "Contains the substring ab" is P of "Q_b and Y of Q_a," which needs both.

**[SHOW: README section "5. How global, local, and hybrid attention work", the mask grids and the equations]**

**JORDAN:** Now the mechanism. The only thing that changes between global, local, and hybrid attention is the mask. Each head computes scores S[n, m] equals q_n dot k_m over the square root of d_k. A mask M restricts which m a position n may read: alpha[n, :] equals softmax of S[n, :] over the set where M[n, m] equals one, and the head output is the sum over m of alpha[n, m] times v_m.

**JORDAN:** Global mask: M-star[n, m] equals one exactly when m is less than n. That is a lower triangle, strictly causal. The k-local mask: M-k[n, m] equals one exactly when the maximum of one and n minus k is at most m, and m is less than n. That is a band of width k below the diagonal. A hybrid layer gives different heads different masks, and the head outputs are concatenated.

**[SHOW: PSEUDOCODE.md, the BUILD_MASK and HEAD blocks]**

**JORDAN:** The pseudocode has two steps you can implement directly. BUILD_MASK: for each query position n, if the head is global, set M[n, m] to one for every m less than n. If the head is k-local, set M[n, m] to one for m from max of one and n minus k, up to n minus one. HEAD: project H into Q, K, V, compute the scaled scores, softmax only over the allowed positions, and take the weighted sum of V. If no position is allowed, as at n equals one, the output is zero.

**[SHOW: src/local_attention.py, the masked_fill line]**

**JORDAN:** In PyTorch, that is a few lines. We build M with the two mask functions. Then `scores = scores.masked_fill(~M, -1e9)` pushes every forbidden score to a huge negative number. Then `alpha = softmax(scores) * M`, where the multiply makes sure fully masked rows output zero instead of a uniform average. Then `out = alpha @ V`. A block is post-layer-norm: `G = LayerNorm(H + Attn(H))`, then `H = LayerNorm(G + FFN(G))`. The recognizer stacks blocks and classifies at the end token.

**JORDAN:** Why this gives the logic. A global head with a hard attention pattern can ask "did any earlier position satisfy phi," which is P. A 1-local head has exactly one visible token, so softmax over one item is exactly weight one, and it copies the previous token's representation without error at any length. That is Y. To show a global head cannot do the same, take two strings that differ only in the last token. In the global head, that token carries weight about one over N in an average, so as N grows the two outputs differ by less than one precision step of fixed-point arithmetic, and they become identical. With no positional encoding, the head also cannot tell which token is last.

**JORDAN:** The theorems then say: all-global heads recognize exactly LTL[P]; all k-local heads exactly LTL[Y up to k]; and a mix exactly LTL[P, Y up to k]. For depth, a k-local construction can need up to k layers to simulate a 1-local one, which is why window one is the best at unbounded depth. Two caveats from the paper: this is for no positional encoding, and positional encodings can erase part of the gap.

---

## Part 3: Interactive explorer, results, critique, and application (7:00 – 11:55), spoken by Jacqueline

**[SHOW: the explorer, tab 1 "Masks". Just show these, do not narrate at length.]**

**[DO: Hybrid, string "abcab", click EOS reader; click Local-only and drag k from 1 to 4; click tab "2 · Why local?" and drag length from 20 to 500]**

**JACQUELINE:** Before the results, here is the interactive explorer from our repo, which draws the masks Jordan just described. Tab one shows each head's mask. Teal heads are local, orange are global. Pick the end token as the reader and you see which tokens each head reads. As k grows, the diagonal widens into a band of width k, and the cost chart shows quadratic versus linear growth. Tab two plots the precision argument: the gap between a global head's outputs on "ends in a" versus "ends in b" strings shrinks with length and falls under the eight-bit step near length 255, while the one-local gap never shrinks. Tab three lets you predict which attention types can learn a rule, and tab four holds our results.

**[SHOW: README section "8. How the paper ran its experiments"]**

**JACQUELINE:** Now the evidence. For formal languages, the paper picks eight rules in four groups: two definable with Y only, two with P only, two that need both, and two beyond LTL[P, Y], including bounded Dyck depth 2. Every model is a yes or no recognizer like the one Jordan described. Models are five layers, d equals 64, eight heads, trained on strings up to length 40, and tested on lengths 41 to 500. The metric is the longest length with perfect accuracy. They run five seeds and three learning rates.

**[SHOW: explorer tab "4 · Results", the heatmap]**

**[DO: click tab 4; show the heatmap; click one cell to show its curve]**

**JACQUELINE:** The results match the theory, and the pattern is sharp. For example, local-only with k equals one reaches perfect length 500 on "ends with a" while global-only does not, and global-only reaches 500 on "starts with a" while local-only does not. Global-only models generalize on "starts with a" and the other P rules and fail on "ends with." Local-only models do the reverse. Only hybrids with k equals one reach perfect length on "contains ab," which neither pure type can do. On the beyond rules, nothing generalizes under no positions. For language modeling, on WikiText-2 a GPT-2-small-style hybrid with one-local heads cut perplexity by 69.7 with learned positions, 15.2 with RoPE, and 11.5 with sinusoidal, compared with global only.

**[SHOW: README section 9, our reproduction heatmap]**

**JACQUELINE:** We reproduced the formal-language part on a laptop with two-layer models, 1,500 steps, and two seeds. The same pattern appears: global solves the "starts with" rules, one-local solves "ends with," and only the hybrid solves "contains ab" and "ab repeated." It is a sanity check, not a full replication.

**[SHOW: README section 10 "Critique"]**

**JACQUELINE:** Our critique, four points. One, expressible is not learnable: windows k equals two and four usually fail perfect length even though they can express the rule. Two, window one is best only with enough layers, and in the paper's own WikiText runs, local-only preferred larger windows with RoPE and sinusoidal encodings. Three, the clean theory is for no positional encoding, and the natural-language evidence is one small model on one small dataset, which the authors call a sanity check. Four, our own idea, not the paper's: trained transformers are known to build previous-token heads, which looks like the same ability. That link is untested.

**JACQUELINE:** For application, if you build a small efficient model, giving a few heads a one-token window is cheap and worth an ablation. It is not proven at scale. And on being current: the paper appeared at ACL in 2026, so it is current, and it extends the authors' earlier global-attention result.

---

## Part 4: Question for the audience (11:55 – 13:40), spoken by Jordan

**[SHOW: a plain slide with the question text, or README section 12]**

**JORDAN:** Here is our question, and it needs reasoning, not recall. A global-only transformer can read every earlier token. Yet it cannot reliably decide whether a string ends in a. First, why not? Second, what is the smallest change that fixes it? Third, does that change make the global heads unnecessary? Pause the video and think about it. I'll give you a moment.

**[PAUSE: stay on the question for 15 seconds without talking.]**

**JORDAN:** Here is the answer. Why not: to decide "ends in a," the head must find the last token. A global head returns a weighted average over everything before the end token, so the last token is a slice of about one over N. As N grows, that slice falls under the numeric precision and disappears, and with no position information the head cannot even tell which token is last.

**JORDAN:** The smallest fix: make one head one-local. It sees one token, so softmax gives it weight exactly one, and it copies the previous token.

**JORDAN:** Does that make global heads unnecessary? No. A one-local-only model cannot recognize "starts with a," because the first token is far outside its window. P and Y are incomparable, and rules like "contains ab" need both. Everything is in our GitHub repo: the README, the explorer, a guided notebook, and the code. Thanks for watching.

---

## Speaking balance

Run `python script/count_words.py` to recount if you change the script. Spoken words only, not the bracketed cues.

| Speaker | Parts | Words | Share | Time at 140 words per minute |
|---|---|---|---|---|
| Jordan | 2 (how it works), 4 (question) | 880 | 51% | about 6.3 min |
| Jacqueline | 1 (problem), 3 (explorer, results, critique) | 841 | 49% | about 6.0 min |
| **Total** | | **1,721** | | **about 12.3 min of speaking** |

Add about 15 seconds for the pause and about 60 to 90 seconds for the explorer clicks, which gives roughly 13.5 to 14 minutes. Jacqueline also drives the screen for the explorer, which evens out the on-screen time.

## If you run long (cut in this order)
1. In Part 2, shorten the two caveats to one sentence.
2. In Part 2, skip the tab 2 demo (the precision plot).
3. In Part 3, drop the application sentence.

## If you run short
In Part 3, click a second result cell in tab 4 and say what its accuracy-versus-length curve shows.
