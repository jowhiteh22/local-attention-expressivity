# Video script: 15-minute presentation

**Paper:** "Characterizing the Expressivity of Local Attention in Transformers" (Li & Cotterell, ACL 2026)
**Speakers:** Jordan (J) and Jacqueline (Q). Each part is spoken entirely by one person, and the parts alternate so you each speak for about the same amount of time (see the word counts at the end).
**Target length:** 14:30. The limit is 15:00, so you have about 30 seconds of safety.

The script uses plain spoken language. Say it in your own words if that is more natural, but keep the ideas and the order. Lines in `[SHOW: ...]` tell you what should be on screen. Lines in `[DO: ...]` are clicks in the interactive explorer. Do not read the bracketed lines out loud.

---

## Before you record

**Screen setup (one browser window, three tabs):**
1. The repo README on GitHub (scrolled to the top). Have the sections "1. The idea in plain words", "3.3 Temporal logic", "5. How global, local, and hybrid attention work", and "8. How the paper ran its experiments" ready to jump to by clicking the table of contents.
2. The interactive explorer (`docs/index.html`, or the GitHub Pages link). Start on tab 1. Close the glossary.
3. `src/local_attention.py` on GitHub, scrolled to `MaskedMultiHeadAttention.forward` (the line `scores = scores.masked_fill(~M, -1e9)`).

**Recording tips**
* Record in one take per segment (it is fine to stitch segments together). Say your section number at the start of each take so editing is easy.
* Zoom the browser to 125% so text is readable on a phone.
* Do a 2-minute practice run of the demo clicks so you do not hunt for buttons.
* Speak at a calm pace. About 140 words per minute is right.
* Test the explorer link in a private window before you record, so what you show matches what classmates will see.

## Timing at a glance

| Time | Part | Rubric piece | Speaker (whole part) |
|---|---|---|---|
| 0:00 – 0:40 | Opening | | Jacqueline |
| 0:40 – 3:25 | 1. The problem and what the paper adds | Problem and contribution | Jacqueline |
| 3:25 – 7:45 | 2. How it works | Technical mechanism | Jordan |
| 7:45 – 10:15 | 3. Live demo of the explorer | Interactive component | Jacqueline |
| 10:15 – 11:50 | 4A. Results | Results | Jacqueline |
| 11:50 – 13:05 | 4B. Critique, application, and 2026 status | Critique, application | Jordan |
| 13:05 – 14:30 | 5. Question for the audience | Question and discussion | Jordan |
| 14:30 | Close | | Jordan |

Handovers: each part ends with a one-line handover to the other speaker, so the switch sounds natural. Because Jacqueline also clicks through the demo, she has slightly more speaking time; Jordan has the longest single part (Part 2).

---

## Opening (0:00 – 0:40)

**[SHOW: title card or the top of the README]**

**JACQUELINE:** Hi everyone, I'm Jacqueline, and with me is Jordan. Today we're presenting a 2026 paper called "Characterizing the Expressivity of Local Attention in Transformers," by Jiaoda Li and Ryan Cotterell.

**JACQUELINE:** Here is the one-sentence version. Most people think letting a transformer look at only its recent tokens is a cheap trick that costs a bit of quality. This paper proves that it is actually a different ability, one that normal attention provably cannot do.

**JACQUELINE:** I'll explain the problem and what the paper adds. Jordan will show how it works. Then I'll run our interactive tool and go through the results, Jordan will give our critique, and he'll finish with a question for you to think about.

---

## Part 1: The problem and what the paper adds (0:40 – 3:25)

**[SHOW: README section "1. The idea in plain words"]**

**JACQUELINE:** Let's start with what we know. In a standard transformer, each attention head lets a token look at every earlier token. That's global attention. The cost grows with the square of the length, so it gets expensive for long inputs.

**JACQUELINE:** Local attention fixes that. Each token looks only at a small window of recent tokens. The smallest window is k equals one: just the token right before. Now the cost grows in a straight line. Longformer and BigBird use this idea.

**JACQUELINE:** Here is the puzzle. If local attention just throws information away, you would expect worse models. But people kept seeing local attention models perform better, even when the compute was the same. Nobody had a real explanation for why.

**[SHOW: README table in section "2. The problem and what the paper adds"]**

**JACQUELINE:** The authors give one, and it comes in three steps. First, to study what a model can do, they treat the transformer as a yes or no machine. It reads a string, and at the end token it answers: is this string in the language? A "language" here just means a rule, like "strings that end in a."

**JACQUELINE:** Second, they build on the authors' own earlier paper. That one proved that a transformer with only global attention matches a small piece of logic that has one operator, called P, which means "at some earlier position."

**JACQUELINE:** Third, and this is the new contribution: adding local attention gives the model a second operator, called Y, which means "at the position right before." They prove that P and Y are incomparable. Neither one can do everything the other can. So global and local attention are complementary, and a hybrid of the two is strictly more powerful than either alone.

**JACQUELINE:** And one more result: among local windows, a window of one token is the strongest, as long as you have enough layers.

**JACQUELINE:** So what changed is the story. Before, local attention was a speed trick. Now it is a new capability. Jordan will now show you how that works.

---

## Part 2: How it works (3:25 – 7:45)

**[SHOW: README section "3.3 Temporal logic"]**

**JORDAN:** To see why, we need a tiny bit of logic. Take the string c, a, b, c, a, followed by the end token. The operator Y asks about the position right before. At the end token, the position right before is an a, so "ends in a" is true. That rule uses only Y.

**JORDAN:** The operator P asks if something was true anywhere earlier. "Starts with a" needs P, because you have to find the first position among everything before you. That rule uses only P.

**JORDAN:** And "contains the substring ab" needs both. You look somewhere earlier for a b, and you check that the token right before that b was an a. In this string, position three is a b, and position two is an a. So you need P and Y together.

**[SHOW: README section "5. How global, local, and hybrid attention work", the three mask grids]**

**JORDAN:** Now, how does attention connect to this? The key idea is that nothing changes about the transformer except one thing: the mask. A mask is a grid of yes and no. Each row is a token doing the reading. Each column is a token that might be read.

**JORDAN:** For global attention, a token may read every earlier token, so the grid is a full triangle. For one-local attention, a token may read only the token right before it, so the grid is a single diagonal line. A hybrid layer has some heads of each kind.

**[SHOW: the sentence "A 1-local head copies the previous token"; stay on the mask grids]**

**JORDAN:** Here is why that matters. A global head returns a weighted average of everything before it. The previous token is just one slice of that average, and the slice gets thinner as the text gets longer, like one over N. With the finite-precision numbers real computers use, that slice eventually rounds away. Also, with no position information, the head cannot even tell which token is the last one.

**JORDAN:** A one-local head has exactly one token it can read. Softmax over a single item gives weight one. So the head simply copies the previous token, exactly, at any length. That is the Y ability.

**[SHOW: README pseudocode in section "6. Pseudocode and code"]**

**JORDAN:** Here is the core step in pseudocode. For each token, we compute scores against every token, then we keep only the scores the mask allows, then softmax, then take the weighted average of the values. For a hybrid, each head just gets its own mask.

**[SHOW: src/local_attention.py, the line `scores = scores.masked_fill(~M, -1e9)`]**

**JORDAN:** In code, it is one line. We set every forbidden score to a huge negative number, so softmax gives it zero weight. Each head has its own mask. That is the whole difference between global, local, and hybrid.

**JORDAN:** The paper then proves a matching theorem for each case. All-global heads recognize exactly what you can write with P. All-local heads, exactly what you can write with Y. And a mix, both.

**JORDAN:** There are two caveats the authors state themselves. One: "window one is best" assumes enough layers. Two: all of this is for models with no positional encodings, and position information can change the picture. Jacqueline will now show it in the explorer.

---

## Part 3: The interactive demo (7:45 – 10:15)

**[SHOW: the explorer, tab 1 "Masks"]**

**JACQUELINE:** Now let's try it. This is the explorer in our repository. Anyone can open it with no setup. Each tab starts with a plain-English box and numbered steps.

**[DO: leave the model type on Hybrid, string "abcab"]**

**JACQUELINE:** Tab one shows a layer with four heads. Right now it's a hybrid, so two heads are local, in teal, and two are global, in orange. Each grid is that head's mask.

**[DO: click the "EOS" button under "Pick the token that is reading"]**

**JACQUELINE:** I'll pick the end token as the reader. The text below tells us exactly what it reads. The local heads read only the b right before it. The global heads read everything.

**[DO: click "Local-only", then drag the window k slider from 1 to 4]**

**JACQUELINE:** If I switch to local-only, all four heads are teal. And as I drag the window k, the thin diagonal widens into a band that is k cells wide.

**[DO: scroll to the cost chart; type 4096 in the length box and press Enter]**

**JACQUELINE:** Down here is the efficiency story. At four thousand ninety-six tokens, a layer of global heads looks at over thirty-three million pairs. Four local heads look at about sixteen thousand. That's why people use it.

**[DO: click the tab "2 · Why local?"; set length to 20, then drag it to 500]**

**JACQUELINE:** Tab two is the key idea. We want to decide if a string ends in a. We make two strings that are identical except for the last token: one ends in a, one ends in b. This chart shows how different the global head's output is for the two strings. At length twenty, the gap is clear. As I drag the length up, the gap shrinks, and the dashed line is the smallest difference that eight-bit numbers can store. Once the curve drops under the dashed line, the head cannot tell the strings apart. The one-local head never has this problem, because it only reads one token.

**[DO: click the tab "3 · Predict"; choose "Contains the substring ab"; tick only "Hybrid"; click "Answer explained"]**

**JACQUELINE:** Tab three is a prediction game. Pick a rule, guess which attention types can learn it, and check. For "contains the substring ab," I guess that only the hybrid works, because it needs both P and Y. The tool says I'm right and explains why.

**[DO: click the tab "4 · Results"]**

**JACQUELINE:** And tab four lets you click through our own experiment results, which is where we go next.

---

## Part 4A: Results (10:15 – 11:50), spoken by Jacqueline

**[SHOW: README section "8. How the paper ran its experiments", the table of rules]**

**JACQUELINE:** First, how the paper tested its theory. For formal languages, they picked two rules from each class: ends in a, starts with a, contains ab, and so on. They trained transformers on strings up to length forty, then tested on strings up to length five hundred. A model that learned the real rule keeps working on long strings. One that cannot falls to about fifty percent, a coin flip.

**[SHOW: the paper's results table in README section 8.1, or the explorer tab 4 heatmap]**

**JACQUELINE:** The results match the theory. Local-only models succeed only on the "ends with" rules. Global-only models succeed on the "starts with" and "somewhere before" rules but fail the "ends with" rules. Hybrids with a window of one succeed on everything inside the combined class, including "contains ab," which neither pure type can learn.

**[SHOW: README section 8.2, then the perplexity bars in the explorer tab 4]**

**JACQUELINE:** They also trained a GPT-2-small-style model on WikiText-2. Replacing half the heads with one-local heads lowered perplexity under every positional encoding: by about seventy points with learned positions, fifteen with RoPE, and eleven-and-a-half with sinusoidal.

**[SHOW: README section 9, the heatmap figure from our reproduction]**

**JACQUELINE:** We also reproduced the formal-language part on a laptop, with a smaller model, 1,500 training steps, and two seeds. The pattern came out the same: global solves only the "somewhere earlier" rules, one-local solves only the "ends with" rule, and only the hybrid solves them all. It is a sanity check, not a full replication.

**JACQUELINE:** That is the evidence. Jordan will now give our critique.



---

## Part 4B: Critique, application, and 2026 status (11:50 – 13:05), spoken by Jordan

**[SHOW: README section 10 "Critique"]**

**JORDAN:** Thanks, Jacqueline. Now our critique. Four points.

**JORDAN:** One. "Can express" is not "will learn." The paper itself shows that larger windows, k equals two or four, usually fail to reach perfect generalization even though they can express the rule. Our runs agree.

**JORDAN:** Two. "Window one is best" has conditions. It needs enough layers, and in the paper's own WikiText runs, local-only models actually preferred larger windows with RoPE and sinusoidal encodings.

**JORDAN:** Three. The clean results are for models with no positions, but real models use RoPE or learned positions, which change the picture. And the natural-language evidence is thin: one small model, one small dataset, and the authors call it a sanity check.

**JORDAN:** Four, and this one is our own idea, not the paper's. Trained models are known to build previous-token heads on their own. That looks like the same ability this paper formalizes. It is worth testing, but nobody has shown the link yet.

**JORDAN:** For application: if you design a small or efficient model, giving a few heads a one-token window is cheap and worth an ablation. It is not proven at scale.

**JORDAN:** And the paper was published at ACL in 2026, so it is current. It extends the authors' earlier work on global attention.

---

## Part 5: Question for the audience (13:05 – 14:30)

**[SHOW: a plain slide with the question text, or README section 12]**

**JORDAN:** Here is our question. A global-only transformer can read every earlier token. Yet it cannot reliably decide whether a string ends in a. Why not? What is the smallest change that fixes it? And does that change make the global heads unnecessary?

**[PAUSE: stay on the question for 10 seconds without talking. Say "Pause the video and think about it" before the pause.]**

**JORDAN:** Here is our answer. Why not: to answer, the model has to find the last token. A global head gives a weighted average over everything before it, so the last token is only a one-over-N slice. It gets lost as the string grows, and with finite precision it disappears. With no position information, the head does not even know which token is last.

**JORDAN:** The smallest fix: make one head one-local. It can read only one token, so its weight is exactly one, and it copies the previous token.

**JORDAN:** And does that make global heads unnecessary? No. A one-local-only model can recognize "ends in a," but it cannot recognize "starts with a," because the first token is far outside its window. P and Y are incomparable, so you want both. Together they handle rules like "contains ab" that neither can do alone.

**JORDAN:** If you want to go further: with RoPE, would you expect the one-local head's advantage to grow or shrink? The paper's WikiText results give you a hint.

---

## Close (14:30)

**[SHOW: the repo README top, with the explorer and notebook links]**

**JORDAN:** Everything is in our GitHub repo: the README, the explorer, a guided notebook, and the code. Thanks for watching, from both of us.



---

---

## Speaking balance

Run `python script/count_words.py` to recount if you change the script. Current split is in the table below (spoken words only, not the bracketed cues).

| Speaker | Parts | Words | Share | Time at 140 words per minute |
|---|---|---|---|---|
| Jordan | 2, 4B, 5, close | 929 | 48% | about 6.6 min |
| Jacqueline | Opening, 1, 3, 4A | 989 | 52% | about 7.1 min |
| **Total** | | **1,918** | | **about 13.7 min of speaking** |

Add about 10 seconds for the pause on the question and 30 to 50 seconds for demo clicks, and the video comes to roughly 14 to 14.7 minutes. If you want the split even, move one sentence from Part 4A to Part 4B.

## If you run long (cut in this order)
1. The two "caveat" sentences at the end of Part 2 can be shortened to one.
2. In Part 3, skip the cost chart (the 4096 click).
3. In Part 4, drop the "application" sentence.

## If you run short
Add 20 seconds in Part 3: click one result cell in tab 4 and say what its curve shows (accuracy versus test length).
