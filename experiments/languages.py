"""The "languages" (yes/no string-recognition tasks) used in the experiment.

A *formal language* here is just a rule that says which strings are "in" and which are "out",
for example "strings ending in a". The model must learn the rule from examples, then prove it
learned the rule (not a shortcut) by getting long strings it has never seen right.

For each language we write (1) an exact checker, e.g. ends_a(w), and (2) a sampler that builds
a random string that is IN (label 1) or OUT (label 0) the language, so training data is 50/50.
Which logic fragment each language belongs to (LTL[Y], LTL[P], LTL[P,Y]) comes from the paper's Section 5.1.

Each language has  sample(length, label, rng) -> list[int]  returning a string of exactly that
length that is (label=1) in / (label=0) not in the language, or None if impossible.
Tokens: a=0, b=1, c=2, EOS=3.
"""
import random

A, B, C, EOS = 0, 1, 2, 3
VOCAB = 4


def rand_str(n, rng):
    return [rng.randrange(3) for _ in range(n)]


# ---- membership tests (ground truth) ------------------------------------------------------
def ends_a(w):       return len(w) > 0 and w[-1] == A                        # Sigma* a          LTL[Y]
def starts_a(w):     return len(w) > 0 and w[0] == A                         # a Sigma*          LTL[P]
def subseq_ab(w):                                                            # Sigma* a Sigma* b Sigma*   LTL[P]
    seen_a = False
    for t in w:
        if t == A: seen_a = True
        elif t == B and seen_a: return True
    return False
def contains_ab(w):  return any(w[i] == A and w[i + 1] == B for i in range(len(w) - 1))  # Sigma* ab Sigma*  LTL[P,Y]
def ab_star(w):      return len(w) % 2 == 0 and all(w[i] == (A if i % 2 == 0 else B) for i in range(len(w)))  # (ab)*  LTL[P,Y]


# ---- balanced samplers --------------------------------------------------------------------
def s_ends_a(n, y, rng):
    w = rand_str(n, rng); w[-1] = A if y else rng.choice([B, C]); return w

def s_starts_a(n, y, rng):
    w = rand_str(n, rng); w[0] = A if y else rng.choice([B, C]); return w

def s_subseq_ab(n, y, rng):
    if n < 2 and y: return None
    if y:
        w = rand_str(n, rng); i = rng.randrange(n - 1); j = rng.randrange(i + 1, n); w[i], w[j] = A, B; return w
    cut = rng.randrange(n + 1)   # no 'a' before any 'b': {b,c}* then {a,c}*
    return [rng.choice([B, C]) for _ in range(cut)] + [rng.choice([A, C]) for _ in range(n - cut)]

def s_contains_ab(n, y, rng):
    if n < 2 and y: return None
    w = rand_str(n, rng)
    if y:
        i = rng.randrange(n - 1); w[i], w[i + 1] = A, B; return w
    for i in range(n - 1):
        if w[i] == A and w[i + 1] == B: w[i + 1] = C
    return w

def s_ab_star(n, y, rng):
    if y:
        if n % 2: return None
        return [A, B] * (n // 2)
    base = [A if i % 2 == 0 else B for i in range(n)]
    if n == 0: return None
    if n % 2 == 1 and rng.random() < 0.5: return base       # odd length is never in (ab)*
    i = rng.randrange(n); base[i] = rng.choice([x for x in (A, B, C) if x != base[i]]); return base


LANGS = {
    # name: (membership, sampler, logic fragment the paper assigns it)
    "ends_with_a   (Σ*a)":      (ends_a,      s_ends_a,      "LTL[Y]"),
    "starts_with_a (aΣ*)":      (starts_a,    s_starts_a,    "LTL[P]"),
    "a..b subseq   (Σ*aΣ*bΣ*)": (subseq_ab,   s_subseq_ab,   "LTL[P]"),
    "contains_ab   (Σ*abΣ*)":   (contains_ab, s_contains_ab, "LTL[P,Y]"),
    "(ab)*":                    (ab_star,     s_ab_star,     "LTL[P,Y]"),
}


def batch(lang, lengths, size, rng):
    """Returns tokens (list of lists, EOS appended) and labels, all of the same length per call."""
    member, sampler, _ = LANGS[lang]
    xs, ys = [], []
    while len(xs) < size:
        n = rng.choice(lengths)
        y = rng.randrange(2)
        w = sampler(n, y, rng)
        if w is None: continue
        assert member(w) == bool(y), (lang, w, y)
        xs.append(w + [EOS]); ys.append(y)
    return xs, ys
