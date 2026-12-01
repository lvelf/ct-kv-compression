"""CPU side of the Boolean correction-SFT pilot: parser, evaluator, exercise generator, trace verifier, curriculum.

Trees are hashable tuples with n-ary `and`/`or` (a chain of the same operator is one node, so reducing any adjacent
pair of literals in `a and b and c` is a legal step):
    ("lit", bool) | ("not", child) | ("and", (children...)) | ("or", (children...))
Precedence: not > and > or. No model, no torch.
"""
import hashlib
import json
import random
import re

FAMILIES = ("neg_scope", "precedence", "repeated_not", "grouping")
BASE_SEED = 4705
ROUNDS = 4
PER_LABEL = 8            # practice candidates per family, label and round
MIN_OPS, MAX_OPS = 3, 8
TOKEN = re.compile(r"\s*(\(|\)|True|False|not|and|or)")


class ParseError(ValueError):
    pass


def lit(b):
    return ("lit", bool(b))


def neg(x):
    return ("not", x)


def mk(op, children):
    out = []
    for c in children:
        out.extend(c[1]) if c[0] == op else out.append(c)
    return out[0] if len(out) == 1 else (op, tuple(out))


def tokenize(text):
    text = text.strip()
    tokens, pos = [], 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ParseError(f"unexpected text at {pos}: {text[pos:pos + 12]!r}")
        tokens.append(m.group(1))
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    if not tokens:
        raise ParseError("empty expression")
    return tokens


def parse(text):
    tokens = tokenize(text)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def atom():
        nonlocal pos
        t = peek()
        if t in ("True", "False"):
            pos += 1
            return lit(t == "True")
        if t == "(":
            pos += 1
            x = or_expr()
            if peek() != ")":
                raise ParseError("missing )")
            pos += 1
            return x
        raise ParseError(f"unexpected token {t!r}")

    def not_expr():
        nonlocal pos
        if peek() == "not":
            pos += 1
            return neg(not_expr())
        return atom()

    def chain(op, sub):
        nonlocal pos
        items = [sub()]
        while peek() == op:
            pos += 1
            items.append(sub())
        return mk(op, items)

    def and_expr():
        return chain("and", not_expr)

    def or_expr():
        return chain("or", and_expr)

    tree = or_expr()
    if pos != len(tokens):
        raise ParseError(f"trailing token {tokens[pos]!r}")
    return tree


def question_tree(question):
    q = question.strip()
    assert q.endswith(" is"), question
    return parse(q[:-3])


def evaluate(t):
    if t[0] == "lit":
        return t[1]
    if t[0] == "not":
        return not evaluate(t[1])
    values = [evaluate(c) for c in t[1]]
    return all(values) if t[0] == "and" else any(values)


def n_ops(t):
    if t[0] == "lit":
        return 0
    if t[0] == "not":
        return 1 + n_ops(t[1])
    return len(t[1]) - 1 + sum(n_ops(c) for c in t[1])


def render(t, rng=None, extra=0.12):
    """Token string. Required parentheses always; with rng, a few redundant ones around literals and `not` operands
    (never around an `and` under `or`, which would turn a precedence item into a grouping item)."""
    def go(x, parent):
        kind = x[0]
        if kind == "lit":
            s = str(x[1])
            return f"( {s} )" if rng and parent and rng.random() < extra else s
        if kind == "not":
            s = "not " + go(x[1], "not")
            return f"( {s} )" if (rng and parent in ("and", "or") and rng.random() < extra) else s
        s = f" {kind} ".join(go(c, kind) for c in x[1])
        return f"( {s} )" if parent == "not" or (kind == "or" and parent == "and") else s
    return go(t, None)


def key(t):
    return hashlib.sha256(json.dumps(t).encode()).hexdigest()[:16]


def successors(t):
    """Every tree reachable by reducing exactly one ready subtree (`not literal` or `literal op literal`)."""
    kind = t[0]
    out = set()
    if kind == "lit":
        return out
    if kind == "not":
        if t[1][0] == "lit":
            out.add(lit(not t[1][1]))
        out.update(neg(s) for s in successors(t[1]))
        return out
    cs = t[1]
    for i in range(len(cs) - 1):
        if cs[i][0] == "lit" and cs[i + 1][0] == "lit":
            v = (cs[i][1] and cs[i + 1][1]) if kind == "and" else (cs[i][1] or cs[i + 1][1])
            out.add(mk(kind, cs[:i] + (lit(v),) + cs[i + 2:]))
    for i, c in enumerate(cs):
        out.update(mk(kind, cs[:i] + (s,) + cs[i + 1:]) for s in successors(c))
    return out


def leftmost(t):
    kind = t[0]
    if kind == "not":
        return lit(not t[1][1]) if t[1][0] == "lit" else neg(leftmost(t[1]))
    cs = t[1]
    for i, c in enumerate(cs):
        if c[0] != "lit":
            return mk(kind, cs[:i] + (leftmost(c),) + cs[i + 1:])
        if i + 1 < len(cs) and cs[i + 1][0] == "lit":
            v = (c[1] and cs[i + 1][1]) if kind == "and" else (c[1] or cs[i + 1][1])
            return mk(kind, cs[:i] + (lit(v),) + cs[i + 2:])
    raise AssertionError("no ready subtree")


def canonical_steps(t):
    steps = []
    while t[0] != "lit":
        t = leftmost(t)
        steps.append(t)
    return steps


def serialize(steps):
    return " => ".join(render(s) for s in steps)


# ---- registered error families: the mistaken reading of one site ----

def _local(t, fam):
    kind = t[0]
    if fam == "neg_scope" and kind == "not" and t[1][0] in ("and", "or"):        # not (a op b) read as (not a) op b
        op, cs = t[1]
        yield mk(op, (neg(cs[0]),) + cs[1:])
    elif fam == "repeated_not" and kind == "not" and t[1][0] == "not":            # one `not` dropped
        yield t[1]
    elif fam == "precedence" and kind == "or":                                    # a or b and c read left to right
        cs = t[1]
        for i in range(1, len(cs)):
            if cs[i][0] == "and":
                xs = cs[i][1]
                left = mk("or", cs[:i] + (xs[0],))
                yield mk("or", (mk("and", (left,) + xs[1:]),) + cs[i + 1:])
    elif fam == "grouping" and kind == "and":                                     # (a or b) and c with the group ignored
        cs = t[1]
        for i in range(len(cs)):
            if cs[i][0] == "or":
                ys = cs[i][1]
                first = mk("and", cs[:i] + (ys[0],))
                last = mk("and", (ys[-1],) + cs[i + 1:])
                yield mk("or", (first,) + ys[1:-1] + (last,))


def mistakes(t, fam):
    """Whole trees obtained by applying the family's mistaken reading at one site anywhere in t."""
    kind = t[0]
    if kind == "lit":
        return
    yield from _local(t, fam)
    if kind == "not":
        for m in mistakes(t[1], fam):
            yield neg(m)
    else:
        cs = t[1]
        for i, c in enumerate(cs):
            for m in mistakes(c, fam):
                yield mk(kind, cs[:i] + (m,) + cs[i + 1:])


def attributable(fam, prev, got):
    """The illegal transition prev -> got is the family's mistaken rewrite, or one reduction applied to it."""
    for m in set(mistakes(prev, fam)):
        if got == m or got in successors(m):
            return True
    return False


# ---- trace verification ----

def verify(tree, text, family=None):
    """status: valid | illegal | truncated | format. `steps` are the accepted remaining expressions (restated
    fields are skipped). For an illegal transition, `attributed` says whether it is the item's registered error."""
    fields = [f.strip() for f in text.strip().split("=>")]
    cur, steps, restated = tree, [], 0
    for j, f in enumerate(fields):
        try:
            t = parse(f)
        except ParseError as e:
            return dict(status="format", field=j, detail=str(e), n_legal=len(steps), attributed=False)
        if t == cur:
            restated += 1
            continue
        if t in successors(cur):
            cur = t
            steps.append(t)
            continue
        return dict(status="illegal", field=j, prev=render(cur), got=render(t), n_legal=len(steps),
                    attributed=bool(family) and attributable(family, cur, t),
                    final_literal_correct=(parse(fields[-1]) == lit(evaluate(tree))) if _parses(fields[-1]) else False)
    if cur[0] != "lit":
        return dict(status="truncated", n_legal=len(steps), attributed=False)
    return dict(status="valid", n_legal=len(steps), restated=restated, steps=serialize(steps), attributed=False)


def _parses(f):
    try:
        parse(f)
        return True
    except ParseError:
        return False


# ---- generator ----

def stable_rng(*parts):
    return random.Random(int(hashlib.sha256(json.dumps([BASE_SEED, *parts]).encode()).hexdigest()[:16], 16))


def _leaf(rng):
    x = lit(rng.random() < 0.5)
    return neg(x) if rng.random() < 0.25 else x


def _small(rng):
    r = rng.random()
    if r < 0.6:
        return _leaf(rng)
    return mk(rng.choice(("and", "or")), (_leaf(rng), _leaf(rng)))


def _core(fam, rng):
    a, b, c = _leaf(rng), _leaf(rng), _leaf(rng)
    if fam == "neg_scope":
        return neg(mk(rng.choice(("and", "or")), (a, b)))
    if fam == "precedence":
        return mk("or", (a, mk("and", (b, c))))
    if fam == "repeated_not":
        return neg(neg(lit(rng.random() < 0.5) if rng.random() < 0.6 else mk(rng.choice(("and", "or")), (a, b))))
    group = mk("or", (lit(rng.random() < 0.5), b))
    return mk("and", (group, c) if rng.random() < 0.5 else (c, group))


def _wrap(t, rng):
    r = rng.random()
    if r < 0.12:
        return neg(t)
    x = _small(rng)
    op = rng.choice(("and", "or"))
    return mk(op, (t, x) if rng.random() < 0.5 else (x, t))


def draw(fam, rng):
    """A tree with 3-8 operators containing exactly one site of the family, or None."""
    target = rng.randint(MIN_OPS, MAX_OPS)
    t = _core(fam, rng)
    while n_ops(t) < target:
        t = _wrap(t, rng)
    if not MIN_OPS <= n_ops(t) <= MAX_OPS:
        return None
    ms = set(mistakes(t, fam))
    return (t, ms.pop()) if len(ms) == 1 else None


def benchmark_exclusions(questions):
    texts = {" ".join(tokenize(q.strip()[:-3])) for q in questions}
    trees = {question_tree(q) for q in questions}
    return texts, trees


def build_pools(seed, questions):
    """Disjoint diagnostic and practice pools for one demo seed, shared by arms A/B/C."""
    ex_text, ex_tree = benchmark_exclusions(questions)
    seen = set()
    rounds = []

    def item(purpose, r, fam, need_label, need_diff, rng, k):
        for _ in range(100000):
            d = draw(fam, rng)
            if d is None:
                continue
            t, m = d
            gold = evaluate(t)
            if need_label is not None and gold != need_label:
                continue
            if need_diff and evaluate(m) == gold:
                continue
            text = render(t, rng)
            assert parse(text) == t
            if t in seen or t in ex_tree or " ".join(tokenize(text)) in ex_text:
                continue
            seen.add(t)
            return dict(id=f"s{seed}-r{r}-{purpose}-{fam}-{'x' if need_label is None else 'TF'[not need_label]}{k}",
                        seed=seed, round=r, purpose=purpose, family=fam, expression=text, question=text + " is",
                        gold=str(gold), ast_sha=key(t), n_ops=n_ops(t), mistaken=render(m), mistaken_value=str(evaluate(m)),
                        canonical=serialize(canonical_steps(t)))
        raise RuntimeError(f"could not fill {purpose} {fam} {need_label}")

    for r in range(ROUNDS):
        rng = stable_rng(seed, "diagnostic", r)
        diag = [item("diag", r, fam, None, False, rng, 0) for fam in FAMILIES]
        rng = stable_rng(seed, "practice", r)
        practice = {fam: {str(label): [item("prac", r, fam, label, True, rng, k) for k in range(PER_LABEL)]
                          for label in (True, False)} for fam in FAMILIES}
        order = list(FAMILIES)
        stable_rng(seed, "family_order", r).shuffle(order)
        rounds.append(dict(round=r, diagnostic=diag, practice=practice, family_order=order))
    return rounds


def select_practice(pool_round, counts, adaptive):
    """Eight practice items. Random curriculum: first True and first False of every family in stored order.
    Adaptive: three True + three False from the family with most attributable errors, one pair from another family."""
    prac = pool_round["practice"]
    base = [prac[f][label][0] for f in FAMILIES for label in ("True", "False")]
    if not adaptive:
        return base, dict(rule="random", family=None)
    if not counts or max(counts.values()) == 0:
        return base, dict(rule="fallback_random", reason="no attributable diagnostic error", family=None)
    top = max(FAMILIES, key=lambda f: (counts.get(f, 0), -FAMILIES.index(f)))
    other = next(f for f in pool_round["family_order"] if f != top)
    items = [prac[top][label][k] for k in range(3) for label in ("True", "False")]
    items += [prac[other][label][0] for label in ("True", "False")]
    return items, dict(rule="targeted", family=top, other_family=other)


# ---- CPU tests ----

def self_test(pools_by_seed=None):
    P = parse
    checks = {}
    t = P("not ( False and True )")
    checks["valid_trace"] = verify(t, "not False => True")["status"] == "valid"
    bad = verify(t, "( not False ) and True => True and True => True", "neg_scope")
    checks["scope_change_rejected_despite_correct_endpoint"] = bad["status"] == "illegal" and bad["field"] == 0 and bad["attributed"]
    t = P("not ( False and False )")
    checks["scope_item_values"] = evaluate(t) is True and evaluate(next(mistakes(t, "neg_scope"))) is False
    t = P("True or False and False")
    checks["precedence_valid"] = verify(t, "True or False => True")["status"] == "valid"
    v = verify(t, "True and False => False", "precedence")
    checks["precedence_error_attributed"] = v["status"] == "illegal" and v["attributed"]
    checks["precedence_parse"] = t == ("or", (lit(True), ("and", (lit(False), lit(False))))) and P("( True or False ) and False") != t
    t = P("not not True")
    checks["double_negation_valid"] = verify(t, "not False => True")["status"] == "valid"
    checks["double_negation_dropped"] = all(verify(t, s, "repeated_not")["attributed"] for s in ("not True => False", "False"))
    checks["skipped_step_not_attributed"] = verify(P("not not True and True"), "True", "repeated_not") == dict(
        verify(P("not not True and True"), "True", "repeated_not"), status="illegal", attributed=False)
    t = P("( not True ) and ( not False )")
    checks["two_legal_orders"] = all(verify(t, s)["status"] == "valid" for s in
                                     ("False and not False => False and True => False", "not True and True => False and True => False"))
    t = P("( True or False ) and False")
    v = verify(t, "True or False => True", "grouping")
    checks["grouping_error_attributed"] = v["status"] == "illegal" and v["attributed"]
    t = P("not ( False and True )")
    checks["incorrect_endpoint"] = verify(t, "not False => False")["status"] == "illegal"
    checks["truncated"] = verify(t, "not False")["status"] == "truncated"
    checks["bare_answer_fails"] = verify(t, "True")["status"] == "illegal"
    checks["format_failure_separate"] = verify(t, "the answer is True")["status"] == "format"
    checks["unclassifiable_abstains"] = verify(t, "False and True => False", "neg_scope")["attributed"] is False
    checks["redundant_parentheses_and_spacing"] = verify(t, "not  (False) =>( True )")["status"] == "valid"
    checks["restated_input_accepted"] = verify(t, "not ( False and True ) => not False => True")["status"] == "valid"
    checks["chain_any_adjacent_pair"] = verify(P("True and False and True"), "True and False => False")["status"] == "valid"
    # evaluator against Python's own parser on a truth table and random trees
    rng = random.Random(0)
    ok = True
    for a in (True, False):
        for b in (True, False):
            for c in (True, False):
                for tpl in ("{} and {} or {}", "{} or {} and {}", "not {} and {}  or {}", "not ( {} or {} ) and {}", "not not {} or {} and not {}"):
                    s = tpl.format(a, b, c)
                    ok &= evaluate(P(s)) == eval(s)
    for _ in range(2000):
        d = draw(rng.choice(FAMILIES), rng)
        if d:
            s = render(d[0], rng)
            ok &= evaluate(P(s)) == eval(s) and P(s) == d[0] and P(render(d[0])) == d[0]
    checks["evaluator_matches_python"] = bool(ok)
    # curriculum
    if pools_by_seed:
        ok_canon = ok_quota = ok_diff = ok_unique = True
        for seed, rounds in pools_by_seed.items():
            keys = []
            for r in rounds:
                for it in r["diagnostic"]:
                    keys.append(it["ast_sha"])
                    ok_canon &= verify(P(it["expression"]), it["canonical"])["status"] == "valid"
                for fam in FAMILIES:
                    for label in ("True", "False"):
                        items = r["practice"][fam][label]
                        ok_quota &= len(items) == PER_LABEL and all(i["gold"] == label for i in items)
                        for it in items:
                            keys.append(it["ast_sha"])
                            ok_diff &= it["mistaken_value"] != it["gold"]
                            ok_canon &= verify(P(it["expression"]), it["canonical"])["status"] == "valid"
                            ok_canon &= evaluate(P(it["expression"])) == (it["gold"] == "True")
            ok_unique &= len(keys) == len(set(keys))
        checks.update(canonical_traces_verify=bool(ok_canon), practice_quota=bool(ok_quota),
                      practice_mistake_changes_answer=bool(ok_diff), unique_ast_within_seed=bool(ok_unique))
        r0 = next(iter(pools_by_seed.values()))[0]
        a, _ = select_practice(r0, None, False)
        zero, info0 = select_practice(r0, {f: 0 for f in FAMILIES}, True)
        inj, info1 = select_practice(r0, {"neg_scope": 0, "precedence": 1, "repeated_not": 0, "grouping": 0}, True)
        checks["random_quota_balance"] = [i["gold"] for i in a] == ["True", "False"] * 4 and len({i["id"] for i in a}) == 8
        checks["C_zero_error_fallback_equals_AB"] = [i["id"] for i in zero] == [i["id"] for i in a] and info0["rule"] == "fallback_random"
        checks["C_injected_error_targets_family"] = (info1["family"] == "precedence" and sum(i["family"] == "precedence" for i in inj) == 6
                                                     and sum(i["gold"] == "True" for i in inj) == 4 and len({i["id"] for i in inj}) == 8)
    return checks


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=1))
