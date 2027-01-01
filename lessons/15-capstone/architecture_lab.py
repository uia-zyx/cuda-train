"""Original CPU mathematics for LLM architectures. Standard library only.
This is not a GPU benchmark, production Mamba, MLA, flash-attention, or LLM implementation.
"""
import math


def close(a, b, tol=1e-10):
    assert math.isfinite(a) and abs(a - b) <= tol, (a, b)


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("dot dimensions")
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    if not xs or not all(math.isfinite(x) for x in xs):
        raise ValueError("finite nonempty scores")
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    return [v / sum(e) for v in e]


def attention_one(q, keys, values):
    if not q or not keys or len(keys) != len(values) or not values[0]:
        raise ValueError("attention shape")
    if any(len(v) != len(values[0]) for v in values):
        raise ValueError("value shape")
    p = softmax([dot(q, k) / math.sqrt(len(q)) for k in keys])
    return [sum(w * v[j] for w, v in zip(p, values)) for j in range(len(values[0]))]


def grouped_attention(queries, key_groups, value_groups):
    """One decode position; each KV group stores a sequence of K and V vectors."""
    hq, hkv = len(queries), len(key_groups)
    if not hq or not hkv or hq % hkv or len(value_groups) != hkv:
        raise ValueError("group shape")
    group_size = hq // hkv
    return [attention_one(q, key_groups[h // group_size], value_groups[h // group_size])
            for h, q in enumerate(queries)]


def explicit_repeated_attention(queries, key_groups, value_groups):
    """Separate reference: expand K/V to query heads, then perform each attention."""
    repeat = len(queries) // len(key_groups)
    if repeat * len(key_groups) != len(queries):
        raise ValueError("group shape")
    keys = [group for group in key_groups for _ in range(repeat)]
    values = [group for group in value_groups for _ in range(repeat)]
    return [attention_one(q, k, v) for q, k, v in zip(queries, keys, values)]


def kv_bytes(layers, batch, tokens, kv_heads, key_dim, value_dim, elem_bytes):
    dims = layers, batch, tokens, kv_heads, key_dim, value_dim, elem_bytes
    if any(not isinstance(d, int) or d <= 0 for d in dims):
        raise ValueError("positive dimensions")
    return layers * batch * tokens * kv_heads * (key_dim + value_dim) * elem_bytes


def mla_bytes(layers, batch, tokens, latent_dim, rope_dim, elem_bytes):
    dims = layers, batch, tokens, latent_dim, rope_dim, elem_bytes
    if any(not isinstance(d, int) or d <= 0 for d in dims):
        raise ValueError("positive dimensions")
    return layers * batch * tokens * (latent_dim + rope_dim) * elem_bytes


def rope(x, pos, theta0=10000.):
    """Adjacent-pair convention. Real checkpoints may use a different pairing."""
    if not x or len(x) % 2 or theta0 <= 0:
        raise ValueError("even dimension and positive base")
    out = []
    for i in range(0, len(x), 2):
        angle = pos / theta0 ** (i / len(x))
        a, b = x[i], x[i + 1]
        out.extend([a * math.cos(angle) - b * math.sin(angle),
                    a * math.sin(angle) + b * math.cos(angle)])
    return out


def alibi_scores(scores, positions, query_pos, slope):
    if len(scores) != len(positions) or slope < 0:
        raise ValueError("ALiBi shape")
    if any(p > query_pos for p in positions):
        raise ValueError("pass only causal positions")
    return [s - slope * (query_pos - p) for s, p in zip(scores, positions)]


def silu(x):
    if x >= 0:
        return x / (1 + math.exp(-x))
    e = math.exp(x)
    return x * e / (1 + e)


def swiglu(x, gate_rows, up_rows, down_rows):
    if len(gate_rows) != len(up_rows):
        raise ValueError("inner shape")
    gate = [silu(dot(row, x)) for row in gate_rows]
    up = [dot(row, x) for row in up_rows]
    gated = [a * b for a, b in zip(gate, up)]
    return [dot(row, gated) for row in down_rows]


def route_topk(logits, k):
    """Illustrative softmax-selected top-k with renormalization and stable tie-break."""
    if not 1 <= k <= len(logits):
        raise ValueError("k")
    p = softmax(logits)
    indices = sorted(range(len(p)), key=lambda i: (-p[i], i))[:k]
    mass = sum(p[i] for i in indices)
    return [(i, p[i] / mass) for i in indices]


def switch_balance(prob_rows):
    """Unweighted Switch-style top-1 auxiliary loss E*sum(f_i * P_i)."""
    if not prob_rows or not prob_rows[0]:
        raise ValueError("empty")
    e, t = len(prob_rows[0]), len(prob_rows)
    if any(len(row) != e or any(x < 0 for x in row) or abs(sum(row) - 1) > 1e-10
           for row in prob_rows):
        raise ValueError("probabilities")
    count = [0] * e
    for row in prob_rows:
        winner = max(range(e), key=lambda i: (row[i], -i))
        count[winner] += 1
    f = [c / t for c in count]
    p = [sum(row[i] for row in prob_rows) / t for i in range(e)]
    return e * dot(f, p), count


def recurrence(a, b, xs, c=1., h0=0.):
    """Scalar discrete SSM with possibly input-dependent coefficients; educational."""
    if len(a) != len(b) or len(b) != len(xs):
        raise ValueError("sequence shape")
    h = h0
    out = []
    for at, bt, xt in zip(a, b, xs):
        h = at * h + bt * xt
        out.append(c * h)
    return out


def compose(left, right):
    """An affine update (a,b) maps h->a*h+b. Apply left then right."""
    a, b = left
    c, d = right
    return c * a, c * b + d


def mtp_targets(ids, depth):
    if depth < 1:
        raise ValueError("positive depth")
    return [[ids[t + j] if t + j < len(ids) else None for j in range(1, depth + 1)]
            for t in range(len(ids))]


def online_attention(scores, values):
    if not scores or len(scores) != len(values) or not values[0]:
        raise ValueError("attention shape")
    if not all(math.isfinite(s) for s in scores) or any(len(v) != len(values[0]) for v in values):
        raise ValueError("shape/scores")
    m, l = -math.inf, 0.
    acc = [0.] * len(values[0])
    for s, v in zip(scores, values):
        new_m = max(m, s)
        old, p = math.exp(m - new_m), math.exp(s - new_m)
        l = l * old + p
        acc = [a * old + p * x for a, x in zip(acc, v)]
        m = new_m
    return [a / l for a in acc]


def main():
    q = [[1., 0.], [0., 1.], [1., 1.], [-1., 1.]]
    k = [[[1., 0.], [0., 1.]], [[0., 1.], [1., 1.]]]
    v = [[[2., 0.], [0., 4.]], [[1., 1.], [3., 1.]]]
    gqa = grouped_attention(q, k, v)
    assert gqa == explicit_repeated_attention(q, k, v)
    mqa = grouped_attention(q, k[:1], v[:1])
    assert mqa == explicit_repeated_attention(q, k[:1], v[:1])
    print("GQA 4 query heads / 2 KV heads: grouped output equals repeated reference")
    print("MQA 4 query heads / 1 KV head: grouped output equals repeated reference")
    for h, expected in [(32, 2 * 2**30), (8, 512 * 2**20), (1, 64 * 2**20)]:
        actual = kv_bytes(32, 1, 4096, h, 128, 128, 2)
        assert actual == expected
        print(f"KV heads={h}: {actual // 2**20} MiB")
    assert mla_bytes(32, 1, 4096, 512, 64, 2) == 144 * 2**20
    print("MLA illustrative latent 512 + RoPE 64: 144 MiB")

    a, b = [1., 2., 3., 4.], [-1., 5., 2., 1.]
    close(dot(rope(a, 2), rope(b, 5)), dot(rope(a, 0), rope(b, 3)))
    close(dot(rope(a, 8), rope(a, 8)), dot(a, a))
    print("RoPE: relative dot-product and norm invariance PASS")
    biased = alibi_scores([0., 0., 0.], [0, 1, 2], 2, .5)
    assert biased == [-1., -.5, 0.]
    print("ALiBi weights:", [round(x, 6) for x in softmax(biased)])

    y = swiglu([1., 2.], [[1., 0.], [0., -1.]], [[0., 1.], [1., 0.]], [[1., 1.]])
    close(y[0], 2 * silu(1.) + silu(-2.))
    print("SwiGLU output:", round(y[0], 6))

    route = route_topk([2., 1., 0.], 2)
    assert [i for i, p in route] == [0, 1]
    close(sum(p for i, p in route), 1.)
    print("Top-2 routed weights:", [(i, round(p, 6)) for i, p in route])
    balanced, counts = switch_balance([[.8, .2], [.2, .8]])
    collapsed, counts2 = switch_balance([[.9, .1], [.9, .1]])
    close(balanced, 1.)
    close(collapsed, 1.8)
    print("Switch balance loss:", balanced, collapsed, "counts:", counts, counts2)

    states = recurrence([.5, .5, .5], [1., 1., 1.], [2., 0., 4.])
    assert states == [2., 1., 4.5]
    selective = recurrence([.5, .1, .9], [1., 1., 1.], [2., 0., 4.])
    close(selective[-1], 4.18)
    a, b, c = (.5, 2.), (.1, 0.), (.9, 4.)
    p, q = compose(compose(a, b), c), compose(a, compose(b, c))
    for u, v in zip(p, q):
        close(u, v)
    close(p[1], selective[-1])
    print("Scalar SSM recurrent vs scan composition:", states, selective, "PASS")

    targets = mtp_targets([8, 3, 5, 2], 2)
    assert targets == [[3, 5], [5, 2], [2, None], [None, None]]
    print("MTP targets:", targets)

    scores, values = [1000., 1002., 999.], [[1., 2.], [3., -2.], [.5, 6.]]
    p = softmax(scores)
    ref = [sum(w*v[j] for w,v in zip(p,values)) for j in range(2)]
    actual = online_attention(scores, values)
    for a,b in zip(actual,ref):
        close(a,b)
    print("Online accumulation equals materialized softmax:", [round(x,6) for x in actual])
    print("All CPU checks PASS. No GPU or LLM performance claims.")


if __name__ == "__main__":
    main()
