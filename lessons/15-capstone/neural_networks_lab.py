"""Neural networks from zero: standard-library CPU examples, no GPU performance claim.

Run: python3 lessons/15-capstone/neural_networks_lab.py
All data is original synthetic teaching data; no external models or downloads.
"""
import math
import random


def assert_close(actual, expected, tolerance=1e-8):
    if not math.isfinite(actual) or abs(actual - expected) > tolerance:
        raise AssertionError((actual, expected, tolerance))


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("dot: different lengths")
    return sum(x * y for x, y in zip(a, b))


def sigmoid(z):
    # Avoid exp(large positive) in either branch.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def softmax(logits):
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("nonempty finite logits")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def cross_entropy(logits, target):
    """Stable multiclass CE from logits, not already-normalized probabilities."""
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("nonempty finite logits")
    if target < 0 or target >= len(logits):
        raise ValueError("target index")
    m = max(logits)
    return (m - logits[target]) + math.log(sum(math.exp(x - m) for x in logits))


def matvec(matrix, x):
    return [dot(row, x) for row in matrix]


def dense(x, weights, bias):
    if len(weights) != len(bias):
        raise ValueError("bias shape")
    return [z + b for z, b in zip(matvec(weights, x), bias)]


def linear_regression():
    data = [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0), (3.0, 7.0)]
    w, b, lr = 0.0, 0.0, 0.05

    def loss(w, b):
        return sum((w * x + b - y) ** 2 for x, y in data) / len(data)

    before = loss(w, b)
    for _ in range(500):
        errors = [w * x + b - y for x, y in data]
        dw = 2 * sum(e * x for e, (x, y) in zip(errors, data)) / len(data)
        db = 2 * sum(errors) / len(data)
        w, b = w - lr * dw, b - lr * db
    after = loss(w, b)
    assert after < 1e-9 and after < before
    assert_close(w, 2.0, 2e-5)
    assert_close(b, 1.0, 2e-5)
    return before, after, w, b


def mlp_forward(params, x):
    """2 -> 2 tanh -> 1 sigmoid; flat parameters are documented below.

    params 0..3 = W1 rows, 4..5 = b1, 6..7 = W2 row, 8 = b2.
    """
    if len(params) != 9 or len(x) != 2:
        raise ValueError("MLP shape")
    w1 = [params[0:2], params[2:4]]
    b1 = params[4:6]
    w2 = params[6:8]
    b2 = params[8]
    z1 = dense(x, w1, b1)
    hidden = [math.tanh(z) for z in z1]
    z2 = dot(w2, hidden) + b2
    prediction = sigmoid(z2)
    return hidden, z2, prediction


def mlp_loss_grad(params, x, target):
    """Binary cross entropy with stable logit formula; manual backprop."""
    if target not in (0, 1):
        raise ValueError("binary label")
    hidden, z2, prediction = mlp_forward(params, x)
    loss = max(z2, 0) - z2 * target + math.log1p(math.exp(-abs(z2)))
    delta2 = prediction - target
    delta1 = [params[6 + j] * delta2 * (1 - hidden[j] ** 2) for j in range(2)]
    dw1 = [delta1[j] * x[i] for j in range(2) for i in range(2)]
    db1 = delta1
    dw2 = [delta2 * h for h in hidden]
    db2 = delta2
    return loss, dw1 + db1 + dw2 + [db2]


def finite_difference_check():
    params = [0.2, -0.3, 0.4, 0.1, 0.05, -0.1, 0.6, -0.7, 0.2]
    x, target, eps = [0.8, -0.5], 1, 1e-5
    _, analytical = mlp_loss_grad(params, x, target)
    numerical = []
    for i in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[i] += eps
        minus[i] -= eps
        lp, _ = mlp_loss_grad(plus, x, target)
        lm, _ = mlp_loss_grad(minus, x, target)
        numerical.append((lp - lm) / (2 * eps))
    error = max(abs(a - b) for a, b in zip(analytical, numerical))
    assert error < 1e-8, (analytical, numerical)
    return error


def xor_train():
    # Four Boolean combinations. XOR is 1 iff inputs differ.
    data = [([0., 0.], 0), ([0., 1.], 1), ([1., 0.], 1), ([1., 1.], 0)]
    rng = random.Random(0)
    params = [rng.uniform(-1, 1) for _ in range(9)]
    lr = 0.2

    def mean_loss(params):
        return sum(mlp_loss_grad(params, x, y)[0] for x, y in data) / len(data)

    initial = mean_loss(params)
    for _ in range(6000):
        # Full-batch GD: read all gradients at the same parameters.
        gradient = [0.] * len(params)
        for x, y in data:
            _, g = mlp_loss_grad(params, x, y)
            gradient = [old + new / len(data) for old, new in zip(gradient, g)]
        params = [p - lr * g for p, g in zip(params, gradient)]
    final = mean_loss(params)
    predictions = [mlp_forward(params, x)[2] for x, y in data]
    assert final < 0.03 and final < initial
    assert [int(p >= 0.5) for p in predictions] == [y for x, y in data]
    return initial, final, predictions, params


def tokenize_demo():
    text = "ababa"
    seq = list(text)
    counts = {}
    for pair in zip(seq, seq[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    best = min(counts, key=lambda pair: (-counts[pair], pair))
    merged = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == best:
            merged.append(seq[i] + seq[i + 1])
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    vocabulary = {"a": 0, "b": 1, "ab": 2}
    ids = [vocabulary[token] for token in merged]
    reverse = {ident: token for token, ident in vocabulary.items()}
    decoded = "".join(reverse[ident] for ident in ids)
    assert best == ("a", "b") and ids == [2, 2, 0] and decoded == text
    return best, merged, ids, decoded


def embedding_lookup(table, token_ids):
    if not table or not table[0] or any(len(row) != len(table[0]) for row in table):
        raise ValueError("embedding shape")
    if any(token < 0 or token >= len(table) for token in token_ids):
        raise ValueError("token id")
    return [table[token][:] for token in token_ids]


def causal_attention(q, k, v):
    if not q or len(q) != len(k) or len(k) != len(v):
        raise ValueError("matching nonempty q/k/v rows required")
    dim = len(q[0])
    vdim = len(v[0])
    if not dim or not vdim or any(len(row) != dim for row in q + k) or any(len(row) != vdim for row in v):
        raise ValueError("attention shape")
    out, all_weights = [], []
    for i, query in enumerate(q):
        scores = [dot(query, key) / math.sqrt(dim) for key in k[:i + 1]]
        weights = softmax(scores)
        out.append([sum(p * value[j] for p, value in zip(weights, v[:i + 1]))
                    for j in range(vdim)])
        all_weights.append(weights)
    return out, all_weights


def rmsnorm(x, gamma, eps=1e-5):
    if not x or len(x) != len(gamma) or eps <= 0:
        raise ValueError("rmsnorm shape/eps")
    denominator = math.sqrt(sum(u * u for u in x) / len(x) + eps)
    return [u / denominator * g for u, g in zip(x, gamma)]


def transformer_demo(ids):
    """A fixed tiny pre-norm causal decoder block; not trained, no KV cache."""
    table = [[1., 0.], [0., 1.], [1., 1.]]
    positions = [[0., 0.], [0.1, -0.1], [0.2, -0.2]]
    if len(ids) > len(positions) or not ids:
        raise ValueError("position capacity")
    x = [[a + b for a, b in zip(token, pos)]
         for token, pos in zip(embedding_lookup(table, ids), positions)]
    h = [rmsnorm(row, [1., 1.]) for row in x]

    # Fixed identity Q/K/V projections, followed by identity output projection.
    att, weights = causal_attention(h, h, h)
    residual = [[a + b for a, b in zip(row, value)] for row, value in zip(x, att)]
    # Fixed pointwise feed-forward layer 2 -> 3 -> 2 with ReLU.
    up = [[0.4, -0.2], [0.1, 0.3], [-0.5, 0.2]]
    down = [[0.3, -0.1, 0.5], [0.2, 0.4, -0.3]]
    block_output = []
    for row in residual:
        normalized = rmsnorm(row, [1., 1.])
        ff = [max(0., u) for u in matvec(up, normalized)]
        ff = matvec(down, ff)
        block_output.append([a + b for a, b in zip(row, ff)])
    # Output head shares the embedding matrix: logits for IDs 0,1,2.
    logits = matvec(table, rmsnorm(block_output[-1], [1., 1.]))
    probabilities = softmax(logits)
    return probabilities, weights


def tiny_rnn(sequence):
    # Scalar state: h_t = tanh(w_x*x_t + w_h*h_(t-1) + b).
    hidden = 0.0
    states = []
    for x in sequence:
        hidden = math.tanh(0.7 * x + 0.5 * hidden)
        states.append(hidden)
    return states


def lstm_cell(x, h_prev, c_prev):
    """One-dimensional illustrative LSTM with fixed coefficients."""
    f = sigmoid(0.3 * x + 0.2 * h_prev + 0.1)
    i = sigmoid(0.6 * x - 0.1 * h_prev)
    candidate = math.tanh(0.4 * x + 0.3 * h_prev)
    o = sigmoid(0.5 * x + 0.1 * h_prev)
    c = f * c_prev + i * candidate
    h = o * math.tanh(c)
    return h, c, (f, i, o)


def bigram_train():
    """Train a 3-token next-token model (lookup table, not a Transformer)."""
    sequence = [0, 1, 2] * 8 + [0]
    vocab = 3
    pairs = list(zip(sequence, sequence[1:]))
    weights = [[0.] * vocab for _ in range(vocab)]
    lr = 0.3

    def mean_loss():
        return sum(cross_entropy(weights[x], y) for x, y in pairs) / len(pairs)

    initial = mean_loss()
    for _ in range(500):
        grads = [[0.] * vocab for _ in range(vocab)]
        for x, target in pairs:
            probabilities = softmax(weights[x])
            for j in range(vocab):
                grads[x][j] += (probabilities[j] - int(j == target)) / len(pairs)
        # One full-batch update. Each row says how a current token predicts the next.
        for x in range(vocab):
            for j in range(vocab):
                weights[x][j] -= lr * grads[x][j]
    result = mean_loss()
    predictions = [max(range(vocab), key=lambda j: weights[x][j]) for x in range(vocab)]
    assert result < 0.02 and predictions == [1, 2, 0]
    return initial, result, predictions


def contrastive_pair_loss(scores, positive_index, temperature=1.):
    if temperature <= 0:
        raise ValueError("temperature")
    return cross_entropy([score / temperature for score in scores], positive_index)


def main():
    assert dot([1, 2, 3], [4, 5, 6]) == 32
    assert_close(sigmoid(0), 0.5)
    assert_close(sum(softmax([1000, 1001, 999])), 1.0)
    assert_close(cross_entropy([1000., 1000.], 0), math.log(2))
    print("Neuron, softmax, cross entropy: PASS")

    before, after, w, b = linear_regression()
    print(f"Linear regression: MSE {before:.6f} -> {after:.3e}, w={w:.8f}, b={b:.8f}")
    print(f"Manual MLP backprop gradient check: max abs error = {finite_difference_check():.3e}")
    initial, final, predictions, _ = xor_train()
    print(f"XOR MLP training: BCE {initial:.6f} -> {final:.6f}; probabilities =",
          [round(p, 6) for p in predictions])

    pair, pieces, ids, decoded = tokenize_demo()
    print("One BPE merge:", pair, "->", pieces, "->", ids, "->", decoded)
    table = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    assert embedding_lookup(table, [2, 0]) == [[0.5, 0.6], [0.1, 0.2]]
    q, k, v = [[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]], [[2., 0.], [0., 4.]]
    output, weights = causal_attention(q, k, v)
    assert output[0] == [2., 0.]  # no lookahead for first token
    assert_close(weights[1][1], sigmoid(1 / math.sqrt(2)))
    for row in weights:
        assert_close(sum(row), 1.0)
    print("Causal attention output:", [[round(x, 6) for x in row] for row in output])
    probs, weights = transformer_demo(ids)
    assert_close(sum(probs), 1.)
    assert all(len(row) == j + 1 for j, row in enumerate(weights))
    print("Fixed decoder block, untrained next-token probabilities:", [round(p, 6) for p in probs])

    states = tiny_rnn([1., 0., 1.])
    h, c = 0., 0.
    for x in [1., 0., 1.]:
        h, c, gates = lstm_cell(x, h, c)
        assert all(0 < gate < 1 for gate in gates)
    assert len(states) == 3 and abs(h) <= 1
    print("RNN states:", [round(s, 6) for s in states], "LSTM final h,c:", round(h, 6), round(c, 6))

    initial, final, predictions = bigram_train()
    print(f"Bigram next-token training: CE {initial:.6f} -> {final:.6f}; next IDs = {predictions}")
    good = contrastive_pair_loss([0.9, 0.1, -0.5], 0, 0.2)
    bad = contrastive_pair_loss([0.1, 0.9, -0.5], 0, 0.2)
    assert good < bad
    print(f"Contrastive loss: good={good:.6f}, bad={bad:.6f}")
    print("All CPU mathematical checks PASS; no GPU or real LLM training claim.")


if __name__ == "__main__":
    main()
