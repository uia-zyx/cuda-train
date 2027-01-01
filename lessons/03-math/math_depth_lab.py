"""Original numerical mathematics checks; CPU, Python standard library only."""
import math
import random
from fractions import Fraction


def close(a, b, tol=1e-10):
    assert math.isfinite(a) and abs(a - b) <= tol, (a, b)


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("dot shape")
    return math.fsum(x * y for x, y in zip(a, b))


def matmul(a, b):
    if not a or not b or not b[0] or any(len(row) != len(b) for row in a):
        raise ValueError("matrix shapes")
    if any(len(row) != len(b[0]) for row in b):
        raise ValueError("ragged matrix")
    return [[dot(row, col) for col in zip(*b)] for row in a]


def logsumexp(xs):
    if not xs or not all(math.isfinite(x) for x in xs):
        raise ValueError("finite nonempty input")
    m = max(xs)
    return m + math.log(math.fsum(math.exp(x - m) for x in xs))


def logsoftmax(xs):
    lse = logsumexp(xs)
    return [x - lse for x in xs]


def central_diff(f, x, h):
    if h <= 0 or x + h == x or x - h == x:
        raise ValueError("unresolvable step")
    return (f(x + h) - f(x - h)) / (2 * h)


def finite_jacobian(f, x, h=1e-5):
    """Output rows, input columns. Estimate derivatives independently."""
    y = f(x)
    columns = []
    for i, xi in enumerate(x):
        if h <= 0 or xi + h == xi or xi - h == xi:
            raise ValueError("unresolvable step")
        plus, minus = x[:], x[:]
        plus[i] += h
        minus[i] -= h
        a, b = f(plus), f(minus)
        if len(a) != len(y) or len(b) != len(y):
            raise ValueError("output shape changed")
        columns.append([(av - bv) / (2 * h) for av, bv in zip(a, b)])
    return [list(row) for row in zip(*columns)]


def broadcast_shape(a, b):
    """Positive dimensions only in this small exercise; no array allocation."""
    if any(d <= 0 for d in a + b):
        raise ValueError("positive dimensions only")
    size = max(len(a), len(b))
    aa, bb = (1,) * (size - len(a)) + a, (1,) * (size - len(b)) + b
    result = []
    for x, y in zip(aa, bb):
        if x != y and x != 1 and y != 1:
            raise ValueError("cannot broadcast")
        result.append(max(x, y))
    return tuple(result)


def exact_rank(rows):
    """Gauss elimination with exact rational arithmetic; for small integer matrices."""
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("matrix shape")
    a = [[Fraction(x) for x in row] for row in rows]
    n, m = len(a), len(a[0])
    rank = 0
    for col in range(m):
        pivot = next((r for r in range(rank, n) if a[r][col] != 0), None)
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        for r in range(rank + 1, n):
            factor = a[r][col] / a[rank][col]
            a[r] = [x - factor * y for x, y in zip(a[r], a[rank])]
        rank += 1
        if rank == n:
            break
    return rank


def projection(x, u):
    uu = dot(u, u)
    if uu == 0:
        raise ValueError("zero direction")
    coefficient = dot(x, u) / uu
    return [coefficient * v for v in u]


def normalize(x):
    norm = math.sqrt(dot(x, x))
    if norm == 0:
        raise ValueError("zero direction")
    return [v / norm for v in x]


def distribution(p):
    if not p or any(not math.isfinite(x) or x < 0 for x in p) or abs(math.fsum(p)-1) > 1e-12:
        raise ValueError("invalid probability distribution")


def expectation_variance(values, p):
    distribution(p)
    if len(values) != len(p):
        raise ValueError("distribution shape")
    mean = dot(values, p)
    variance = math.fsum(prob * (x - mean)**2 for x, prob in zip(values, p))
    return mean, variance


def sample_categorical(p, rng):
    distribution(p)
    u = rng.random()
    total = 0.
    for i, prob in enumerate(p):
        total += prob
        if u < total:
            return i
    return len(p) - 1  # protect a tiny summation-rounding gap


def entropy(p):
    distribution(p)
    return -math.fsum(x * math.log(x) for x in p if x > 0)


def cross_entropy(p, q):
    distribution(p)
    distribution(q)
    if len(p) != len(q):
        raise ValueError("probability shape")
    if any(x > 0 and y == 0 for x, y in zip(p, q)):
        return math.inf
    return -math.fsum(x * math.log(y) for x, y in zip(p, q) if x > 0)


def kl(p, q):
    distribution(p)
    distribution(q)
    if len(p) != len(q):
        raise ValueError("probability shape")
    if any(x > 0 and y == 0 for x, y in zip(p, q)):
        return math.inf
    return math.fsum(x * math.log(x / y) for x, y in zip(p, q) if x > 0)


def bernoulli_loglikelihood(data, p):
    if not data or any(x not in (0, 1) for x in data) or not 0 <= p <= 1:
        raise ValueError("invalid data")
    successes, failures = sum(data), len(data) - sum(data)
    if (successes and p == 0) or (failures and p == 1):
        return -math.inf
    return ((successes * math.log(p) if successes else 0)
            + (failures * math.log1p(-p) if failures else 0))


def gradient_descent(grad, start, lr, steps):
    x = float(start)
    for _ in range(steps):
        x -= lr * grad(x)
    return x


def main():
    exact = Fraction(1,10) + Fraction(2,10)
    assert exact == Fraction(3,10) and 0.1+0.2 != 0.3
    assert math.nextafter(1., math.inf) - 1. == math.ulp(1.) == 2**-52
    assert math.ulp(2.) == 2**-51
    print("binary rounding:", repr(.1+.2), "ULP(1), ULP(2):", math.ulp(1.), math.ulp(2.))

    vals = [1e16, 1., -1e16]
    assert (vals[0]+vals[1])+vals[2] == 0.
    assert math.fsum(vals) == 1.
    # diagonal matrix diag(1, 1e-6): A*x=b, change second component of b by 1e-6.
    old, new = [1., 0.], [1., 1.]
    rel_input = 1e-6
    rel_output = math.sqrt(dot([a-b for a,b in zip(new,old)], [a-b for a,b in zip(new,old)]))
    close(rel_output / rel_input, 1e6)
    print("cancellation ordinary/fsum:", (vals[0]+vals[1])+vals[2], math.fsum(vals),
          "conditioning amplification:", rel_output/rel_input)

    lse = logsumexp([1000., 1001.])
    close(lse, 1001.+math.log1p(math.exp(-1)))
    lp = logsoftmax([1000., 1001.])
    close(math.fsum(math.exp(x) for x in lp), 1.)
    print("LSE:", round(lse,6), "logsoftmax:", [round(x,6) for x in lp])

    # f(x,y)=[x*y,x+y], g(u,v)=u*u+v, at (2,3) => (u,v)=(6,5).
    f = lambda xy: [xy[0]*xy[1], xy[0]+xy[1]]
    g = lambda uv: [uv[0]**2+uv[1]]
    j_f = [[3.,2.],[1.,1.]]
    j_g = [[12.,1.]]
    chain = matmul(j_g,j_f)
    assert chain == [[37.,25.]]
    numerical = finite_jacobian(lambda xy:g(f(xy)), [2.,3.])
    assert max(abs(a-b) for a,b in zip(chain[0],numerical[0])) < 1e-7
    print("Jacobian chain:", chain[0], "finite difference:", numerical[0])

    hs = [.1,.01,.001,1e-6,1e-16]
    errors = []
    for h in hs:
        try:
            errors.append(abs(central_diff(lambda x:x**3, 2., h)-12.))
        except ValueError:
            errors.append(None)
    assert errors[1] < errors[0] and errors[-1] is None
    print("finite-difference errors:", errors)

    assert broadcast_shape((2,3,1),(4,)) == (2,3,4)
    assert broadcast_shape((3,1),(1,5)) == (3,5)
    try: broadcast_shape((2,3),(2,))
    except ValueError: pass
    else: raise AssertionError("invalid broadcast accepted")
    print("broadcast shapes and invalid case PASS")

    a = [[1,2,3],[2,4,6]]
    assert exact_rank(a)==1
    assert matmul([[1],[2]], [[1,2,3]]) == a
    assert exact_rank([[1,2],[2,5]])==2
    print("exact rank and low-rank reconstruction PASS")

    x,u=[3.,4.],[1.,1.]
    p=projection(x,u)
    residual=[a-b for a,b in zip(x,p)]
    assert p==[3.5,3.5]
    close(dot(residual,u),0)
    close(dot(normalize(x),normalize(x)),1)
    print("projection:", p,"residual:",residual)

    mean,var=expectation_variance([0.,2.],[.25,.75])
    close(mean,1.5);close(var,.75)
    print("expectation/variance:",mean,var)

    rng=random.Random(42)
    probs=[.2,.3,.5]
    counts=[0]*3
    for _ in range(20000):counts[sample_categorical(probs,rng)]+=1
    empirical=[c/20000 for c in counts]
    assert all(abs(a-b)<.015 for a,b in zip(empirical,probs))
    print("categorical frequencies:",empirical)

    p,q=[.8,.2],[.6,.4]
    ce,h,d=cross_entropy(p,q),entropy(p),kl(p,q)
    close(ce,h+d)
    assert not math.isclose(kl(p,q),kl(q,p)) and kl([1.,0.],[0.,1.])==math.inf
    print("H, CE, KL:",*[round(v,6) for v in (h,ce,d)])

    data=[1,1,1,0]
    best=bernoulli_loglikelihood(data,.75)
    assert best>bernoulli_loglikelihood(data,.5)
    assert bernoulli_loglikelihood([1,1],1.)==0.
    assert bernoulli_loglikelihood(data,0.)==-math.inf
    print("Bernoulli loglikelihood at .75, .5:",round(best,6),round(bernoulli_loglikelihood(data,.5),6))

    convex = gradient_descent(lambda x:2*(x-3), -4, .1, 200)
    left = gradient_descent(lambda x:4*x*(x*x-1), -.2, .05, 200)
    right = gradient_descent(lambda x:4*x*(x*x-1), .2, .05, 200)
    saddle = gradient_descent(lambda x:4*x*(x*x-1), 0., .05, 10)
    close(convex,3);close(left,-1);close(right,1);close(saddle,0)
    print("optimization final points:",convex,left,right,saddle)

    # Hessian diag(1,100): same step shrinks slow axis 0.99, kills fast axis.
    x,y=1.,1.
    for _ in range(100):x,y=x-.01*x,y-.01*100*y
    close(x,.99**100)
    close(y,0.)
    print("anisotropic quadratic after 100 steps:",round(x,6),y)
    print("All CPU mathematical checks PASS; no GPU claims.")


if __name__=="__main__":
    main()
