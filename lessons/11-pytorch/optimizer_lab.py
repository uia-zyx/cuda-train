"""CPU reference: a known quadratic, no dependencies."""
from math import sqrt, cos, pi

def schedule(step, total, warmup, peak=0.03, floor=0.003):
    if not 0 <= step < total or not 1 <= warmup < total:
        raise ValueError("invalid step or warmup")
    if step < warmup:
        return peak * (step + 1) / warmup
    return floor + (peak - floor) * (1 + cos(pi*(step-warmup)/max(1,total-1-warmup)))/2

def optimize(name, steps=800):
    """Minimise (w-3)^2/2; optimum exactly 3."""
    w, m, v = 0.0, 0.0, 0.0
    history = []
    for t in range(1, steps+1):
        g = w - 3
        lr = schedule(t-1, steps, 10)
        if name == "sgd":
            update = g
        elif name == "momentum":
            m = .9*m + g
            update = m
        elif name == "rmsprop":
            v = .99*v + .01*g*g
            update = g/(sqrt(v)+1e-8)
        elif name in ("adam", "adamw"):
            m = .9*m + .1*g
            v = .999*v + .001*g*g
            update = (m/(1-.9**t))/(sqrt(v/(1-.999**t))+1e-8)
        else:
            raise ValueError(name)
        if name == "adamw":
            w *= 1-lr*.001
        w -= lr*update
        history.append((w-3)**2/2)
    return w, history

if __name__ == "__main__":
    assert abs(schedule(9,100,10)-.03) < 1e-9
    assert abs(schedule(99,100,10)-.003) < 1e-9
    for name in ("sgd","momentum","rmsprop","adam","adamw"):
        w, losses = optimize(name)
        print(f"{name:9s} final w={w:.6f}, loss={losses[-1]:.6g}")
        assert abs(w-3) < .02 and losses[-1] < losses[0]
