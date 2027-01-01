"""CPU math practice; no external dependencies, no GPU performance claim."""
def pipeline(stages,batches):
    return sum(stages)+(batches-1)*max(stages)
assert pipeline([3,5,2],4)==25
assert pipeline([4,7,3],5)==42
assert sum([3,5,2])*4==40
print("Ideal pipeline 40 -> 25 ms; arithmetic only, measure on GPU.")
