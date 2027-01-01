"""CPU math practice; no external dependencies, no GPU performance claim."""
def mib(elements, bytes_per_element):
    return elements * bytes_per_element / 2**20
def lower_ms(byte_count, bandwidth_gbs):
    return 1000 * byte_count / (bandwidth_gbs * 10**9)
assert mib(2**21, 4) == 8
assert abs(lower_ms(12_000_000,100)-0.12)<1e-12
assert int("1011",2)==11
print("8 MiB; ideal transfer 0.12 ms (not a benchmark)")
