# Truncation-independent measures of chaos in the standard map, against K.
# Usage: chaotic_fraction.jl KS      (comma list). Writes chaos.csv with
#   frac_T, frac_2T, frac_strict: share of random points whose finite-time
#     exponent at T, 2T exceeds 5 ln(T)/T (or 10 ln(T)/T); regular orbits give ln(T)/T
#   sea: share of a 512^2 grid visited by one long orbit from the fixed point (0,0)
using ComplexDynamicsTT, Random

const T, N, LONG, G = 10_000, 20_000, 200_000_000, 512

function sea(m)
    seen = falses(G, G)
    x, p = 1e-4, 1e-4
    for _ in 1:LONG
        x, p = ComplexDynamicsTT.step(m, x, p)
        seen[1+min(floor(Int, G * x), G - 1), 1+min(floor(Int, G * p), G - 1)] = true
    end
    return count(seen) / G^2
end

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "chaos.csv"), "w") do io
    println(io, "K,frac_T,frac_2T,frac_strict,sea")
    for K in parse.(Float64, split(ARGS[1], ','))
        m, rng = standard_map(K), Xoshiro(1)
        s = [stretching(m, [T, 2T]; n=1, rng) for _ in 1:N]
        share(i, t, c) = count(v -> v[i] > c * log(t), s) / N
        row = (K, share(1, T, 5), share(2, 2T, 5), share(2, 2T, 10), sea(m))
        println(io, join(row, ',')); flush(io)
        println(row); flush(stdout)
    end
end
