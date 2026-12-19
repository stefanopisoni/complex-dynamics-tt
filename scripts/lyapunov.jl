# Lyapunov exponent of the chaotic component, from orbits started next to the
# fixed point (0,0), which is hyperbolic for all maps here except Prosen's
# nonsymmetric one (uniform starts). Usage: lyapunov.jl MAP [MAP ...]
using ComplexDynamicsTT, Random

mean(v) = sum(v) / length(v)
sem(v) = sqrt(sum(abs2, v .- mean(v)) / (length(v) - 1) / length(v))

T, orbits = 10^7, 16
open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "lyapunov.csv"), "w") do io
    println(io, "map,lambda,stderr")
    for name in ARGS
        m = parse_map(name)
        start = startswith(name, "prosen") ? rng -> (rand(rng), rand(rng)) :
                rng -> (1e-3 * rand(rng), 1e-3 * rand(rng))
        l = [stretching(m, [T]; n=1, rng=Xoshiro(i), start)[1] / T for i in 1:orbits]
        for out in (io, stdout)
            println(out, "$name,$(mean(l)),$(sem(l))")
        end
        flush(stdout)
    end
end
