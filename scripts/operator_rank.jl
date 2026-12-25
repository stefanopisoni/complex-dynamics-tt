# Operator Schmidt spectra of the one-step transfer operator, per scale cut.
# Usage: operator_rank.jl RS MAPS      e.g. operator_rank.jl 4,5,6 std:0.5,std:5,cat
# For each map: kick and full step, smooth and grid-rounded; the drift once per R.
# Writes oprank.csv: op, map, R, cut, entropy (nats), rank at relative error eps.
using ComplexDynamicsTT

const EPS = (1e-2, 1e-4, 1e-8)
Rs = parse.(Int, split(ARGS[1], ','))
maps = split(ARGS[2], ',')

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "oprank.csv"), "w") do io
    println(io, "op,map,R,cut,S," * join(("rank$e" for e in EPS), ','))
    function record(op, name, R, M)
        sec = @elapsed cuts = operator_cut_spectra(M)
        for (l, w) in enumerate(cuts)
            println(io, join((op, name, R, l, schmidt_entropy(w), eps_rank.(Ref(w), EPS)...), ','))
        end
        flush(io)
        println("$op $name R=$R max rank(1e-8)=$(maximum(eps_rank.(cuts, 1e-8))) ",
                "rank(1e-2)=$(maximum(eps_rank.(cuts, 1e-2))) $(round(sec; digits=1))s")
        flush(stdout)
    end
    for R in Rs
        record("drift", "-", R, drift_operator(R))
        for name in maps, rounded in (false, true)
            m = parse_map(name)
            tag = rounded ? "_rounded" : ""
            record("kick" * tag, name, R, kick_operator(m, R; rounded))
            record("step" * tag, name, R, step_operator(m, R; rounded))
            GC.gc()
        end
    end
end
