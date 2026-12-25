# Bit-cut entanglement of the quantum standard map's state, exact evolution.
# Usage: quantum_entanglement.jl KS NS T [Q0 P0]
# Start: coherent state at (Q0, P0) (default 0.3, 0.2). Writes
#   qent.csv:   K, n, t, S_mid, S_max, r2, r4 (max rank over cuts at relative
#               L2 error 1e-2, 1e-4), page = ln 2^(n/2) - 1/2 (random state)
#   phases.csv: QTT ranks of the kick phase vector (in q) and the free phase
#               vector (in p), at 1e-2 / 1e-4 / 1e-8, for the MPO cost
using ComplexDynamicsTT, ITensors, ITensorMPS

Ks = parse.(Float64, split(ARGS[1], ','))
ns = parse.(Int, split(ARGS[2], ','))
T = parse(Int, ARGS[3])
q0, p0 = length(ARGS) > 4 ? parse.(Float64, ARGS[4:5]) : (0.3, 0.2)
dir = mkpath(get(ENV, "RUN_DIR", "results"))
maxrank(sp, e) = maximum(eps_rank(w, e) for w in sp)

open(joinpath(dir, "phases.csv"), "w") do io
    println(io, "K,n,vector,r2,r4,r8")
    for K in Ks, n in ns
        U, s = QuantumStandardMap(K, n), state_sites(n)
        for (name, v) in (("kick", U.kick), ("free", U.free))
            sp = state_cut_spectra(v ./ sqrt(2^n), s)
            println(io, join((K, n, name, maxrank(sp, 1e-2), maxrank(sp, 1e-4), maxrank(sp, 1e-8)), ','))
        end
    end
end
open(joinpath(dir, "qent.csv"), "w") do io
    println(io, "K,n,t,S_mid,S_max,r2,r4,page")
    for K in Ks, n in ns
        U, s, t0 = QuantumStandardMap(K, n), state_sites(n), time()
        psi = coherent_state(n, q0, p0)
        page = (n ÷ 2) * log(2) - 0.5
        for t in 0:T
            t > 0 && (psi = U(psi))
            sp = state_cut_spectra(psi, s)
            S = schmidt_entropy.(sp)
            println(io, join((K, n, t, S[n÷2], maximum(S), maxrank(sp, 1e-2), maxrank(sp, 1e-4), page), ','))
        end
        flush(io)
        println("K=$K n=$n done in $(round(time() - t0; digits=1)) s"); flush(stdout)
    end
end
