# QTT ranks of the Husimi function of the evolved state, on the N x N grid of
# coherent-state centres, fused (q, p) bits as for the classical densities
# (R = n). Reference: Husimi of a random state.
# Usage: quantum_husimi.jl KS NS TIMES   -> qhusimi.csv
using ComplexDynamicsTT, ITensors, ITensorMPS, Random

Ks = parse.(Float64, split(ARGS[1], ','))
ns = parse.(Int, split(ARGS[2], ','))
times = parse.(Int, split(ARGS[3], ','))
maxrank(sp, e) = maximum(eps_rank(w, e) for w in sp)
open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "qhusimi.csv"), "w") do io
    println(io, "K,n,t,S_mid,r2,r4")
    function row(K, n, t, psi)
        Q = husimi(psi)
        Q .-= sum(Q) / length(Q)           # mean-free, as the classical densities
        sp = scale_cut_spectra(Q, phase_space_sites(n))
        println(io, join((K, n, t, schmidt_entropy(sp[n÷2]), maxrank(sp, 1e-2), maxrank(sp, 1e-4)), ','))
        flush(io)
    end
    for n in ns
        psi = randn(MersenneTwister(n), ComplexF64, 2^n)
        row(-1.0, n, -1, psi ./ sqrt(sum(abs2, psi)))   # K = -1, t = -1: random state
        for K in Ks
            U, psi = QuantumStandardMap(K, n), coherent_state(n, 0.3, 0.2)
            for t in 0:maximum(times)
                t > 0 && (psi = U(psi))
                t in times && row(K, n, t, psi)
            end
            println("K=$K n=$n done"); flush(stdout)
        end
    end
end
