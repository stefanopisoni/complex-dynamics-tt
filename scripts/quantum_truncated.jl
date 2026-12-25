# Truncated MPS evolution of the quantum standard map: exact Floquet step on
# the dense state, then truncation to bond dimension chi, every kick (the best
# chi-truncation; no MPO error). Usage: quantum_truncated.jl KS NS T CHIS
# Writes qtrunc.csv: K, n, chi, t, fidelity |<psi_chi|psi>|^2 (psi_chi
# renormalised), kept = norm^2 kept by the last truncation, S_mid.
using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra

Ks = parse.(Float64, split(ARGS[1], ','))
ns = parse.(Int, split(ARGS[2], ','))
T = parse(Int, ARGS[3])
chis = parse.(Int, split(ARGS[4], ','))
open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "qtrunc.csv"), "w") do io
    println(io, "K,n,chi,t,fidelity,kept,S_mid")
    for K in Ks, n in ns
        U, s, t0 = QuantumStandardMap(K, n), state_sites(n), time()
        exact = coherent_state(n, 0.3, 0.2)
        phis = Dict(chi => copy(exact) for chi in chis)
        for t in 1:T
            exact = U(exact)
            for chi in chis
                v = U(phis[chi])
                mps = state_mps(v, s; maxdim=chi)
                w = state_vector(mps)
                kept = sum(abs2, w) / sum(abs2, v)
                w ./= norm(w)
                phis[chi] = w
                S = schmidt_entropy(only(state_cut_spectra(w, s; cuts=n÷2:n÷2)))
                println(io, join((K, n, chi, t, abs2(dot(w, exact)), kept, S), ','))
            end
        end
        flush(io)
        println("K=$K n=$n done in $(round(time() - t0; digits=1)) s"); flush(stdout)
    end
end
