# Entropy against K for exact densities and for their QTTs cut to bond dimension
# chi. Usage: kscan.jl RHO0 RS TIMES CHIS KS   (comma lists; RHO0 is cos or box)
# Writes kscan.csv; chi = 0 marks the exact density, for which only the middle
# cut is computed. `kept` is the squared norm kept by the truncation, so the
# relative L2 error is sqrt(1 - kept).
using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra

ints(s) = parse.(Int, split(s, ','))
rho0 = Dict("cos" => cosine_density, "box" => box_density)[ARGS[1]]
Rs, times, chis = ints.(ARGS[2:4])
Ks = parse.(Float64, split(ARGS[5], ','))

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "kscan.csv"), "w") do io
    println(io, "rho0,R,K,t,chi,S_mid,S_max,kept")
    for R in Rs, K in Ks
        sites, mid = phase_space_sites(R), R ÷ 2
        xs, ps = grid_points(R)
        done = 0
        for t in sort(times)
            for _ in done+1:t
                pullback!(standard_map(K), xs, ps)
            end
            done = t
            rho = rho0.(xs, ps)
            S = schmidt_entropy(only(scale_cut_spectra(rho, sites; cuts=mid:mid)))
            println(io, join((ARGS[1], R, K, t, 0, S, "", 1), ','))
            for chi in filter(<(4^mid), chis)
                psi = density_mps(rho, sites; eps=1e-12, maxdim=chi)
                Sl = schmidt_entropy.(scale_cut_spectra(psi))
                kept = norm(psi)^2 / sum(abs2, rho)
                println(io, join((ARGS[1], R, K, t, chi, Sl[mid], maximum(Sl), kept), ','))
            end
            flush(io)
            println("R=$R K=$K t=$t S=$S"); flush(stdout)
        end
    end
end
