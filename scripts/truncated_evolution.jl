# Evolve a QTT of bond dimension chi: one step of the grid-rounded standard map,
# then truncate back to chi, at every kick. The step is applied on the dense
# grid, so the only approximation is the truncation.
# Usage: truncated_evolution.jl RHO0 RS TIMES CHIS KS   (chi = 0: no truncation)
# Writes trunc.csv. `norm2` is the squared norm left, `overlap` the cosine with
# the untruncated density, `coarse_err` the relative L2 error of the density
# averaged over 16 x 16 cells.
using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra

ints(s) = parse.(Int, split(s, ','))
rho0 = Dict("cos" => cosine_density, "box" => box_density)[ARGS[1]]
Rs, times, chis = ints.(ARGS[2:4])
Ks = parse.(Float64, split(ARGS[5], ','))

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "trunc.csv"), "w") do io
    println(io, "rho0,R,K,t,chi,S_mid,norm2,overlap,coarse_err")
    for R in Rs, chi in chis, K in Ks
        sites, mid = phase_space_sites(R), R ÷ 2
        J = lattice_preimages(standard_map(K), R)
        exact = rho0.(grid_points(R)...)
        n0 = sum(abs2, exact)
        rho, psi = copy(exact), nothing
        for t in 1:maximum(times)
            exact, rho = exact[J], rho[J]
            if chi > 0
                psi = density_mps(rho, sites; eps=1e-12, maxdim=chi)
                rho = mps_to_dense(psi)
            end
            t in times || continue
            S = chi > 0 ? schmidt_entropy(scale_cut_spectra(psi)[mid]) :
                schmidt_entropy(only(scale_cut_spectra(rho, sites; cuts=mid:mid)))
            cg, cgx = coarse_grain(rho, R - 4), coarse_grain(exact, R - 4)
            println(io, join((ARGS[1], R, K, t, chi, S, sum(abs2, rho) / n0,
                              dot(rho, exact) / (norm(rho) * norm(exact)),
                              norm(cg - cgx) / norm(cgx)), ','))
        end
        flush(io)
        println("R=$R chi=$chi K=$K done"); flush(stdout)
    end
end
