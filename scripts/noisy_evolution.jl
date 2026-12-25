# Truncated evolution with noise: at every kick, one noisy lattice step
# (grid-rounded map, then Gaussian smoothing of width sigma), then truncation of
# the QTT to bond dimension chi. chi = 0 is the exact noisy evolution.
# Usage: noisy_evolution.jl MAPS RS T SIGMAS CHIS RANKTIMES
# Only (R, sigma) with grid spacing 2^-R <= sigma/4 are run.
# Writes noisy.csv, one row per (map, R, sigma, chi, t):
#   norm      ||rho_t|| / ||rho_0||  (rho_0 = cos 2pi x + cos 2pi p, mean free)
#   err       ||rho_t - exact_t|| / ||rho_0||
#   Cx, Cp    <cos 2pi x>, <cos 2pi p> under rho_t (correlation functions)
#   S_mid     middle-cut entropy; r2, r4 = max rank over cuts at relative
#             L2 error 1e-2, 1e-4 (exact rows at RANKTIMES only, else -1)
using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra

ints(s) = parse.(Int, split(s, ','))
maps = split(ARGS[1], ',')
Rs, T = ints(ARGS[2]), parse(Int, ARGS[3])
sigmas = parse.(Float64, split(ARGS[4], ','))
chis, ranktimes = ints(ARGS[5]), ints(ARGS[6])

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "noisy.csv"), "w") do io
    println(io, "map,R,sigma,chi,t,norm,err,Cx,Cp,S_mid,r2,r4")
    for mname in maps, R in Rs, sigma in sigmas
        2.0^-R <= sigma / 4 || continue      # noise must be resolved by the grid
        S, sites, mid, N = NoisyStep(parse_map(mname), R, sigma), phase_space_sites(R), R ÷ 2, 2^R
        xs, ps = grid_points(R)
        cx, cp = cospi.(2 .* xs) ./ N^2, cospi.(2 .* ps) ./ N^2
        rho0 = cosine_density.(xs, ps)
        n0 = norm(rho0)
        exact = copy(rho0)
        rhos = Dict(chi => copy(rho0) for chi in chis if chi > 0)
        t0 = time()
        for t in 1:T
            exact = S(exact)
            for chi in [0; sort!(collect(keys(rhos)))]
                if chi == 0
                    rho, Smid, r2, r4 = exact, -1.0, -1, -1
                    if t in ranktimes
                        sp = scale_cut_spectra(rho, sites)
                        Smid = schmidt_entropy(sp[mid])
                        r2 = maximum(eps_rank(w, 1e-2) for w in sp)
                        r4 = maximum(eps_rank(w, 1e-4) for w in sp)
                    end
                else
                    psi = density_mps(S(rhos[chi]), sites; eps=1e-12, maxdim=chi)
                    rho = rhos[chi] = mps_to_dense(psi)
                    Smid, r2, r4 = schmidt_entropy(scale_cut_spectra(psi)[mid]), -1, -1
                end
                println(io, join((mname, R, sigma, chi, t, norm(rho) / n0, norm(rho - exact) / n0,
                                  dot(cx, rho), dot(cp, rho), Smid, r2, r4), ','))
            end
        end
        flush(io)
        println("$mname R=$R sigma=$sigma done in $(round(time() - t0; digits=1)) s"); flush(stdout)
    end
end
