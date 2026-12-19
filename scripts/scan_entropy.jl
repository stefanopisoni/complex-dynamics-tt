# Schmidt spectra of exact densities at every scale cut, against t and R.
# Usage: scan_entropy.jl MAP RHO0 RS TIMES
#   e.g. scan_entropy.jl std:5 cos 8,9,10,11,12 0:14
# MAP as in `parse_map`; RHO0 is cos or bump (mean removed); TIMES is a comma
# list of integers and ranges. Writes scan.h5; also prints a summary per density.
using ComplexDynamicsTT, HDF5, LinearAlgebra, Printf, Random

parse_times(s) = sort(unique(reduce(vcat, [
    begin v = parse.(Int, split(r, ':')); collect(first(v):last(v)) end
    for r in split(s, ',')])))

name, rho0name = ARGS[1], ARGS[2]
Rs, times = parse.(Int, split(ARGS[3], ',')), parse_times(ARGS[4])
m = parse_map(name)
rho0 = Dict("cos" => cosine_density, "bump" => smooth_density)[rho0name]

keep(w) = w[w .> 1e-32]
out = joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "scan.h5")
h5open(out, "w") do f
    attrs(f)["map"], attrs(f)["rho0"] = name, rho0name
    f["stretch_t"] = ts = [1:30; 1000; 2000]
    f["stretch"] = stretching(m, ts; rng=Xoshiro(1))
    for R in Rs
        sites = phase_space_sites(R)
        xs, ps = grid_points(R)
        mean0 = sum(rho0.(xs, ps)) / 4^R  # conserved; exact for these densities
        done = 0
        for t in times
            for _ in done+1:t
                pullback!(m, xs, ps)
            end
            done = t
            rho = rho0.(xs, ps) .- mean0
            sec = @elapsed begin
                cuts = scale_cut_spectra(rho, sites)
                xp = xp_spectrum(rho)
                g = fourier_entropy(rho)
            end
            grp = create_group(f, "R$R/t$t")
            for (l, w) in enumerate(cuts)
                grp["cut$l"] = keep(w)
            end
            grp["xp"] = keep(xp)
            attrs(grp)["fourier_entropy"] = g
            attrs(grp)["norm2"] = sum(abs2, rho) / 4^R
            if R == maximum(Rs) && R > 8  # control: what a coarser observer sees
                cg = coarse_grain(rho, 3)
                cgrp = create_group(grp, "coarse3")
                for (l, w) in enumerate(scale_cut_spectra(cg, sites[1:R-3]))
                    cgrp["cut$l"] = keep(w)
                end
                attrs(cgrp)["norm2"] = sum(abs2, cg) / 4^(R - 3)
            end
            flush(f)
            S = schmidt_entropy.(cuts)
            @printf("R=%d t=%d Smax=%.3f@%d h_xp=%.3f g=%.3f rank(1e-2)=%d rank(1e-6)=%d %.0fs\n",
                    R, t, maximum(S), argmax(S), schmidt_entropy(xp), g,
                    maximum(eps_rank.(cuts, 1e-2)), maximum(eps_rank.(cuts, 1e-6)), sec)
            flush(stdout)
        end
    end
end
println("saved $out")
