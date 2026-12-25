# Leading eigenvalues of the noisy lattice step (mean-free part), by Arnoldi.
# Usage: noisy_spectrum.jl MAPS RS SIGMAS [HOWMANY]   -> spectrum.csv
# Only (R, sigma) with grid spacing 2^-R <= sigma/4 are run.
using ComplexDynamicsTT

maps = split(ARGS[1], ',')
Rs = parse.(Int, split(ARGS[2], ','))
sigmas = parse.(Float64, split(ARGS[3], ','))
howmany = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 6

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "spectrum.csv"), "w") do io
    println(io, "map,R,sigma,n,re,im,abs,converged")
    for mname in maps, R in Rs, sigma in sigmas
        2.0^-R <= sigma / 4 || continue
        t0 = time()
        vals, info = noisy_spectrum(NoisyStep(parse_map(mname), R, sigma), R; howmany,
                                    krylovdim=R >= 12 ? 30 : 60)
        for (n, v) in enumerate(vals)
            println(io, join((mname, R, sigma, n, real(v), imag(v), abs(v), info.converged), ','))
        end
        flush(io)
        println("$mname R=$R sigma=$sigma: |l2| = $(abs(vals[1])) ($(round(time() - t0; digits=1)) s)"); flush(stdout)
    end
end
