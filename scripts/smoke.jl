# Smoke job: bond dimensions of exact standard-map densities on a small grid.
# Usage: smoke.jl [R] [K] [steps] [eps]
using ComplexDynamicsTT, HDF5, ITensors, ITensorMPS, LinearAlgebra

arg(i, default) = length(ARGS) >= i ? parse(typeof(default), ARGS[i]) : default
R, K, steps, eps = arg(1, 8), arg(2, 1.2), arg(3, 4), arg(4, 1e-6)

out = joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "smoke.h5")
println("julia=$VERSION ITensors=$(pkgversion(ITensors)) ",
        "ITensorMPS=$(pkgversion(ITensorMPS)) threads=$(BLAS.get_num_threads()) ",
        "R=$R K=$K eps=$eps")
sites = phase_space_sites(R)
h5open(out, "w") do f
    for t in 0:steps
        rho = exact_density(R, standard_map(K), t)
        psi = density_mps(rho, sites; eps)
        err = norm(mps_to_dense(psi) - rho) / norm(rho)
        err <= 1.001eps || error("MPS error $err above eps")
        println("t=$t bonds=$(linkdims(psi)) err=$(round(err; sigdigits=3))")
        write(f, "rho_$t", psi)
    end
end
h5open(out) do f  # check the saved MPS can be read back
    maxlinkdim(read(f, "rho_$steps", MPS)) > 0 || error("bad file")
end
println("saved $out\nSMOKE OK")
