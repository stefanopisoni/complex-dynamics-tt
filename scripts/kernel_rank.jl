# QTT spectra of the kick's diagonal exp(-2πi k s(x)/N) in (x, Fourier p), with
# the frequency bits in natural or reversed order. `cat` gives s = N x, i.e. the
# DFT kernel, as the reference. Usage: kernel_rank.jl RS MAPS
using ComplexDynamicsTT

const EPS = (1e-2, 1e-4, 1e-8)
Rs = parse.(Int, split(ARGS[1], ','))
maps = split(ARGS[2], ',')

open(joinpath(mkpath(get(ENV, "RUN_DIR", "results")), "kernel.csv"), "w") do io
    println(io, "order,map,R,cut,S," * join(("rank$e" for e in EPS), ','))
    for R in Rs, name in maps, reversed in (false, true)
        E = kick_kernel(parse_map(name), R; reversed)
        cuts = scale_cut_spectra(E, phase_space_sites(R))
        order = reversed ? "reversed" : "natural"
        for (l, w) in enumerate(cuts)
            println(io, join((order, name, R, l, schmidt_entropy(w), eps_rank.(Ref(w), EPS)...), ','))
        end
        flush(io)
        println("$order $name R=$R max rank(1e-8)=$(maximum(eps_rank.(cuts, 1e-8))) ",
                "rank(1e-2)=$(maximum(eps_rank.(cuts, 1e-2)))"); flush(stdout)
    end
end
