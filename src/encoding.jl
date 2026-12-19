# QTT encoding with the x and p bits fused at each scale: R sites of dimension 4.
# Site l (coarsest first) has 1-based index s_l = 1 + 2 * xbit_l + pbit_l.
# Only the bit layout lives here; all tensor-network operations are ITensorMPS.

"2^R x 2^R matrix [ix, ip] -> array with R dimensions of size 4."
function fuse(rho::AbstractMatrix)
    R = round(Int, log2(size(rho, 1)))
    size(rho) == (2^R, 2^R) || throw(ArgumentError("expected a 2^R x 2^R matrix"))
    # After reshape, axis j is the x bit of scale R+1-j and axis R+j the p bit.
    perm = [ax for l in 1:R for ax in (2R + 1 - l, R + 1 - l)]
    bits = reshape(rho, ntuple(_ -> 2, 2R))
    return reshape(permutedims(bits, perm), ntuple(_ -> 4, R))
end

"Inverse of `fuse`."
function unfuse(T::AbstractArray)
    R = ndims(T)
    perm = [ax for l in 1:R for ax in (2R + 1 - l, R + 1 - l)]
    bits = permutedims(reshape(T, ntuple(_ -> 2, 2R)), invperm(perm))
    return reshape(bits, 2^R, 2^R)
end

phase_space_sites(R) = siteinds("Qudit", R; dim=4)

"""
    density_mps(rho, sites; eps=1e-8, maxdim=typemax(Int))

MPS of a dense density, with relative L2 error at most `eps` when `maxdim` does
not bind. ITensor's `cutoff` is the squared relative error discarded per bond.
"""
function density_mps(rho, sites; eps=1e-8, maxdim=typemax(Int))
    cutoff = eps^2 / max(length(sites) - 1, 1)
    return MPS(fuse(rho), sites; cutoff, maxdim)
end

"Dense 2^R x 2^R matrix of an MPS on fused sites (small R only)."
mps_to_dense(psi::MPS) = unfuse(Array(prod(psi), siteinds(psi)...))
