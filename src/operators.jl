# One-step transfer (Perron-Frobenius) operators on the 2^R x 2^R grid, and
# their layout as a QTT operator: per scale, the fused (x, p) output and input
# bits form one site of dimension 16 (index o + 4 i, o and i as in `fuse`).
# Densities use the linear index 1 + ix + N ip, as `vec(rho)` does.

"Kick displacement in grid cells: p' = p + f(x), so N f(x)."
kick_cells(m::KickedMap, R) = [2^R * m.f(ix / 2^R) for ix in 0:2^R-1]

"""
    kick_operator(m, R; rounded=false)

Dense N^2 x N^2 matrix of the kick rho(x, p) -> rho(x, p - f(x)). The shift is
done by trigonometric interpolation in p (exact for band-limited densities), or
rounded to whole cells, which makes it a permutation.
"""
function kick_operator(m::KickedMap, R; rounded=false)
    N = 2^R
    s = kick_cells(m, R)
    rounded && (s = round.(s))
    freqs = fftfreq(N, N)
    M = zeros(ComplexF64, N^2, N^2)
    for ix in 0:N-1
        c = ifft(cispi.(-2 .* freqs .* s[ix+1] ./ N))
        for ip in 0:N-1, jp in 0:N-1
            M[1+ix+N*jp, 1+ix+N*ip] = c[1+mod(jp - ip, N)]
        end
    end
    return M
end

"Row permutation applying the drift rho(x, p) -> rho(x - p, p) after `M`."
function drift_after(M, R)
    N = 2^R
    rows = [1 + mod(ix - ip, N) + N * ip for ix in 0:N-1, ip in 0:N-1]
    return M[vec(rows), :]
end

drift_operator(R) = drift_after(Matrix{ComplexF64}(I, 4^R, 4^R), R)

"Full step: kick, then drift."
step_operator(m::KickedMap, R; rounded=false) = drift_after(kick_operator(m, R; rounded), R)

"N^2 x N^2 operator -> array with R axes of size 16, coarsest scale first."
function fuse_operator(M::AbstractMatrix)
    R = round(Int, log2(size(M, 1)) / 2)
    size(M) == (4^R, 4^R) || throw(ArgumentError("expected a 4^R x 4^R matrix"))
    # Bit axes, least significant first: out x | out p | in x | in p.
    perm = [ax for l in 1:R for ax in (2R + 1 - l, R + 1 - l, 4R + 1 - l, 3R + 1 - l)]
    bits = reshape(M, ntuple(_ -> 2, 4R))
    return reshape(permutedims(bits, perm), ntuple(_ -> 16, R))
end

operator_sites(R) = siteinds("Qudit", R; dim=16)

"Normalised squared operator Schmidt values at every scale cut."
function operator_cut_spectra(M::AbstractMatrix)
    A = fuse_operator(M)
    sites = operator_sites(ndims(A))
    T = ITensor(A, sites...)
    return [spectrum_of(svd(T, sites[1:l]...).S) for l in 1:length(sites)-1]
end

"""
    kick_kernel(m, R; reversed=false)

The kick's diagonal in (x, Fourier p): exp(-2πi k s(x) / N), with s = N f(x) and
the frequency k in two's complement. `reversed` writes k with its bits in
reverse, the order a QFT leaves them in. Indexed [x, k] like a density, so it
can be fused and cut the same way.
"""
function kick_kernel(m::KickedMap, R; reversed=false)
    N = 2^R
    s = kick_cells(m, R)
    k(j) = (j = reversed ? bitreverse(j) >>> (8sizeof(j) - R) : j; j < N ÷ 2 ? j : j - N)
    return [cispi(-2 * k(j) * s[ix+1] / N) for ix in 0:N-1, j in 0:N-1]
end
