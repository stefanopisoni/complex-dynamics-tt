# Noisy transfer operator: one step of the grid-rounded map (an exact
# permutation of the grid), then periodic Gaussian smoothing of width sigma in
# x and p. In Fourier space the smoothing multiplies mode k by
# exp(-2 pi^2 sigma^2 |k|^2). As sigma -> 0 the leading eigenvalues of this
# operator approach the map's Ruelle-Pollicott resonances.

"Fourier multiplier of the periodic Gaussian of width sigma on the 2^R grid."
function gaussian_multiplier(R, sigma)
    f = fftfreq(2^R, 2^R)
    return exp.(-2pi^2 * sigma^2 .* (f .^ 2 .+ (f .^ 2)'))
end

"""
    NoisyStep(m, R, sigma)

Callable: `S(rho)` is `rho` after one lattice step of `m` and Gaussian noise of
width `sigma` (no noise when `sigma == 0`).
"""
struct NoisyStep{M}
    J::Matrix{Int}
    G::M
end
function NoisyStep(m::KickedMap, R, sigma)
    J = lattice_preimages(m, R)
    return NoisyStep(J, sigma == 0 ? nothing : gaussian_multiplier(R, sigma))
end
(S::NoisyStep{Nothing})(rho) = rho[S.J]
function (S::NoisyStep)(rho)
    out = ifft(fft(rho[S.J]) .* S.G)
    return eltype(rho) <: Real ? real(out) : out
end

"""
    noisy_spectrum(S, R; howmany=6, krylovdim=80, tol=1e-10)

Largest-modulus eigenvalues of the noisy step on mean-free densities (the
eigenvalue 1 of the uniform density is removed), by Arnoldi (KrylovKit).
"""
function noisy_spectrum(S::NoisyStep, R; howmany=6, krylovdim=80, tol=1e-10,
                        rng=Random.MersenneTwister(1))
    N = 2^R
    x0 = randn(rng, ComplexF64, N, N)
    x0 .-= sum(x0) / N^2
    f = v -> (w = S(v); w .-= sum(w) / N^2; w)
    vals, _, info = eigsolve(f, x0, howmany, :LM; krylovdim, tol)
    return vals[1:min(howmany, length(vals))], info
end

"Dense matrix of the noisy step (small R only), for checking the Arnoldi values."
function noisy_matrix(S::NoisyStep, R)
    n = 4^R
    M = zeros(n, n)
    e = zeros(2^R, 2^R)
    for j in 1:n
        e[j] = 1
        M[:, j] = vec(S(e))
        e[j] = 0
    end
    return M
end
