using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra, Random, Test

const MAPS = (standard_map(1.2), cat_map(), perturbed_cat_map(0.5), prosen_map(2, 2))

@testset "map inverse and derivative" begin
    rng = Xoshiro(0)
    for m in MAPS, _ in 1:200
        x, p = rand(rng), rand(rng)
        y, q = inverse_step(m, ComplexDynamicsTT.step(m, x, p)...)
        for d in (abs(x - y), abs(p - q))
            @test min(d, 1 - d) < 1e-12
        end
        @test (m.f(x + 1e-6) - m.f(x - 1e-6)) / 2e-6 ≈ m.df(x) atol = 1e-6
    end
end

@testset "fused bit order" begin
    R = 5
    a = rand(Xoshiro(1), 2^R, 2^R)
    T = fuse(a)
    @test unfuse(T) == a
    ix, ip = 0b10110, 0b01100
    s = [1 + 2 * (ix >> (R - l) & 1) + (ip >> (R - l) & 1) for l in 1:R]
    @test T[s...] == a[ix+1, ip+1]
end

@testset "MPS error bound" begin
    R = 6
    rho = exact_density(R, standard_map(1.2), 3)
    sites = phase_space_sites(R)
    for eps in (1e-2, 1e-6)
        psi = density_mps(rho, sites; eps)
        @test norm(mps_to_dense(psi) - rho) <= eps * (1 + 1e-6) * norm(rho)
    end
end

@testset "exponential has bond dimension 1" begin
    g = (0:63) ./ 64
    psi = density_mps(exp.(g) * exp.(-2g)', phase_space_sites(6); eps=1e-10)
    @test maxlinkdim(psi) == 1
end

@testset "cat map keeps rank at most 4" begin
    # cos(2πx) + cos(2πp) stays a sum of two cosines: four exponentials.
    for t in (1, 4, 9)
        rho = exact_density(6, cat_map(), t; rho0=cosine_density)
        cuts = scale_cut_spectra(rho, phase_space_sites(6))
        @test maximum(eps_rank.(cuts, 1e-10)) <= 4
        @test eps_rank(xp_spectrum(rho), 1e-10) <= 4
        @test fourier_entropy(rho) ≈ log(4) atol = 1e-8
    end
end

@testset "spectra agree with the MPS" begin
    R = 6
    rho = exact_density(R, standard_map(5), 3; rho0=cosine_density)
    sites = phase_space_sites(R)
    cuts = scale_cut_spectra(rho, sites)
    psi = density_mps(rho, sites; eps=1e-12)
    for l in 1:R-1
        M = reshape(fuse(rho), 4^l, :)
        @test cuts[l] ≈ (svdvals(M) .^ 2 / sum(abs2, M)) atol = 1e-12
        @test scale_cut_spectra(psi)[l] ≈ cuts[l][1:dim(linkind(psi, l))] atol = 1e-10
        @test dim(linkind(psi, l)) == eps_rank(cuts[l], 1e-12 / sqrt(R - 1))
    end
end

@testset "entropy, rank, stretching, coarse graining" begin
    @test schmidt_entropy(fill(0.25, 4)) ≈ log(4)
    @test eps_rank([0.9, 0.0999, 1e-4], 1e-1) == 2
    @test eps_rank([0.9, 0.0999, 1e-4], 1e-3) == 3
    s = stretching(cat_map(), [100, 200]; n=10)
    @test (s[2] - s[1]) / 100 ≈ log((3 + sqrt(5)) / 2) atol = 1e-10
    @test coarse_grain(reshape(1.0:16, 4, 4), 1) == [3.5 11.5; 5.5 13.5]
end

@testset "lattice map" begin
    R = 6
    for m in MAPS
        J = lattice_preimages(m, R)
        @test sort(vec(J)) == 1:4^R
    end
    # The cat map is exact on the grid, so both routes must agree.
    rho = cosine_density.(grid_points(R)...)
    J = lattice_preimages(cat_map(), R)
    @test rho[J][J] ≈ exact_density(R, cat_map(), 2; rho0=cosine_density)
end

@testset "operators" begin
    R = 3
    N = 2^R
    sm = standard_map(1.3)
    # Smooth kick: exact on a band-limited density, unitary in general.
    rho = [cospi(2x) * (1 + sinpi(2p)) for x in (0:N-1) / N, p in (0:N-1) / N]
    K = kick_operator(sm, R)
    shifted = [cospi(2x) * (1 + sinpi(2(p - sm.f(x)))) for x in (0:N-1) / N, p in (0:N-1) / N]
    @test reshape(K * vec(rho), N, N) ≈ shifted
    @test K' * K ≈ I
    # Rounded step = the lattice permutation used for truncated evolution.
    rho = rand(Xoshiro(2), N, N)
    J = lattice_preimages(sm, R)
    @test real(reshape(step_operator(sm, R; rounded=true) * vec(rho), N, N)) ≈ rho[J]
    # Fusing: entry of the 16-dim sites matches the matrix entry.
    M = step_operator(sm, R; rounded=true)
    A = fuse_operator(M)
    bit(v, l) = v >> (R - l) & 1
    ox, op, ix, ip = 5, 2, 3, 6
    s = [1 + (2bit(ox, l) + bit(op, l)) + 4 * (2bit(ix, l) + bit(ip, l)) for l in 1:R]
    @test A[s...] == M[1+ox+N*op, 1+ix+N*ip]
    # Controls: drift and the whole cat-map step have small operator rank.
    @test maximum(eps_rank.(operator_cut_spectra(drift_operator(4)), 1e-10)) <= 2
    @test maximum(eps_rank.(operator_cut_spectra(step_operator(cat_map(), 4)), 1e-10)) <= 4
    # Kernel: bit reversal is a permutation of the columns.
    E = kick_kernel(sm, R)
    Er = kick_kernel(sm, R; reversed=true)
    @test sort(abs.(vec(E))) ≈ sort(abs.(vec(Er)))
    @test Er[:, 1 + 0b100] ≈ E[:, 1 + 0b001]
end

@testset "noise" begin
    R = 5
    S0 = NoisyStep(standard_map(2.0), R, 0)
    rho = cosine_density.(grid_points(R)...)
    @test S0(rho) == rho[lattice_preimages(standard_map(2.0), R)]
    S = NoisyStep(standard_map(2.0), R, 0.05)
    @test sum(S(rho)) ≈ sum(rho) atol = 1e-9            # mass conserved
    @test norm(S(rho)) <= norm(rho) + 1e-12             # noise contracts
    ev = eigvals(noisy_matrix(S, R))
    ev = ev[sortperm(abs.(ev); rev=true)]
    @test abs(ev[1]) ≈ 1 atol = 1e-10
    kv, _ = noisy_spectrum(S, R; howmany=3)
    @test abs.(kv[1:3]) ≈ abs.(ev[2:4]) atol = 1e-8
end

@testset "quantum map" begin
    n, K = 10, 2.0
    U = QuantumStandardMap(K, n)
    psi = coherent_state(n, 0.3, 0.2)
    @test norm(psi) ≈ 1
    @test norm(U(psi)) ≈ 1                                  # unitary
    # Ehrenfest: the centroid follows the classical orbit for one kick
    N = 2^n; phi = U(psi)
    q = mod(angle(sum(abs2.(phi) .* cispi.(2 .* (0:N-1) ./ N))) / 2pi, 1)
    x, p = ComplexDynamicsTT.step(standard_map(K), 0.3, 0.2)
    @test abs(q - x) < 1e-3
    Q = husimi(coherent_state(8, 0.25, 0.5))
    @test sum(Q) / 2^8 ≈ 1
    @test Tuple(argmax(Q)) == (65, 129)
    s = state_sites(n)
    @test norm(state_vector(state_mps(psi, s)) - psi) < 1e-10
    @test all(sum.(state_cut_spectra(psi, s)) .≈ 1)
end
