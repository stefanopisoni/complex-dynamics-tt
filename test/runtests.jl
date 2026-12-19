using ComplexDynamicsTT, ITensors, ITensorMPS, LinearAlgebra, Random, Test

@testset "map inverse" begin
    rng = Xoshiro(0)
    for _ in 1:1000
        x, p = rand(rng), rand(rng)
        y, q = standard_map_inverse(standard_map(x, p, 1.2)..., 1.2)
        for d in (abs(x - y), abs(p - q))
            @test min(d, 1 - d) < 1e-12
        end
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
    rho = exact_density(R, 1.2, 3)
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
