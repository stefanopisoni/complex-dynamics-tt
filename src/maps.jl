# Area-preserving kicked maps on the unit torus, and exact densities rho0 o F^-t.

"""
    KickedMap(f, df)

`p' = p + f(x)`, `x' = x + p'` (mod 1); `df` is the derivative of the kick.
"""
struct KickedMap{F,G}
    f::F
    df::G
end

"Chirikov standard map, kick `K/2π sin(2πx)`."
standard_map(K) = KickedMap(x -> K / 2π * sinpi(2x), x -> K * cospi(2x))
"Linear cat map, kick `x`."
cat_map() = KickedMap(identity, one)
"Prosen's perturbed cat map (PRE 83, 031124), kick `x - α/2π sin(2πx)`."
perturbed_cat_map(α) = KickedMap(x -> x - α / 2π * sinpi(2x), x -> 1 - α * cospi(2x))
"Prosen's nonsymmetric standard map, kick `(α sin(2πx) + β cos(4πx))/2π`."
prosen_map(α, β) = KickedMap(x -> (α * sinpi(2x) + β * cospi(4x)) / 2π,
                             x -> α * cospi(2x) - 2β * sinpi(4x))

"Map from a string such as `std:1.2`, `cat`, `pcat:0.5` or `prosen:2:2`."
function parse_map(s)
    name, args... = split(s, ':')
    makers = Dict("std" => standard_map, "cat" => cat_map,
                  "pcat" => perturbed_cat_map, "prosen" => prosen_map)
    return makers[name](parse.(Float64, args)...)
end

function step(m::KickedMap, x, p)
    p = mod(p + m.f(x), 1)
    return mod(x + p, 1), p
end

function inverse_step(m::KickedMap, x, p)
    x = mod(x - p, 1)
    return x, mod(p - m.f(x), 1)
end

"Periodic (von Mises) bump; unnormalised, maximum 1."
function smooth_density(x, p; width=0.1, x0=0.5, p0=0.5)
    k = 1 / (2π * width)^2
    return exp(k * (cospi(2(x - x0)) + cospi(2(p - p0)) - 2))
end

"Prosen's initial density without its constant part, which the dynamics conserve."
cosine_density(x, p) = cospi(2x) + cospi(2p)

"Indicator of the square [0, 1/4)^2."
box_density(x, p) = float(x < 0.25 && p < 0.25)

grid_points(R) = ([ix / 2^R for ix in 0:2^R-1, _ in 1:2^R],
                  [ip / 2^R for _ in 1:2^R, ip in 0:2^R-1])

"Replace each point by its preimage under `m`."
function pullback!(m::KickedMap, xs, ps)
    @inbounds for i in eachindex(xs, ps)
        xs[i], ps[i] = inverse_step(m, xs[i], ps[i])
    end
end

"""
    exact_density(R, m, t; rho0=smooth_density)

rho_t on the 2^R x 2^R grid, indexed [ix, ip], by pulling points back t steps.
No sampling noise, but the pullback is pointwise: structure finer than the grid
is aliased, not averaged.
"""
function exact_density(R, m::KickedMap, t; rho0=smooth_density)
    xs, ps = grid_points(R)
    for _ in 1:t
        pullback!(m, xs, ps)
    end
    return rho0.(xs, ps)
end

"""
    lattice_preimages(m, R)

Linear indices J such that `rho[J]` is `rho` after one step of the map rounded
to the 2^R x 2^R grid. The rounded map is an exact permutation of the grid.
"""
function lattice_preimages(m::KickedMap, R)
    N = 2^R
    kick = [round(Int, N * m.f(ix / N)) for ix in 0:N-1]
    return [begin
        jx = mod(ix - ip, N)
        1 + jx + N * mod(ip - kick[jx+1], N)
    end for ix in 0:N-1, ip in 0:N-1]
end

"""
    stretching(m, ts; n, rng, start)

Mean of `ln |DF^t v|` over `n` starting points and random unit vectors, at each
time of the sorted list `ts`. Its slope is the Lyapunov exponent averaged over
the starting points `start(rng)`, by default uniform on the torus.
"""
function stretching(m::KickedMap, ts; n=10_000, rng=Random.default_rng(),
                    start=rng -> (rand(rng), rand(rng)))
    out = zeros(length(ts))
    for _ in 1:n
        x, p = start(rng)
        dx, dp = reverse(sincospi(2rand(rng)))
        s, t = 0.0, 0
        for (i, tend) in enumerate(ts)
            while t < tend
                dp += m.df(x) * dx
                dx += dp
                x, p = step(m, x, p)
                r = hypot(dx, dp)
                s += log(r); dx /= r; dp /= r
                t += 1
            end
            out[i] += s / n
        end
    end
    return out
end
