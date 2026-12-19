# Area-preserving maps on the unit torus, and exact densities rho0 o F^-t.

"p' = p + K/(2 pi) sin(2 pi x),  x' = x + p'  (mod 1)."
function standard_map(x, p, K)
    p = mod(p + K / 2π * sinpi(2x), 1)
    return mod(x + p, 1), p
end

function standard_map_inverse(x, p, K)
    x = mod(x - p, 1)
    return x, mod(p - K / 2π * sinpi(2x), 1)
end

"Periodic (von Mises) bump; unnormalised, maximum 1."
function smooth_density(x, p; width=0.1, x0=0.5, p0=0.5)
    k = 1 / (2π * width)^2
    return exp(k * (cospi(2(x - x0)) + cospi(2(p - p0)) - 2))
end

"""
    exact_density(R, K, t; rho0=smooth_density)

rho_t on the 2^R x 2^R grid, indexed [ix, ip], by pulling points back t steps.
No sampling noise, but the pullback is pointwise: structure finer than the grid
is aliased, not averaged.
"""
function exact_density(R, K, t; rho0=smooth_density)
    N = 2^R
    return [begin
        x, p = ix / N, ip / N
        for _ in 1:t
            x, p = standard_map_inverse(x, p, K)
        end
        rho0(x, p)
    end for ix in 0:N-1, ip in 0:N-1]
end
