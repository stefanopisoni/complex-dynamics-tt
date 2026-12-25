# Quantum standard map on the torus (kicked rotor with periodic momentum).
# N = 2^n position states q_j = j/N, momenta p_m = m/N, 2 pi hbar = 1/N
# (hbar_eff = 2 pi / N in kicked-rotor units). One step is the kick
# exp(-2 pi i N V(q)), V = K/(4 pi^2) cos 2 pi q, then the free motion
# exp(-i pi m^2 / N) in momentum (periodic in m because N is even). Its
# classical limit is p' = p + K/(2 pi) sin 2 pi q, q' = q + p', the map of
# `standard_map(K)`.

struct QuantumStandardMap
    K::Float64
    n::Int
    kick::Vector{ComplexF64}
    free::Vector{ComplexF64}
end
function QuantumStandardMap(K, n)
    N = 2^n
    q = (0:N-1) ./ N
    kick = cispi.(-2 .* N .* (K / (4pi^2)) .* cospi.(2 .* q))
    free = cispi.(-((0:N-1) .^ 2) ./ N)
    return QuantumStandardMap(K, n, kick, free)
end
"One Floquet step (unitary; FFT convention <q_j|p_m> = exp(2 pi i j m / N) / sqrt N)."
(U::QuantumStandardMap)(psi) = ifft(U.free .* fft(U.kick .* psi))

"Coherent state centred on (q0, p0), width 1/sqrt(4 pi N) in q and p, periodised."
function coherent_state(n, q0, p0)
    N = 2^n
    psi = [sum(exp(-pi * N * (j / N - q0 - k)^2 + 2pi * im * N * p0 * (j / N - k))
               for k in -3:3) for j in 0:N-1]
    psi[abs.(psi) .< 1e-150] .= 0          # subnormals break LinearAlgebra.norm
    return psi ./ norm(psi)
end

"""
    husimi(psi)

Husimi function Q[iq, ip] = |<q, p|psi>|^2 on the N x N grid of coherent-state
centres (q, p) = (iq, ip) / N, normalised so that sum(Q) / N = 1.
"""
function husimi(psi)
    N = length(psi)
    j = 0:N-1
    Q = zeros(N, N)
    for iq in 0:N-1
        # <q,p|psi> = sum_j conj(c_{q,p}(j)) psi_j; the p dependence is a DFT in j
        g = [sum(exp(-pi * N * ((jj - iq) / N - k)^2) for k in -3:3) for jj in j]
        a = fft(g .* psi)                 # a[m] = sum_j g_j psi_j e^{-2 pi i j m / N}
        Q[iq+1, :] .= abs2.(a)
    end
    return Q ./ (sum(Q) / N)
end

"Qubit tensor of a state vector, coarsest bit first (site l holds bit 2^(n-l))."
qubit_tensor(psi) = (n = round(Int, log2(length(psi)));
                     permutedims(reshape(psi, ntuple(_ -> 2, n)), n:-1:1))

state_sites(n) = siteinds("Qubit", n)

"MPS of a state vector on qubit sites, truncated to maxdim (cutoff as density_mps)."
function state_mps(psi, sites; eps=1e-12, maxdim=typemax(Int))
    cutoff = eps^2 / max(length(sites) - 1, 1)
    return MPS(qubit_tensor(psi), sites; cutoff, maxdim)
end

"Dense state vector of a qubit MPS."
state_vector(phi::MPS) = (T = Array(prod(phi), siteinds(phi)...); n = ndims(T);
                          vec(permutedims(T, n:-1:1)))

"Schmidt spectra (squared singular values, normalised) of psi at every bit cut."
function state_cut_spectra(psi, sites; cuts=1:length(sites)-1)
    T = ITensor(qubit_tensor(psi), sites...)
    return [spectrum_of(svd(T, sites[1:l]...).S) for l in cuts]
end
