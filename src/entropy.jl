# Schmidt spectra, entropies (in nats) and ranks.

"Normalised squared Schmidt values across the scale cuts l | l+1, by default all."
function scale_cut_spectra(rho, sites; cuts=1:length(sites)-1)
    T = ITensor(fuse(rho), sites...)
    return [spectrum_of(svd(T, sites[1:l]...).S) for l in cuts]
end

"The same for an MPS, at every cut."
function scale_cut_spectra(psi::MPS)
    return map(1:length(psi)-1) do l
        phi = orthogonalize(psi, l)
        left = uniqueinds(phi[l], phi[l+1])
        spectrum_of(svd(phi[l], left...).S)
    end
end

function spectrum_of(S::ITensor)
    w = [S[i, i]^2 for i in 1:minimum(dims(S))]
    return w ./ sum(w)
end

"Normalised squared Schmidt values across Prosen's x | p cut."
function xp_spectrum(rho)
    w = svdvals(rho) .^ 2
    return w ./ sum(w)
end

schmidt_entropy(w) = -sum(x -> x > 0 ? x * log(x) : 0.0, w)

"Smallest rank whose relative L2 truncation error is at most `eps`."
function eps_rank(w, eps)
    tail = 0.0
    for n in length(w):-1:1
        tail += w[n]
        tail > eps^2 && return n
    end
    return 0
end

"Entropy of the 2D Fourier weights (Prosen's f-entropy)."
function fourier_entropy(rho)
    w = abs2.(fft(rho))
    return schmidt_entropy(w ./ sum(w))
end

"Average over 2^k x 2^k blocks: the density seen at k fewer scales."
function coarse_grain(rho, k)
    b = 2^k
    n = size(rho, 1) ÷ b
    return [sum(@view rho[(i-1)*b+1:i*b, (j-1)*b+1:j*b]) / b^2 for i in 1:n, j in 1:n]
end
