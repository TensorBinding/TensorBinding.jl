# The initial guess of the purifications (0.3): ρ₀ = (I − (H − (center + ϵF)·I)/scale)/2 is an
# exact term sum (a direct sum truncated once at the term-sum rule of the site space). Up to 0.2
# it was the density-matrix `+` at the purification's cutoff, truncated again at it: on a 2^28
# chain the bond across the middle came out 0.000 instead of −0.2 at cutoff 1e-8 (review of the
# P·P products, 7 Dec 2026), and the purification started from a chain cut in two.
module PurificationGuessTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

# <r|W|c> for 1-based digits per tensor, site legs read by prime level
function mel(W::MPO, rb::Vector{Int}, cb::Vector{Int} = rb)
    kets = TB._mpo_ket_sites(W)
    T = ITensor(1.0)
    for i in eachindex(kets)
        T *= W[i] * onehot(prime(kets[i]) => rb[i]) * onehot(kets[i] => cb[i])
    end
    return scalar(T)
end
bits1d(L, n) = [((n >> (L - i)) & 1) + 1 for i in 1:L]        # binary chain: site 1 = MSB

@testset "purification guess: an exact sum (2^28 chain)" begin
    L = 28; N = 2^L; h = N ÷ 2; s = 2.5
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary, scale = s)
    for ϵF in (0.0, 0.3)
        ρ0 = TB.purification_initial_guess(H; ϵF)
        cI = 0.5 + ϵF / (2s); cH = -0.5 / s
        @test real(mel(ρ0, bits1d(L, h - 1), bits1d(L, h))) ≈ cH atol = 1e-10   # middle bond
        @test real(mel(ρ0, bits1d(L, h), bits1d(L, h - 1))) ≈ cH atol = 1e-10
        @test real(mel(ρ0, bits1d(L, 0), bits1d(L, 1))) ≈ cH atol = 1e-10       # chain end
        @test real(mel(ρ0, bits1d(L, h))) ≈ cI atol = 1e-10                      # diagonal
        @test real(mel(ρ0, bits1d(L, N - 1))) ≈ cI atol = 1e-10
        @test abs(mel(ρ0, bits1d(L, 0), bits1d(L, N - 1))) < 1e-10               # no wrap bond
        @test maxlinkdim(ρ0) <= maxlinkdim(H.mpo) + 1
    end
    # the raw-MPO method, and maxdim as a cap only
    ρ0 = TB.purification_initial_guess(H.mpo, s, H.sites)
    @test real(mel(ρ0, bits1d(L, h - 1), bits1d(L, h))) ≈ -0.5 / s atol = 1e-10
    @test real(mel(ρ0, bits1d(L, h))) ≈ 0.5 atol = 1e-10
    @test maxlinkdim(TB.purification_initial_guess(H; maxdim = 1)) == 1
end

end # module
