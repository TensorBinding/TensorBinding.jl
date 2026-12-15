# The Chebyshev argument H̃ = (H − center)/scale keeps H and the shift exactly (0.3). Up to 0.3
# _scaled_hamiltonian added the shift with the density-matrix `+` at the solver's relative
# cutoff, which re-truncated H itself: on a 2^28 chain the middle bond of H̃ was 0 at the default
# 1e-8 (from 2^24 at 1e-6), and a centre of −0.001 was dropped at 1e-6. The same drop removed the
# electron–hole contact term of 1D exciton registers from L = 25 at 1e-8.
module KPMShiftTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

bits(nb, n) = [((n >> (nb - i)) & 1) + 1 for i in 1:nb]
function mel(W, sites, r, c)
    T = ITensor(1.0)
    for i in eachindex(sites); T *= W[i] * onehot(sites[i]' => r[i]) * onehot(sites[i] => c[i]); end
    return scalar(T)
end

@testset "_scaled_hamiltonian: exact shift, H not re-truncated" begin
    L = 28; N = 2^L; m = N ÷ 2; s = 2.2
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    Id = MPO(H.sites, "Id")
    for (center, cutoff) in ((0.0, 1e-8), (-0.001, 1e-8), (-0.001, 1e-6))
        Ht = TB._scaled_hamiltonian(H.mpo, s, center, Id; cutoff)
        # the middle bond (a carry through all L bits), the first bond, the shifted diagonal
        @test s * abs(mel(Ht, H.sites, bits(L, m - 1), bits(L, m))) ≈ 1 atol = 1e-10
        @test s * abs(mel(Ht, H.sites, bits(L, 0), bits(L, 1))) ≈ 1 atol = 1e-10
        @test s * real(mel(Ht, H.sites, bits(L, m), bits(L, m))) ≈ -center atol = 1e-10
    end
    # through a solver: ⟨m|T₂(H̃)|m⟩ = 2·(2/s²) − 1 for a site with two neighbours (centre 0);
    # with the middle bond lost the site at N/2 had one
    H.scale = s; H.center = 0.0
    psi0 = MPS(H.sites, string.(bits(L, m) .- 1))
    Tn, _, _ = KPM_Tn_mps(H, 2, psi0)
    @test real(inner(psi0, Tn[3])) ≈ 4 / s^2 - 1 atol = 1e-10
end

end # module KPMShiftTests
