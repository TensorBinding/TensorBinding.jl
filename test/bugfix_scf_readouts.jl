# The readouts of a BdG density matrix at large sizes (0.3): pwave_equalspin_anomalous_profiles,
# swave_anomalous_profile and swave_normal_profiles, binary and anti-mirror. Up to 0.2 they used
# the zip-up `apply`, which picks each new bond from its left factor alone, and truncated at the
# solver's relative cutoff (1e-8): a 0.1 bump on the middle bond of a 0.2 p-wave profile was read
# as 0.2 from L = 20 (binary; from L = 24 even at cutoff 1e-14), and the s-wave singlet and the
# normal densities lost a one-site bump from L = 24. They now take exact products and truncate
# once at the tighter of the solver's cutoff and the rule of the term sums (core/MPOTools.jl §7).
# The readout of a BdG Hamiltonian's own blocks must return its pairing and on-site terms.
module SCFReadoutTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

bits(nb, n) = [((n >> (nb - i)) & 1) + 1 for i in 1:nb]
evalmps(ψ, b) = (T = ITensor(1.0); for i in eachindex(ψ); T *= ψ[i] * onehot(siteind(ψ, i) => b[i]); end; scalar(T))
basis_mps(sites, L, n) = MPS(sites, [string(b - 1) for b in bits(L, n)])

@testset "SCF readouts keep a one-bond / one-site feature at L = 28" begin
    L = 28; N = 2^L; m = N ÷ 2
    @testset "binary order" begin
        H0 = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
        s = collect(H0.sites)
        cst = TB.constant_mps(s, 0.2 + 0im)
        # p-wave: bump on the middle bond (m − 1, m)
        du = +(cst, 0.1 * basis_mps(s, L, m - 1); alg = "directsum")
        Hb = TB._triplet_equalspin_bdg(H0, du, cst; distance = 1, cutoff = 1e-8)
        Fu, Fd = TB.pwave_equalspin_anomalous_profiles(Hb.mpo, Hb; distance = 1)
        @test [real(evalmps(Fu, bits(L, i))) for i in (0, m - 2, m - 1, m, N - 2)] ≈
              [0.2, 0.2, 0.3, 0.2, 0.2] atol = 1e-9
        @test real(evalmps(Fd, bits(L, m - 1))) ≈ 0.2 atol = 1e-9
        # s-wave singlet: bump on site m
        Hs = TB._bdg_from_pairing(H0, +(cst, 0.1 * basis_mps(s, L, m); alg = "directsum"); cutoff = 1e-8)
        S = TB.swave_anomalous_profile(Hs.mpo, Hs)
        @test [real(evalmps(S, bits(L, i))) for i in (0, m - 1, m, m + 1, N - 1)] ≈
              [0.2, 0.2, 0.3, 0.2, 0.2] atol = 1e-9
        # normal densities: an on-site 0.1 on site m in H0, read off the particle block
        H0b = deepcopy(H0)
        H0b.mpo = TB._dsum(H0.mpo, TB.mps_to_diagonal_mpo(0.1 * basis_mps(s, L, m), s))
        Hn = TB._bdg_from_pairing(H0b, cst; cutoff = 1e-8)
        ru, _ = TB.swave_normal_profiles(Hn.mpo, Hn)
        @test [real(evalmps(ru, bits(L, i))) for i in (0, m - 1, m, m + 1)] ≈ [0, 0, 0.1, 0] atol = 1e-9
    end
    @testset "anti-mirror layout, 2^14 × 2^14" begin
        Lx = L ÷ 2; Nx = 2^Lx; mx = Nx ÷ 2; my = 2^(L - Lx) ÷ 2
        H0 = get_Hamiltonian("square_2d", 1.0; L, Lx, layout = :antimirror)
        nb = (mx - 1) + my * Nx                       # the x bond (mx − 1, my) → (mx, my)
        cst = TB.constant_mps(collect(H0.sites), 0.2 + 0im)
        val(F, n) = (ψ = replace_siteinds(TB.layout_state(H0, n), siteinds(F)); real(inner(ψ, F)))
        du = +(cst, 0.1 * TB.layout_state(H0, nb); alg = "directsum")
        Hb = TB._triplet_equalspin_bdg(H0, du, cst; distance = (1, 0), cutoff = 1e-8)
        Fu, _ = TB.pwave_equalspin_anomalous_profiles(Hb.mpo, Hb; distance = (1, 0))
        @test [val(Fu, n) for n in (0, nb - 1, nb, nb + 1, (Nx - 1) + my * Nx)] ≈
              [0.2, 0.2, 0.3, 0.2, 0.0] atol = 1e-9
        Hs = TB._bdg_from_pairing(H0, du; cutoff = 1e-8)
        S = TB.swave_anomalous_profile(Hs.mpo, Hs)
        @test [val(S, n) for n in (0, nb - 1, nb, nb + 1)] ≈ [0.2, 0.2, 0.3, 0.2] atol = 1e-9
    end
end

end # module SCFReadoutTests
