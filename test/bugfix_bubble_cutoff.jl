# get_bubble_mpo at its default cutoff lost the elements across the middle of a chain: they weigh
# 1/D² of an operator on two particles, against a fixed 1e-8 (0.3.2).
module BubbleCutoffTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

state(s, n) = (L = length(s); MPS(s, [string((n >> (L - k)) & 1) for k in 1:L]))
element(M, s, i, j) = inner(state(s, i)', M, state(s, j))

# strong bonds of a gapped chain: across the middle, across a quarter, and in the bulk
function bonds(L; cached = true, k...)
    H = get_Hamiltonian("ssh", (t = 1.0, d = 0.3); L, layout = :binary); s = H.sites; m = 2^(L - 1)
    cached && TB.mcweeny_purify(H)      # otherwise the bubble purifies, at its own cutoff
    Π = TB.get_bubble_mpo(H, H, 0.3; η = 0.2, Ncheb = 10, maxdim = 60, k...)
    return [element(Π, s, i, i + 1) for i in (m - 1, m ÷ 2 - 1, m + 1)]
end

@testset "the bubble keeps the bond across the middle" begin
    for L in (14, 24)       # 24: with the default `+` of ITensorMPS it is tens of percent off
        mid, quarter, bulk = bonds(L)
        @test abs(bulk) > 0.1
        @test mid ≈ bulk rtol = 1e-3
        @test quarter ≈ bulk rtol = 1e-3
    end
    mid, _, bulk = bonds(14; cached = false)
    @test mid ≈ bulk rtol = 1e-3
    mid, _, bulk = bonds(14; cutoff = 1e-8)      # a cutoff you pass is used as given
    @test abs(mid) < 1e-6 < abs(bulk)
end

@testset "small systems: the default is 1e-8 up to 64 sites" begin
    s1 = siteinds("Qubit", 6); s2 = siteinds("Qubit", 12)
    @test TB._bubble_cutoffs(nothing, s1, s2; c = 1e-4) == (1e-8, 1e-8)
    @test TB._bubble_cutoffs(1e-6, s1, s2; c = 1e-4) == (1e-6, 1e-6)
    s1 = siteinds("Qubit", 20); s2 = siteinds("Qubit", 40)
    @test all(TB._bubble_cutoffs(nothing, s1, s2; c = 1e-4) .≈ (1e-4 / 2.0^20, 1e-4 / 2.0^40))
end

end # module
