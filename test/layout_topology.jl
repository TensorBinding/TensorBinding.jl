# Topological markers in the anti-mirror layout (layout plan, phase A3): the local Chern
# marker of Haldane-type Chern insulators, in the binary order and in the anti-mirror layout
# (the position operators and probes of the layout), the same values; a sublattice factor
# (native honeycomb with a Haldane NNN term) and none (the chernhex preset, converted).
module LayoutTopologyTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_hopping_2D!, chern_marker

const KW = (; method = :mcweeny, maxdim = 400, cutoff = 1e-12)

# the Haldane NNN term on a honeycomb with a sublattice factor: ±i t2 by the chirality
haldane_nnn(t2) = (dx, dy, fs, ts) -> begin
    ν = Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1, (1, -1, 1, 1) => -1,
             (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1)
    im * t2 * get(ν, (dx, dy, fs, ts), 0)
end

@testset "Chern marker in the anti-mirror layout" begin

@testset "honeycomb with a sublattice factor (Haldane, native build)" begin
    Hs = Dict{Symbol, TB.TBHamiltonian}()
    for layout in (:binary, :auto)
        H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout)
        add_onsite!(H, 0.1; sublat = 1); add_onsite!(H, -0.1; sublat = 2)
        add_hopping_2D!(H, haldane_nnn(0.25); Lx = 2, Ly = 2, nn = 2, tol = 1e-14)
        H.scale, H.center = 4.0, 0.0
        Hs[layout] = H
    end
    @test TB.site_layout(Hs[:auto]) isa TB.AntiMirrorLayout
    Cb = chern_marker(Hs[:binary]; KW...)
    Cl = chern_marker(Hs[:auto]; KW...)
    # the purification stops at its tolerance in each layout: agreement at that level
    # (tolerance policy, LAYOUT_PLAN §9.5)
    for uc in (1, 6, 11, 16)
        @test Cl(uc) ≈ Cb(uc) atol = 1e-5
    end
end

@testset "chernhex preset (no factor), converted" begin
    Hb = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.2, ms = 0.1); L = 4, Lx = 2)
    Hl = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.2, ms = 0.1); L = 4, Lx = 2, layout = :auto)
    Hl.scale, Hl.center = Hb.scale, Hb.center
    xf, yf = (i, _) -> Float64(mod(i, 4)), (i, _) -> Float64(div(i, 4))   # no geometry
    Cb = chern_marker(Hb, xf, yf; KW...)
    Cl = chern_marker(Hl, xf, yf; KW...)
    for uc in (1, 7, 16)
        @test Cl(uc) ≈ Cb(uc) atol = 1e-5
    end
end

@testset "valley operator and valley Chern marker (h-BN)" begin
    Hs = Dict{Symbol, TB.TBHamiltonian}()
    for layout in (:binary, :auto)
        H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout)
        add_onsite!(H, 0.4; sublat = 1); add_onsite!(H, -0.4; sublat = 2)   # gapped
        H.scale, H.center = 4.0, 0.0
        Hs[layout] = H
    end
    Hb, Hl = Hs[:binary], Hs[:auto]
    Vb = TB.get_valley_operator(Hb; cutoff = 1e-14)
    Vl = TB.get_valley_operator(Hl; cutoff = 1e-14)
    @test TB._label_matrix(Hl, Vl) ≈ TB._label_matrix(Hb, Vb) atol = 1e-10
    for valley in (:K, :K_prime)
        Cb = TB.valley_chern_marker(Hb; valley, KW...)
        Cl = TB.valley_chern_marker(Hl; valley, KW...)
        @test abs(Cb(6)) > 0.1                  # ±0.15 here: not a comparison of zeros
        for uc in (1, 6, 16)
            @test Cl(uc) ≈ Cb(uc) atol = 1e-5
        end
    end
end

@testset "spin, Nambu and layer factors are refused" begin
    H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
    TB.add_zeeman!(H, 0.2; direction = :z)
    @test_throws ArgumentError chern_marker(H, (i, _) -> 0.0, (i, _) -> 0.0; KW...)
end

end # testset

end # module LayoutTopologyTests
