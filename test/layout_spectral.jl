# The KPM spectral methods in the anti-mirror layout (layout plan, phase A3;
# solvers/kpm/layout_kpm.jl): the spatial LDOS (MPS and MPO modes, sublattice resolved and
# averaged, single sectors), the online LDOS and the stochastic and trace DOS of
# Hamiltonians with fused auxiliary factors, against the same calls on the binary
# Hamiltonian. Exact recursions (small registers, a tight cutoff and a high bond cap), so
# the two layouts agree to rounding; the per-axis QFT against analytic torus bands.
module LayoutSpectralTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_zeeman!, add_soc!, add_superconductivity!,
                     get_ldos_spatial, get_ldos_online, get_dos_stochastic, get_dos_trace

const KW = (; cutoff = 1e-14, maxdim = 600)
const ω = [-1.3, -0.2, 0.6]

function models()
    hc = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)            # spin × sublattice
    add_zeeman!(hc, 0.3; direction = :x); add_soc!(hc, 0.1; type = :ising)
    sq = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)            # Nambu × spin
    add_zeeman!(sq, 0.25; direction = :x); add_superconductivity!(sq, 0.3)
    kg = get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2)               # spin × sublattice, q = 6
    add_zeeman!(kg, 0.2; direction = :y)
    out = Pair{String, TB.TBHamiltonian}["honeycomb × spin" => hc, "BdG × spin" => sq,
                                        "kagome × spin" => kg]
    for (_, H) in out
        H.scale, H.center = 5.0, 0.0
    end
    return out
end

@testset "KPM spectral methods in the anti-mirror layout" begin

@testset "$name" for (name, Hb) in models()
    Hl = TB.to_layout(Hb, :auto)
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && Hl.aux.fused !== nothing
    @test Hl.scale == Hb.scale
    for mode in (:mps, :mpo)
        @test get_ldos_spatial(Hl, 12, ω; mode, KW...) ≈ get_ldos_spatial(Hb, 12, ω; mode, KW...) atol = 1e-9
    end
    # one spin sector, and the sublattice averaged (grouped sampling)
    @test get_ldos_spatial(Hl, 12, ω; mode = :mps, proj_s = 2, KW...) ≈
          get_ldos_spatial(Hb, 12, ω; mode = :mps, proj_s = 2, KW...) atol = 1e-9
    @test get_ldos_spatial(Hl, 12, ω; mode = :mpo, proj_s = 1, KW...) ≈
          get_ldos_spatial(Hb, 12, ω; mode = :mpo, proj_s = 1, KW...) atol = 1e-9
    @test get_ldos_online(Hl, 12, 5, ω; KW...) ≈ get_ldos_online(Hb, 12, 5, ω; KW...) atol = 1e-9
    @test get_ldos_online(Hl, 12, 5, ω; spin_proj = true, proj_s = 1, KW...) ≈
          get_ldos_online(Hb, 12, 5, ω; spin_proj = true, proj_s = 1, KW...) atol = 1e-9
    # the stochastic DOS with projected sectors: the same probes (same seed) in both layouts
    @test get_dos_stochastic(Hl, 12, ω; N_sample = 6, spin_proj = true, KW...) ≈
          get_dos_stochastic(Hb, 12, ω; N_sample = 6, spin_proj = true, KW...) atol = 1e-9
    @test get_dos_trace(Hl, 12, ω; KW...) ≈ get_dos_trace(Hb, 12, ω; KW...) atol = 1e-9
end

@testset "2D momentum diagonal: per-axis QFT on a torus" begin
    for (Lx, Ly) in ((3, 2), (2, 3))
        Hs = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, layout = :auto)
        tx, ty, sx, sy = 0.7, 0.4, 0.3, -0.15
        Sx = TB.axis_shift_mpo(Hs, 1, 0; boundary = :torus)
        Sy = TB.axis_shift_mpo(Hs, 0, 1; boundary = :torus)
        adj = TB.shift_adjoint_mpo
        terms = [tx * Sx, tx * adj(Sx), ty * Sy, ty * adj(Sy), (im * sx) * Sx, (-im * sx) * adj(Sx),
                 (im * sy) * Sy, (-im * sy) * adj(Sy)]
        W = TB.aux_embed(foldl((a, b) -> +(a, b; cutoff = 1e-14), terms), Hs)
        d = TB.layout_kspace_diagonal(Hs, W; tol = 1e-14, maxdim = 400)
        Nx, Ny = 2^Lx, 2^Ly
        # the sign convention of conjugate_by_qft (a 1D chain gives 2t cos k − 2s sin k)
        want = [2tx * cos(2π * mx / Nx) + 2ty * cos(2π * my / Ny) -
                2sx * sin(2π * mx / Nx) - 2sy * sin(2π * my / Ny) for my in 0:Ny-1 for mx in 0:Nx-1]
        @test vec(d) ≈ want atol = 1e-12
    end
end

end # testset

end # module LayoutSpectralTests
