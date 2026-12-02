# The non-Hermitian model terms and KPM in the anti-mirror layout (layout plan, phase A3):
# the complex on-site term, the loss profiles and add_loss! against the binary builds in
# label order (exact), and nh_spectrum_grid in its four modes (trace, basis probe, diagonal,
# stochastic with the same seed) against the binary run, at the tolerance policy's cutoff.
module LayoutNHTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra, Random
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_spin!, add_nh_onsite!, add_loss!,
                     loss_profile_mpo, nh_spectrum_grid

labmat(H, W = H.mpo) = TB._label_matrix(H, W)

function pair()
    Hb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    add_onsite!(Hb, n -> 0.2 * sin(1.1n))
    return Hb, TB.to_layout(Hb, :auto)
end

@testset "non-Hermitian terms and KPM in the anti-mirror layout" begin

@testset "terms in label order" begin
    Hb, Hl = pair()
    for v in (0.3im, n -> 0.1im * cos(0.7n) - 0.05, (ix, iy) -> 0.2im * (ix - iy))
        Bb, Bl = deepcopy(Hb), deepcopy(Hl)
        kw = v isa Function && applicable(v, 0, 0) ? (; Lx = 2) : (;)
        add_nh_onsite!(Bb, v; tol = 1e-14, kw...); add_nh_onsite!(Bl, v; tol = 1e-14, kw...)
        @test labmat(Bl) ≈ labmat(Bb) atol = 1e-10
    end
    f = n -> 0.05 * n
    for space in (:full, :position)
        @test labmat(Hl, loss_profile_mpo(Hl, f; space)) ≈ labmat(Hb, loss_profile_mpo(Hb, f; space)) atol = 1e-12
    end
    Bb, Bl = deepcopy(Hb), deepcopy(Hl)
    add_loss!(Bb, f; tol = 1e-14); add_loss!(Bl, f; tol = 1e-14)
    @test labmat(Bl) ≈ labmat(Bb) atol = 1e-10
    # the full-space profile reads the binary label of every site, spin included
    Sb = deepcopy(Hb); add_spin!(Sb)
    Sl = TB.to_layout(Sb, :auto)
    @test labmat(Sl, loss_profile_mpo(Sl, f)) ≈ labmat(Sb, loss_profile_mpo(Sb, f)) atol = 1e-12
    @test_throws ArgumentError loss_profile_mpo(Sl, f; space = :position)
    @test_throws ArgumentError add_nh_onsite!(Sl, 0.1im)
end

@testset "nh_spectrum_grid, mode = :$mode" for mode in (:scalar, :mps, :diag, :stochastic)
    Hb, Hl = pair()
    add_nh_onsite!(Hb, n -> 0.3im * (-1)^n; tol = 1e-14)
    add_nh_onsite!(Hl, n -> 0.3im * (-1)^n; tol = 1e-14)
    kw = (; scale = 6.0, mode, probe_site = 5, n_random = 3, maxdim = 400, cutoff = 1e-14)
    Random.seed!(11); rb = nh_spectrum_grid(Hb, (-1.0, 1.0), 2, (-0.2, 0.3), 2, 12; kw...)
    Random.seed!(11); rl = nh_spectrum_grid(Hl, (-1.0, 1.0), 2, (-0.2, 0.3), 2, 12; kw...)
    @test rl[3] ≈ rb[3] rtol = 1e-5
    mode === :diag && @test rl[4] ≈ rb[4] atol = 1e-6
end

@testset "probe modes need a position-only parent" begin
    Hb, _ = pair(); add_spin!(Hb)
    Sl = TB.to_layout(Hb, :auto)
    @test_throws ArgumentError nh_spectrum_grid(Sl, (-1.0, 1.0), 1, (0.0, 0.0), 1, 4;
                                                scale = 6.0, mode = :mps)
end

end # testset

end # module LayoutNHTests
