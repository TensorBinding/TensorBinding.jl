# The self-consistent mean-field loops in the anti-mirror layout (layout plan, phase A3):
# the CDW loop with its local, dense and pair kernels, a stored kernel (add_interaction!),
# and the magnetic Hubbard loop on a spinful honeycomb (fused spin × sublattice), against
# the same calls on the binary Hamiltonian. Tight cutoffs, a fixed scale and a few
# iterations; the two layouts truncate differently, so results agree at the 1e-5 of the
# tolerance policy (LAYOUT_PLAN §9.5), the inputs built from labels exactly.
module LayoutSCFTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_spin!, add_zeeman!, get_scf,
                     scf_magnetic_hubbard, add_interaction!

# the tolerance policy (LAYOUT_PLAN §9.5): cutoff c = 1e-14, results at 100·√c = 1e-5
const KW = (; maxdim = 400, cutoff = 1e-14, purif_tol = 1e-10, purif_maxiter = 80,
            verbose = false)

# the profile of an MPS on the sites of H, dense in label order
prof(H, ψ) = TB._label_vector(ψ, getfield(H, :aux), TB._position_bits(H))
diagof(H, W) = vec(TB.layout_diagonal(H, W))

function square(; V = n -> 0.15 * sin(1.3n))
    H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    add_onsite!(H, V)
    return H
end

@testset "SCF loops in the anti-mirror layout" begin

@testset "CDW, $interaction" for (interaction, U, kw) in (
        (:local, 1.2, (;)),
        (:dense, (i, j) -> i == j ? 0.0 : 0.4 / (1 + abs(i - j)), (;)),
    )
    Hb = square(); Hl = TB.to_layout(Hb, :auto)
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout
    rb = get_scf(Hb, U, :cdw; interaction, scale = 6.0, maxiters = 4, tol = 1e-12, KW..., kw...)
    rl = get_scf(Hl, U, :cdw; interaction, scale = 6.0, maxiters = 4, tol = 1e-12, KW..., kw...)
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5
    @test diagof(rl.ham, rl.density_mpo) ≈ diagof(rb.ham, rb.density_mpo) atol = 1e-5
    @test prof(Hl, rl.density_mps) ≈ prof(Hb, rb.density_mps) atol = 1e-5
end

@testset "CDW pair kernel: per-axis displacements" begin
    Hb = square(); Hl = TB.to_layout(Hb, :auto)
    Nx = 2^Hb.Lx
    # the pure-y pair is the binary distance 2^Lx (no row crossing): the same loop
    rb = get_scf(Hb, 0.7, :cdw; interaction = :distance, distance = Nx, scale = 6.0,
                 maxiters = 3, tol = 1e-12, KW...)
    rl = get_scf(Hl, 0.7, :cdw; interaction = :distance, distance = (0, 1), scale = 6.0,
                 maxiters = 3, tol = 1e-12, KW...)
    @test diagof(rl.ham, rl.density_mpo) ≈ diagof(rb.ham, rb.density_mpo) atol = 1e-5
    # the x pairs stop at the row ends: the kernel against its dense definition
    w = n -> 0.5 + 0.1n
    K = TB._layout_pair_interaction_mpo(Hl, [(1, 0) => w, (0, 1) => 0.3]; maxdim = 100,
                                        cutoff = 1e-14)
    N, Ny = 2^Hl.L, 2^(Hl.L - Hl.Lx)
    want = zeros(N, N)
    for iy in 0:Ny-1, ix in 0:Nx-1
        n = ix + iy * Nx
        ix + 1 < Nx && (want[n + 2, n + 1] += w(n); want[n + 1, n + 2] += w(n))
        iy + 1 < Ny && (want[n + Nx + 1, n + 1] += 0.3; want[n + 1, n + Nx + 1] += 0.3)
    end
    Hpos = TB.TBHamiltonian(Hl; mpo = K)
    @test TB._label_matrix(Hpos) ≈ want atol = 1e-12
    @test_throws ArgumentError get_scf(Hl, 0.7, :cdw; interaction = :distance, distance = 1,
                                       scale = 6.0, maxiters = 1, KW...)
end

@testset "stored kernel (add_interaction!)" begin
    Hb = square(); Hl = TB.to_layout(Hb, :auto)
    V = (i, j) -> 0.3 * exp(-abs(i - j) / 2)
    add_interaction!(Hb, V); add_interaction!(Hl, V)
    @test TB._chain_sites(Hl.interaction_mpo) == [s for s in Hl.sites]
    Kb = TB.TBHamiltonian(Hb; mpo = Hb.interaction_mpo)
    Kl = TB.TBHamiltonian(Hl; mpo = Hl.interaction_mpo)
    @test TB._label_matrix(Kl) ≈ TB._label_matrix(Kb) atol = 1e-10
    rb = get_scf(Hb, :cdw; scale = 6.0, maxiters = 3, tol = 1e-12, KW...)
    rl = get_scf(Hl, :cdw; scale = 6.0, maxiters = 3, tol = 1e-12, KW...)
    @test diagof(rl.ham, rl.density_mpo) ≈ diagof(rb.ham, rb.density_mpo) atol = 1e-5
    # a kernel converted along with H (to_layout) is the one add_interaction! stores
    Hb2 = square(); add_interaction!(Hb2, V)
    Hl2 = TB.to_layout(Hb2, :auto)
    @test TB._label_matrix(TB.TBHamiltonian(Hl2; mpo = Hl2.interaction_mpo)) ≈
          TB._label_matrix(Kb) atol = 1e-10
end

@testset "magnetic Hubbard: $name" for (name, staggered) in
        (("spinful square, staggered start", true), ("spin × sublattice fused, given start", false))
    if staggered
        Hb = square(); add_spin!(Hb)
    else
        # staggered_magnetic_initial fails on a sublattice factor in the binary order too
        # (issues note): explicit uniform starts here
        Hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
        add_onsite!(Hb, 0.2; sublat = 1)
        add_spin!(Hb)
    end
    Hl = TB.to_layout(Hb, :auto)
    staggered || @test Hl.aux.fused !== nothing
    Hbu, _ = TB._split_spin_channels(Hb)
    Hlu, _ = TB._split_spin_channels(Hl)
    if staggered
        # the staggered start: the binary profile, exactly
        ub, db = TB.staggered_magnetic_initial(Hb)
        ul, dl = TB.staggered_magnetic_initial(Hl)
        @test prof(Hlu, ul) ≈ prof(Hbu, ub) atol = 1e-12
        @test prof(Hlu, dl) ≈ prof(Hbu, db) atol = 1e-12
        start_b, start_l = (;), (;)
    else
        start_b = (; initial_up = TB.constant_mps(Hbu.sites, 0.55),
                   initial_dn = TB.constant_mps(Hbu.sites, 0.45))
        start_l = (; initial_up = TB.constant_mps(Hlu.sites, 0.55),
                   initial_dn = TB.constant_mps(Hlu.sites, 0.45))
    end
    rb = scf_magnetic_hubbard(Hb, 2.5; scale = 6.0, max_scf_iter = 4, scf_tol = 1e-12,
                              start_b..., KW...)
    rl = scf_magnetic_hubbard(Hl, 2.5; scale = 6.0, max_scf_iter = 4, scf_tol = 1e-12,
                              start_l..., KW...)
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5
    @test prof(Hlu, rl.rho_up) ≈ prof(Hbu, rb.rho_up) atol = 1e-5
    @test prof(Hlu, rl.rho_dn) ≈ prof(Hbu, rb.rho_dn) atol = 1e-5
    @test diagof(rl.H_up, rl.density_up_mpo) ≈ diagof(rb.H_up, rb.density_up_mpo) atol = 1e-5
end

@testset "refusals" begin
    Hl = TB.to_layout(get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2), :auto)
    # a kernel on the position sites needs a position-only H
    @test_throws ArgumentError get_scf(Hl, (i, j) -> 0.1, :cdw; interaction = :dense,
                                       scale = 6.0, maxiters = 1, KW...)
    # the BdG channels are not ported yet: the layout guard
    @test_throws ArgumentError get_scf(Hl, 1.0, :swave; maxiters = 1, KW...)
end

end # testset

end # module LayoutSCFTests
