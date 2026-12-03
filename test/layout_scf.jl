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

# The residual histories compare at rtol 1e-5 with an absolute floor of 1e-6: a residual is the
# difference of two nearly equal profiles, so its relative accuracy is below theirs.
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
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5 atol = 1e-6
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
    staggered || @test Hl.aux.fused === nothing && TB.has_aux(Hl, :spin)   # separate centre sites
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
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5 atol = 1e-6
    @test prof(Hlu, rl.rho_up) ≈ prof(Hbu, rb.rho_up) atol = 1e-5
    @test prof(Hlu, rl.rho_dn) ≈ prof(Hbu, rb.rho_dn) atol = 1e-5
    @test diagof(rl.H_up, rl.density_up_mpo) ≈ diagof(rb.H_up, rb.density_up_mpo) atol = 1e-5
end

# the spin block the BdG loops work on (spin added to a copy when H has none)
spinblock(H) = TB._split_spin_channels(TB.has_aux(H, :spin) ? H : (Hc = deepcopy(H); add_spin!(Hc); Hc))[1]

@testset "s-wave: $name" for (name, build, hubbard) in (
        ("spinful square, pairing only", () -> (H = square(); add_spin!(H); H), false),
        ("spin × sublattice, attractive Hubbard", () -> begin
             H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
             add_onsite!(H, 0.2; sublat = 1); add_spin!(H); H
         end, true),
    )
    Hb = build(); Hl = TB.to_layout(Hb, :auto)
    # two iterations with Nambu, spin and sublattice at the centre (the Hartree feedback
    # included), on separate sites (the default; one fused q = 8 site was much slower)
    kw = (; mu = 0.3, scale = 6.0, max_scf_iter = hubbard ? 2 : 3, scf_tol = 1e-12, KW...)
    rb = hubbard ? TB.scf_swave_hubbard(Hb, 1.5; kw...) : TB.scf_swave_superconducting(Hb, 1.5; kw...)
    rl = hubbard ? TB.scf_swave_hubbard(Hl, 1.5; kw...) : TB.scf_swave_superconducting(Hl, 1.5; kw...)
    @test TB.site_layout(rl.ham) isa TB.AntiMirrorLayout && TB.has_aux(rl.ham, :nambu)
    hubbard && @test getfield(rl.ham, :aux).fused === nothing && TB.has_aux(rl.ham, :spin)   # 3 own sites
    Sb, Sl = spinblock(Hb), spinblock(Hl)
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5 atol = 1e-6
    @test prof(Sl, rl.delta_mps) ≈ prof(Sb, rb.delta_mps) atol = 1e-5
    @test prof(Sl, rl.anomalous_mps) ≈ prof(Sb, rb.anomalous_mps) atol = 1e-5
    if hubbard
        @test prof(Sl, rl.rho_up_mps) ≈ prof(Sb, rb.rho_up_mps) atol = 1e-5
        @test prof(Sl, rl.rho_dn_mps) ≈ prof(Sb, rb.rho_dn_mps) atol = 1e-5
    end
    # the BdG Hamiltonian of the last iteration and its density matrix, in label order
    @test TB._label_matrix(rl.ham) ≈ TB._label_matrix(rb.ham) atol = 1e-5
    @test diagof(rl.ham, rl.density_mpo) ≈ diagof(rb.ham, rb.density_mpo) atol = 1e-5
end

@testset "p-wave equal-spin: per-axis bonds" begin
    Hb = square(); Hl = TB.to_layout(Hb, :auto)
    Nx = 2^Hb.Lx
    kw = (; mu = 0.2, scale = 6.0, max_scf_iter = 3, scf_tol = 1e-12, KW...)
    # the pure-y bond is the binary distance 2^Lx (no row crossing): the same loop
    rb = TB.scf_pwave_equalspin(Hb, 1.2; distance = Nx, kw...)
    rl = TB.scf_pwave_equalspin(Hl, 1.2; distance = (0, 1), kw...)
    Sb, Sl = spinblock(Hb), spinblock(Hl)
    @test [h.rms_error for h in rl.history] ≈ [h.rms_error for h in rb.history] rtol = 1e-5 atol = 1e-6
    for f in (:delta_up_mps, :delta_dn_mps, :anomalous_up_mps, :anomalous_dn_mps)
        @test prof(Sl, getfield(rl, f)) ≈ prof(Sb, getfield(rb, f)) atol = 1e-5
    end
    @test TB._label_matrix(rl.ham) ≈ TB._label_matrix(rb.ham) atol = 1e-5
    # get_scf forwards the displacement in the layout
    rg = get_scf(Hl, 1.2, :pwave; distance = (0, 1), mu = 0.2, scale = 6.0, maxiters = 1,
                 tol = 1e-12, KW...)
    r1 = TB.scf_pwave_equalspin(Hb, 1.2; distance = Nx, merge(kw, (; max_scf_iter = 1))...)
    @test prof(Sl, rg.anomalous_up_mps) ≈ prof(Sb, r1.anomalous_up_mps) atol = 1e-5
    # an x bond stops at the row ends: the pairing against its dense definition
    Δ = n -> 0.1 + 0.02n
    δ = TB._layout_pairing_profile_mps(Δ, Sl; tol = 1e-14)
    P = TB._layout_pwave_bond_mpo(δ, Sl, (1, 0); maxdim = 100, cutoff = 1e-14)
    N = 2^Hl.L
    want = zeros(ComplexF64, N, N)
    for n in 0:N-1
        n % Nx + 1 < Nx || continue
        want[n + 1, n + 2] = Δ(n)          # ⟨n|P|n + x̂⟩ = Δ(n)
        want[n + 2, n + 1] = -Δ(n)         # ⟨n + x̂|P|n⟩ = −Δ(n)
    end
    @test TB._label_matrix(TB.TBHamiltonian(Sl; mpo = P)) ≈ want atol = 1e-12
end

@testset "BdG blocks with complex H0 and Δ (exact objects)" begin
    # complex H0 (the Haldane NNN term, Zeeman): the hole block −H*, and P† against Pᵀ
    nnn = (dx, dy, fs, ts) -> 0.25im * get(Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1,
            (1, -1, 1, 1) => -1, (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1),
            (dx, dy, fs, ts), 0)
    Hs = Dict{Symbol, TB.TBHamiltonian}()
    for layout in (:binary, :auto)
        H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout)
        TB.add_hopping_2D!(H, nnn; Lx = 2, Ly = 2, nn = 2, tol = 1e-14)
        add_zeeman!(H, 0.3; direction = :z)
        Hs[layout] = H
    end
    Sb, Sl = spinblock(Hs[:binary]), spinblock(Hs[:auto])
    Δ = 0.2 + 0.15im
    Bb = TB._bdg_from_pairing(Hs[:binary], TB.constant_mps(Sb.sites, Δ); mu = 0.1,
                              cutoff = 1e-14, maxdim = 400)
    Bl = TB._bdg_from_pairing(Hs[:auto], TB.constant_mps(Sl.sites, Δ); mu = 0.1,
                              cutoff = 1e-14, maxdim = 400)
    Mb, Ml = TB._label_matrix(Bb), TB._label_matrix(Bl)
    @test Ml ≈ Mb atol = 1e-10
    @test Ml ≈ Ml' atol = 1e-10                              # Hermitian
    @test norm(imag.(Mb)) > 0.1                              # complex: −H* and Δ* enter
    # a position-dependent complex Δ(n) and the equal-spin triplet bonds
    Qb = square(); add_spin!(Qb); Ql = TB.to_layout(Qb, :auto)
    Pb, Pl = spinblock(Qb), spinblock(Ql)
    f = n -> 0.1 + 0.02n + 0.05im * cos(n)
    δb = TB._pairing_profile_mps(f, Pb.L, Pb.sites; tol = 1e-14)
    δl = TB._layout_pairing_profile_mps(f, Pl; tol = 1e-14)
    @test TB._label_matrix(TB._bdg_from_pairing(Ql, δl; cutoff = 1e-14, maxdim = 400)) ≈
          TB._label_matrix(TB._bdg_from_pairing(Qb, δb; cutoff = 1e-14, maxdim = 400)) atol = 1e-10
    Nx = 2^Qb.Lx
    Tb = TB._triplet_equalspin_bdg(Qb, δb, -1.0 * δb; distance = Nx, cutoff = 1e-14, maxdim = 400)
    Tl = TB._triplet_equalspin_bdg(Ql, δl, -1.0 * δl; distance = (0, 1), cutoff = 1e-14, maxdim = 400)
    @test TB._label_matrix(Tl) ≈ TB._label_matrix(Tb) atol = 1e-10
end

@testset "refusals" begin
    Hl = TB.to_layout(get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2), :auto)
    # a kernel on the position sites needs a position-only H
    @test_throws ArgumentError get_scf(Hl, (i, j) -> 0.1, :cdw; interaction = :dense,
                                       scale = 6.0, maxiters = 1, KW...)
    # p-wave bonds act on the position sites; the layout needs a displacement (dx, dy)
    @test_throws ArgumentError TB.scf_pwave_equalspin(Hl, 1.0; distance = (1, 0),
                                                      max_scf_iter = 1, KW...)
    Hs = TB.to_layout(square(), :auto)
    @test_throws ArgumentError TB.scf_pwave_equalspin(Hs, 1.0; max_scf_iter = 1, KW...)
    @test_throws ArgumentError TB.scf_pwave_equalspin(Hs, 1.0; distance = 1, max_scf_iter = 1, KW...)
end

end # testset

end # module LayoutSCFTests
