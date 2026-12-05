# The default layout of the builders (layout plan, phase B0): the switch
# TensorBinding._DEFAULT_LAYOUT read by get_Hamiltonian, the lattice builders, the stacked and
# the twisted builders when no `layout` keyword is given; what `:auto` gives every registry
# model and builder (with the fallbacks where a model has no other layout); the internal
# builds that stay binary whatever the default; and `show`, which names a layout only when
# it is not the default one. Every Hamiltonian is compared with its binary build in label
# order. The switch is restored after each use.
module LayoutDefaultTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra, Random
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_spin!, get_scf, site_layout, to_layout,
                     BinaryLayout, ChainLayout, AntiMirrorLayout

labmat(H) = TB._label_matrix(H, H.mpo)
relerr(A, B) = norm(A - B) / max(norm(B), eps())
# the same MPO, tensor by tensor (same site and link indices)
same_mpo(A, B) = length(A) == length(B) && all(norm(A[i] - B[i]) == 0 for i in eachindex(A))
seedall(n) = (Random.seed!(n); Random.seed!(ITensors.index_id_rng(), n); nothing)

# f() with the default layout set to v, restored afterwards
function with_default(f, v)
    old = TB._DEFAULT_LAYOUT[]
    TB._DEFAULT_LAYOUT[] = v
    try
        return f()
    finally
        TB._DEFAULT_LAYOUT[] = old
    end
end

@testset "the default layout of the builders" begin

    @testset "the switch" begin
        d = TB._DEFAULT_LAYOUT[]        # the run's (runtests.jl includes this file at :binary)
        @test d in (:binary, :auto)
        @test TB._default_layout() === d
        @test with_default(TB._default_layout, :auto) === :auto
        @test with_default(TB._default_layout, :binary) === :binary
        @test TB._with_default_layout(TB._default_layout, :auto) === :auto
        @test_throws ArgumentError with_default(TB._default_layout, :antimirror)
        @test_throws ArgumentError with_default(() -> get_Hamiltonian("chain_1d", 1.0; L = 3), :chain)
        @test_throws ArgumentError TB._with_default_layout(() -> nothing, :chain)
        @test TB._DEFAULT_LAYOUT[] === d                # restored after the errors
    end

    rs4 = TB.honeycomb_positions(4)
    # (name, params, keywords, the layout :auto gives, tolerance against the binary build)
    cases = [
        ("chain_1d", 1.0, (; L = 4), ChainLayout, 1e-12),
        ("uniform", 1.0, (; L = 4), ChainLayout, 1e-12),
        ("ssh", (t = 1.0, d = 0.3), (; L = 4), ChainLayout, 1e-12),
        ("aah", (V = 2.0, phi = 0.0, t = 1.0), (; L = 4), ChainLayout, 1e-12),
        ("custom", (i, j) -> abs(i - j) == 1 ? 1.0 : 0.0, (; L = 4, scale = 2.5), ChainLayout, 1e-12),
        ("ssh_sublattice", (t = 1.0, d = 0.3), (; L = 3), ChainLayout, 1e-12),
        ("haldane", (t2 = 0.2, phi = pi / 2, M = 0.0), (; L = 4, rs = rs4), ChainLayout, 1e-12),
        ("fibonacci", (A = 1.0, B = 2.0), (; L = 6), BinaryLayout, 0.0),
        ("metallic_mean", (A = 1.0, B = 2.0), (; L = 5, m = 2), BinaryLayout, 0.0),
        ("kbonacci", (A = 0.64, B = 0.8, C = 1.0), (; L = 6, k = 3), BinaryLayout, 0.0),
        ("square_2d", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("hex_2d", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("triangular_2d", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("triangular_bravais", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("chern8", (V = 1.0, t = 1.0), (; L = 6, Lx = 3), AntiMirrorLayout, 1e-3),   # compressed in the layout (below)
        ("chernhex", (t = 1.0, t2 = 0.2, ms = 0.0), (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("qc2dsquare", 1.0, (; L = 6, Lx = 3), AntiMirrorLayout, 1e-3),
        ("kagome", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("lieb", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("honeycomb", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("honeycomb_nnn", (t = 1.0, t2 = 0.1), (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("dice", 1.0, (; L = 4, Lx = 2), AntiMirrorLayout, 1e-12),
        ("square_2d", 1.0, (; L = 3, Lx = 3), ChainLayout, 1e-12),     # Ly = 0
        ("square_2d", 1.0, (; L = 3, Lx = 0), ChainLayout, 1e-12),     # Lx = 0
    ]

    @testset "get_Hamiltonian(\"$g\"; $(Base.structdiff(kw, (; rs = 0))))" for (g, p, kw, lay, tol) in cases
        # an explicit `layout = :binary` wins over the :auto default (the multi-atom lattices
        # ignored it after the flip: _build_sublattice called its builder at the default)
        seedall(7); Hk = with_default(() -> get_Hamiltonian(g, p; kw..., layout = :binary), :auto)
        seedall(7); Hb = with_default(() -> get_Hamiltonian(g, p; kw...), :binary)
        # the binary default is the explicit binary build, bit for bit
        @test site_layout(Hb) isa BinaryLayout
        @test Hb.sites == Hk.sites && same_mpo(Hb.mpo, Hk.mpo) && Hb.scale == Hk.scale
        # the :auto default is the explicit :auto build, in the expected layout
        seedall(7); Ha = with_default(() -> get_Hamiltonian(g, p; kw...), :auto)
        seedall(7); He = get_Hamiltonian(g, p; kw..., layout = :auto)
        @test site_layout(Ha) isa lay
        @test typeof(site_layout(He)) == typeof(site_layout(Ha)) && Ha.sites == He.sites
        if lay === BinaryLayout          # the projected spaces: the binary build itself
            @test Ha.sites == Hb.sites && same_mpo(Ha.mpo, Hb.mpo)
        else
            @test relerr(labmat(Ha), labmat(Hb)) <= tol
        end
    end

    # The same with ref_sites, which the projected spaces reject: the explicit binary build at
    # the :auto default is the binary build on those sites.
    @testset "layout = :binary with ref_sites at the :auto default: $g" for (g, p, kw, lay, tol) in cases
        g in ("fibonacci", "metallic_mean", "kbonacci") && continue
        rs = siteinds("Qubit", kw.L)
        seedall(7); Hk = with_default(() -> get_Hamiltonian(g, p; kw..., layout = :binary, ref_sites = rs), :auto)
        seedall(7); Hb = with_default(() -> get_Hamiltonian(g, p; kw..., ref_sites = rs), :binary)
        @test site_layout(Hk) isa BinaryLayout
        @test Hk.sites == Hb.sites && same_mpo(Hk.mpo, Hb.mpo)
        @test all(s -> s in Hk.sites, rs)
    end

    # The presets whose builders compress the exact automaton (plane-wave fields): in another
    # layout they are built exact, converted exactly and compressed there once, at the
    # cutoff the binary build ends at. Converting the compressed binary build instead kept
    # its truncation noise (about twice the bonds at 2^10 × 2^10, Fable review of B, F4).
    @testset "compressed presets: $g in the layout" for (g, p) in (("chern8", (V = 1.0, t = 1.0)),
                                                                   ("qc2dsquare", 1.0))
        L, Lx = 10, 5
        seedall(9); He = TB._build_preset(g, p, L, 2^L, nothing; Lx, Ly = L - Lx, _exact = true)
        seedall(9); Hb = get_Hamiltonian(g, p; L, Lx, layout = :binary)
        seedall(9); Ha = get_Hamiltonian(g, p; L, Lx, layout = :auto)
        @test site_layout(Ha) isa AntiMirrorLayout
        cut = TB._sum_cutoff(2.0^L)            # the presets' default (core/MPOTools.jl §7)
        @test maxlinkdim(Ha.mpo) <= maxlinkdim(to_layout(Hb, :auto; cutoff = cut).mpo)
        @test maxlinkdim(Ha.mpo) <= maxlinkdim(to_layout(Hb, :auto).mpo)
        Me = labmat(He)
        eb, ea = relerr(labmat(Hb), Me), relerr(labmat(Ha), Me)
        @test ea <= 2 * eb + 1e-12          # one truncation of the exact operator
        # a given tol truncates further, as in the binary build
        seedall(9); Ht = get_Hamiltonian(g, p; L, Lx, layout = :auto, tol = 1e-4)
        @test maxlinkdim(Ht.mpo) <= maxlinkdim(Ha.mpo)
        @test relerr(labmat(Ht), Me) <= 1e-1
        # a `cutoff` in the params is the builder's, in the layout too (it was overwritten by
        # the default there): a looser one compresses further, `nothing` keeps it exact
        pn = p isa NamedTuple ? p : (; t = p)
        seedall(9); Hbc = get_Hamiltonian(g, merge(pn, (; cutoff = 1e-4)); L, Lx, layout = :binary)
        seedall(9); Hac = get_Hamiltonian(g, merge(pn, (; cutoff = 1e-4)); L, Lx, layout = :auto)
        @test maxlinkdim(Hac.mpo) < maxlinkdim(Ha.mpo)
        @test relerr(labmat(Hac), Me) <= 2 * relerr(labmat(Hbc), Me) + 1e-12
        @test relerr(labmat(Hac), Me) > 10 * ea            # not the default compression
        seedall(9); Han = get_Hamiltonian(g, merge(pn, (; cutoff = nothing)); L, Lx, layout = :auto)
        @test relerr(labmat(Han), Me) <= 1e-12
        @test maxlinkdim(Han.mpo) >= maxlinkdim(Ha.mpo)
    end

    @testset "explicit layouts still error where a model has none" begin
        @test_throws ArgumentError get_Hamiltonian("fibonacci", (A = 1.0, B = 2.0); L = 6, layout = :chain)
        @test_throws ArgumentError get_Hamiltonian("haldane", (t2 = 0.2, phi = pi / 2, M = 0.0);
                                                   L = 4, rs = rs4, layout = :antimirror)
        @test site_layout(get_Hamiltonian("haldane", (t2 = 0.2, phi = pi / 2, M = 0.0);
                                          L = 4, rs = rs4, layout = :chain)) isa ChainLayout
    end

    # (name, builder of a given layout keyword or the default, the layout :auto gives, tolerance)
    builders = [
        ("kagome_hamiltonian", kw -> TB.kagome_hamiltonian(2, 2; kw...), AntiMirrorLayout, 1e-12),
        ("lieb_hamiltonian", kw -> TB.lieb_hamiltonian(2, 2; kw...), AntiMirrorLayout, 1e-12),
        ("honeycomb_sublattice_hamiltonian",
         kw -> TB.honeycomb_sublattice_hamiltonian(2, 2; kw...), AntiMirrorLayout, 1e-12),
        ("honeycomb_nnn_hamiltonian",
         kw -> TB.honeycomb_nnn_hamiltonian(2, 2, 1.0, 0.1; kw...), AntiMirrorLayout, 1e-12),
        ("dice_hamiltonian", kw -> TB.dice_hamiltonian(2, 2; kw...), AntiMirrorLayout, 1e-12),
        ("ssh_sublattice_hamiltonian",
         kw -> TB.ssh_sublattice_hamiltonian(3, 1.0, 0.3; kw...), ChainLayout, 1e-12),
        ("bilayer :square", kw -> TB.bilayer_hamiltonian(:square, 2, 2; kw...), AntiMirrorLayout, 1e-10),
        ("bilayer :honeycomb Bernal",
         kw -> TB.bilayer_hamiltonian(:honeycomb, 2, 2; stacking = :Bernal, kw...), AntiMirrorLayout, 1e-10),
        # the explicit-sublattice monolayer is built binary whatever the default (it maps its
        # sites by position): with the anti-mirror one it came out wrong without an error
        ("bilayer :honeycomb, sublattice",
         kw -> TB.bilayer_hamiltonian(:honeycomb, 2, 2; sublattice = true, stacking = :Bernal, kw...),
         AntiMirrorLayout, 1e-10),
        ("multilayer :honeycomb, sublattice",
         kw -> TB.multilayer_hamiltonian(:honeycomb, 2, 2, 3; sublattice = true, kw...), AntiMirrorLayout, 1e-10),
        ("multilayer :triangular", kw -> TB.multilayer_hamiltonian(:triangular, 2, 2, 3; kw...),
         AntiMirrorLayout, 1e-10),
        # converted at the build cutoff (1e-8): at 2×2 cells the two orders differ by ~5e-5
        ("twisted_bilayer :honeycomb",
         kw -> TB.twisted_bilayer_hamiltonian(:honeycomb, 2, 2, 5.0; kw...), AntiMirrorLayout, 1e-4),
    ]

    @testset "$name" for (name, f, lay, tol) in builders
        seedall(3); Hk = f((; layout = :binary))
        seedall(3); Hb = with_default(() -> f((;)), :binary)
        @test site_layout(Hb) isa BinaryLayout
        @test Hb.sites == Hk.sites && relerr(labmat(Hb), labmat(Hk)) == 0
        seedall(3); Ha = with_default(() -> f((;)), :auto)
        @test site_layout(Ha) isa lay
        @test relerr(labmat(Ha), labmat(Hb)) <= tol
    end

    @testset "internal builds stay binary under the :auto default" begin
        U = d -> -1.0 / (1 + d)          # the e-h interaction of the distance
        for (g, kw) in (("chain_1d", (; L = 3)), ("square_2d", (; L = 2, Lx = 1)))
            seedall(5); Eb = TB.exciton_hamiltonian(g, 1.0, U; kw...)
            seedall(5); Ea = with_default(() -> TB.exciton_hamiltonian(g, 1.0, U; kw...), :auto)
            @test site_layout(Ea) isa BinaryLayout
            @test Ea.sites == Eb.sites && same_mpo(Ea.mpo, Eb.mpo)
        end
        # an explicit layout is passed on, and refused by the two-particle register
        @test_throws ArgumentError TB.exciton_hamiltonian("square_2d", 1.0, U; L = 2, Lx = 1,
                                                          layout = :auto)
        # the register of a chain-layout H_c is labelled binary
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
        Hv = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
        @test site_layout(TB.exciton_hamiltonian(Hc, Hv, U)) isa BinaryLayout
        Tj = with_default(() -> TB.tjunction_hamiltonian(4, 1.0, 0.5), :auto)
        @test site_layout(Tj) isa BinaryLayout
        # the s-wave SCF prepends its BdG sites: the result is labelled binary, as its order is
        H = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
        add_spin!(H)
        r = get_scf(H, 1.5, :swave; maxiters = 1, verbose = false, cutoff = 1e-12, maxdim = 200)
        @test site_layout(r.ham) isa BinaryLayout && r.ham.aux_side === :pre
    end

    # 0.3.0 (the user's decision of 4 Dec): a factor added in another layout sits elsewhere
    # than in v0.2, and code reading H.sites by position would not notice; one warning per
    # session says so (each @test_logs has its own logger, so it shows here every time)
    @testset "a spin or Nambu factor added in another layout warns where it sits" begin
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
        @test_logs (:warn, r"spin factor added to a Hamiltonian in the chain layout sits after the position bits") add_spin!(Hc)
        @test_logs (:warn, r"nambu factor .* chain layout") match_mode = :any TB.add_superconductivity!(Hc, 0.2)
        Ha = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
        @test_logs (:warn, r"spin factor .* anti-mirror layout sits at the centre") add_spin!(Ha)
        @test_logs (:warn, r"nambu factor") match_mode = :any TB.add_superconductivity!(Ha, 0.2)
        Hz = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
        @test_logs (:warn, r"spin factor") match_mode = :any TB.add_zeeman!(Hz, 0.1; direction = :z)
        Hb = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
        @test_logs add_spin!(Hb)                                     # binary: silent
        @test_logs add_spin!(Hc)                                     # already spinful: silent
    end

    @testset "the redirect of spinless s-wave pairing says so" begin
        H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
        @test_logs (:info, r"forbidden for spinless fermions") match_mode = :any begin
            TB.add_superconductivity!(H, 0.2; pairing = :px)
        end
    end

    @testset "show names a layout only when it is not the default one" begin
        shows(H) = sprint(show, H)
        Hb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
        Ha = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 4, layout = :auto)
        Hf = get_Hamiltonian("fibonacci", (A = 1.0, B = 2.0); L = 6)
        Hs = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout = :binary)
        add_spin!(Hs)                                  # spin × sublattice: two factors to fuse
        Hfu = to_layout(Hs, AntiMirrorLayout(Hs; fuse = true))
        # the binary default: as in v0.2 for a binary H, the layout of any other
        @test !occursin("layout", shows(Hb))
        @test occursin("layout: anti-mirror", shows(Ha))
        @test occursin("layout: chain", shows(Hc))
        # the :auto default: what :auto gives prints nothing, anything else is named
        with_default(:auto) do
            @test !occursin("layout", shows(Ha))
            @test !occursin("layout", shows(Hc))
            @test !occursin("layout", shows(Hf))                 # a projected space stays binary
            @test occursin("layout: binary", shows(Hb))
            @test !occursin("layout", shows(to_layout(Hs, :auto)))
        end
        @test occursin("fused", with_default(() -> shows(Hfu), :auto))
    end
end

end # module
