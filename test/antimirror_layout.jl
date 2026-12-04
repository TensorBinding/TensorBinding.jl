using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: get_Hamiltonian, add_onsite!, add_spin!, add_superconductivity!,
                     add_zeeman!, mcweeny_purify

# The anti-mirror layout of 2D registers (position_spaces/BitOrder.jl): y bits coarse→fine,
# the auxiliary sites (fused or not) in the middle, x bits fine→coarse. Every conversion is
# a permutation of the basis, so each check compares the dense matrix in the layout with the
# dense matrix of the binary order, rows and columns permuted label by label. The public
# names (to_antimirror, antimirror_state, …) are deprecated wrappers: the tests call their
# implementations (_to_antimirror, …), so that a run under --depwarn=error stays clean, and
# test/layout_register.jl pins the wrappers and their warnings.

const _TBa = TensorBinding
_dm(W) = _TBa._mpo_dense_matrix(W)

# Basis index (1-based, first site most significant) of the label (n, aux) in a site order.
# The layout's position sites are the binary ones with the layout tag: compared in the
# binary frame, so one function serves both orders.
function _am_index(sites, lay, n, aux)
    ix, iy = n & ((1 << lay.Lx) - 1), n >> lay.Lx
    ys, xs = _TBa._frame_site.(lay.ysites), _TBa._frame_site.(lay.xsites)
    k = 0
    for s in sites
        f = _TBa._frame_site(s)
        v = if f in ys
            (iy >> (lay.Ly - findfirst(==(f), ys))) & 1
        elseif f in xs
            (ix >> (findfirst(==(f), xs) - 1)) & 1
        elseif lay.fused !== nothing && s == lay.fused
            c = 0
            for (a, t) in zip(aux, lay.aux)
                c = c * dim(t) + (a - 1)
            end
            c
        else
            aux[findfirst(==(s), lay.aux)] - 1
        end
        k = k * dim(s) + v
    end
    return k + 1
end

_am_labels(lay) = [(n, Tuple(a)) for n in 0:(1 << (lay.Lx + lay.Ly)) - 1
                   for a in Iterators.product((1:dim(s) for s in lay.aux)...)]

function _am_perms(lay)
    labs = _am_labels(lay)
    pb = [_am_index(lay.binary_sites, lay, n, a) for (n, a) in labs]
    pa = [_am_index(lay.sites, lay, n, a) for (n, a) in labs]
    return labs, pb, pa
end

function _am_models()
    sq = get_Hamiltonian("square_2d", 1.0; L = 6, Lx = 3)
    add_onsite!(sq, n -> 0.1 * sin(1.7n))                  # breaks every symmetry of the grid
    hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, Ly = 2)
    add_onsite!(hb, 0.7; sublat = 1); add_onsite!(hb, -0.7; sublat = 2)
    hs = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, Ly = 2)
    add_onsite!(hs, 0.4; sublat = 1)
    add_zeeman!(hs, 0.3; direction = :x)                   # sublattice, then spin, behind
    hp = get_Hamiltonian("honeycomb", 1.0; L = 3, Lx = 2, Ly = 1)   # Lx ≠ Ly
    add_onsite!(hp, -0.3; sublat = 2)
    add_spin!(hp; position = :pre)                         # spin in front, sublattice behind
    add_zeeman!(hp, 0.2; direction = :x)
    bd = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    add_onsite!(bd, n -> 0.2 * cos(0.9n) - 0.5)
    add_zeeman!(bd, 0.25; direction = :y)
    add_superconductivity!(bd, 0.3)                        # Nambu and spin in front
    rc = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 3)  # 8 x 4 cells
    add_onsite!(rc, n -> 0.05n)
    return [("square 8x8", sq), ("h-BN 4x4", hb), ("honeycomb + spin", hs),
            ("honeycomb 4x2, spin in front", hp), ("BdG 4x4", bd), ("square 8x4", rc)]
end

@testset "anti-mirror layout (position_spaces/BitOrder.jl)" begin
    for (name, Hb) in _am_models(), fuse in (true, false)
        @testset "$name, fuse=$fuse" begin
            lay = _TBa.AntiMirrorLayout(Hb; fuse)
            # the binary sites with the layout tag (the same ids)
            @test _TBa._frame_site.(lay.ysites) == _TBa._pos_sites(Hb)[1:lay.Ly]
            @test _TBa._frame_site.(lay.xsites) == reverse(_TBa._pos_sites(Hb)[lay.Ly+1:end])
            @test all(_TBa._is_layout_site, [lay.ysites; lay.xsites])
            @test !any(_TBa._is_layout_site, lay.binary_sites)
            @test length(lay.sites) == lay.Lx + lay.Ly +
                  (lay.fused === nothing ? length(lay.aux) : 1)
            A = _dm(Hb.mpo)
            Wa = _TBa._to_antimirror(Hb.mpo, lay)
            B = _dm(Wa)
            labs, pb, pa = _am_perms(lay)
            @test B[pa, pa] ≈ A[pb, pb] atol = 1e-12
            # back to the binary order
            @test _dm(_TBa._from_antimirror(Wa, lay)) ≈ A atol = 1e-12
            # states and elements
            rng = MersenneTwister(7)
            for _ in 1:6
                i, j = rand(rng, eachindex(labs)), rand(rng, eachindex(labs))
                @test _TBa._antimirror_element(lay, Wa, labs[i], labs[j]) ≈ A[pb[i], pb[j]] atol = 1e-12
            end
            # the diagonal in label order, and a diagonal operator from values
            D = _TBa._antimirror_diagonal(lay, Wa)
            Q = size(D, 2)
            @test size(D) == (1 << (lay.Lx + lay.Ly), Q)
            for (i, (n, a)) in enumerate(labs)
                c = 1
                for (v, t) in zip(a, lay.aux)
                    c = (c - 1) * dim(t) + v
                end
                @test D[n+1, isempty(a) ? 1 : c] ≈ A[pb[i], pb[i]] atol = 1e-12
            end
            V = randn(MersenneTwister(3), size(D)...)
            @test _TBa._antimirror_diagonal(lay, _TBa._antimirror_diagonal_mpo(lay, V)) ≈ V atol = 1e-12
            # a product state of the layout is the basis vector of its label
            n, a = labs[end ÷ 2]
            ψ = _TBa._antimirror_state(lay, n; aux = a)
            @test inner(ψ', Wa, ψ) ≈ B[pa[end ÷ 2], pa[end ÷ 2]] atol = 1e-12
            # an MPS goes over with the same permutation
            φ = random_mps(MersenneTwister(5), lay.binary_sites; linkdims = 4)
            φa = _TBa._to_antimirror(φ, lay)
            for i in (1, length(labs) ÷ 3, length(labs))
                n, a = labs[i]
                @test inner(_TBa._antimirror_state(lay, n; aux = a), φa) ≈
                      inner(_TBa._basis_state_mps(pb[i] - 1, lay.binary_sites), φ) atol = 1e-12
            end
            @test _dm(_TBa._from_antimirror(_TBa._to_antimirror(Hb.mpo, lay), lay)) ≈ A atol = 1e-12
            @test maximum(linkdims(_TBa._to_antimirror(Hb.mpo, lay; maxdim = 2))) <= 2
        end
    end

    @testset "layout constructors" begin
        Hb = _am_models()[2][2]                                # h-BN, sublattice behind
        lay = _TBa.AntiMirrorLayout(Hb)
        lay2 = _TBa.AntiMirrorLayout(Hb.sites, Hb.Lx, [aux_index(Hb, :sublattice)])
        @test lay2.sites == lay.sites && lay2.xsites == lay.xsites
        # a register whose non-auxiliary sites are not its L position bits is refused
        extra = _TBa.TBHamiltonian(Hb; sites = [Hb.sites; Index(2, "Qubit,Site,extra")])
        @test_throws ArgumentError _TBa.AntiMirrorLayout(extra)
    end

    @testset "TBHamiltonian in the AntiMirrorSpace" begin
        for (name, Hb) in _am_models()
            Ha = _TBa._to_antimirror(Hb)
            @test Ha.position_space isa _TBa.AntiMirrorSpace
            @test Ha.scale == Hb.scale && Ha.L == Hb.L && Ha.Lx == Hb.Lx
            Hb2 = _TBa._from_antimirror(Ha)
            @test Hb2.position_space isa _TBa.BinaryPositionSpace
            @test Hb2.sites == Hb.sites
            @test (aux_index(Hb2, :spin), aux_index(Hb2, :nambu), aux_index(Hb2, :layer), aux_index(Hb2, :sublattice), Hb2.aux_side) ==
                  (aux_index(Hb, :spin), aux_index(Hb, :nambu), aux_index(Hb, :layer), aux_index(Hb, :sublattice), Hb.aux_side)
            @test _dm(Hb2.mpo) ≈ _dm(Hb.mpo) atol = 1e-12
            # APIs that read labels off the site order refuse it: the older guard and the new
            # one, whose message names the site order
            @test_throws ArgumentError add_onsite!(Ha, 0.1)
            @test_throws ArgumentError _TBa.AntiMirrorLayout(Ha)
            err = try _TBa._pos_sites(Ha); nothing catch e; e end
            @test err isa ArgumentError && occursin("binary site order", err.msg)
            if length(Ha.sites) != Ha.L                         # with auxiliary sites
                @test_throws ArgumentError _TBa.probe_state(Ha, 1)
                @test_throws ArgumentError _TBa._ldos_make_psi0(Ha, 1, 1, 1, 1, 1)
                @test_throws ArgumentError _TBa.get_ldos_spatial(Ha, 10, [0.0]; num_x = 2)
            end
            @test !_TBa._is_exciton_register(Ha)
            # the purifications are layout-agnostic and accept it
            @test _TBa.purification_initial_guess(Ha; cutoff = 1e-12) isa MPO
        end
        # position-only: the physical site states are those of the layout
        Hb = first(_am_models())[2]
        Ha = _TBa._to_antimirror(Hb)
        for (x, y) in ((1, 2), (5, 13), (64, 63), (17, 17))
            @test inner(_TBa.physical_site_state(Ha, x)', Ha.mpo, _TBa.physical_site_state(Ha, y)) ≈
                  inner(_TBa.physical_site_state(Hb, x)', Hb.mpo, _TBa.physical_site_state(Hb, y)) atol = 1e-12
        end
        @test _dm(_TBa.physical_projector(Ha)) ≈ I
    end

    @testset "purification in the layout gives the binary density" begin
        Hb = get_Hamiltonian("honeycomb", 1.0; L = 6, Lx = 3, Ly = 3)
        add_onsite!(Hb, 1.0; sublat = 1); add_onsite!(Hb, -1.0; sublat = 2)
        lay = _TBa.AntiMirrorLayout(Hb)
        E, U = eigen(Hermitian(_dm(Hb.mpo)))
        P = U[:, E .< 0] * U[:, E .< 0]'
        Wa = _TBa._to_antimirror(Hb.mpo, lay)
        ρ0 = _TBa.purification_initial_guess(Wa, 4.0, lay.sites; maxdim = 400, cutoff = 1e-14)
        ρ = mcweeny_purify(ρ0; maxiters = 60, maxdim = 400, cutoff = 1e-14, tol = 1e-10)
        labs, pb, pa = _am_perms(lay)
        D = _TBa._antimirror_diagonal(lay, ρ)
        @test maximum(abs(D[n+1, a[1]] - real(P[pb[i], pb[i]])) for (i, (n, a)) in enumerate(labs)) < 1e-6
    end

    @testset "large registers keep single-element terms" begin
        # honeycomb with 2^14 x 2^14 cells: the bond across the middle of the x axis is one
        # matrix element per row and must survive the swaps; the round-off of the builder's
        # sums must not inflate the bonds (bond 3 on the reversed x block). Built at a tight
        # cutoff: at this size the builder's default (1e-8) loses the row breaks (the
        # row-wrap hop comes out 0.998, ‖ΔH‖/‖H‖ = 4.5e-3), which shows here as bond 5.
        L = 28
        Hb = _TBa.TBHamiltonian(_TBa.honeycomb_sublattice_hamiltonian(14, 14, 1.0; cutoff = 1e-12);
                                Lx = 14)
        lay = _TBa.AntiMirrorLayout(Hb)
        Wa = _TBa._to_antimirror(Hb.mpo, lay)
        @test maximum(linkdims(Wa)[lay.Ly+1:end]) <= 3
        @test maximum(linkdims(Wa)) <= maximum(linkdims(Hb.mpo))
        Nx = 1 << 14
        n1 = (Nx ÷ 2 - 1) + 5 * Nx          # x = Nx/2 − 1 on row 5
        n2 = n1 + 1                         # x = Nx/2 on the same row: the middle x bond
        b(n, s) = TensorBinding._basis_state_mps(
            (n << 1) + (s - 1), Hb.sites)    # binary order: position bits, then sublattice
        elem_b = inner(b(n1, 2)', Hb.mpo, b(n2, 1))
        elem_a = _TBa._antimirror_element(lay, Wa, (n1, (2,)), (n2, (1,)))
        @test abs(elem_b) > 0.5
        @test elem_a ≈ elem_b atol = 1e-10
    end
end
