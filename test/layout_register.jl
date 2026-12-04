# The auxiliary register, the site layouts and the register primitives (core/Register.jl,
# core/AuxPrimitives.jl, the to_layout section of position_spaces/BitOrder.jl).
#
# The gate of the layout plan's phase A1: every primitive against the v0.2 function it
# replaces, dense, on every model with two or more auxiliary factors (BdG × spin, sublattice
# × spin both ways round, layer × sublattice, kagome × spin with q = 6, BdG × spin ×
# sublattice with q = 8, factors added :pre and :post), in the binary layout (factors on
# their own sites) and in the anti-mirror layout (factors fused at the centre), all sectors
# and the off-diagonal blocks. Dense comparisons are in label order (`_label_matrix`), so a
# result in any layout is compared with the binary reference as the same matrix.
module LayoutRegisterTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: TBHamiltonian, get_Hamiltonian, add_spin!, add_zeeman!,
                     add_superconductivity!, add_soc!

labmat(H::TBHamiltonian, W = H.mpo) = TB._label_matrix(H, W)
labmat(W::MPO, reg, bits) = TB._label_matrix(W, reg, bits)
isclose(A, B; tol = 1e-11) = norm(A - B) <= tol * max(1.0, norm(B))

const σx = ComplexF64[0 1; 1 0]
const σy = ComplexF64[0 -im; im 0]
const σz = ComplexF64[1 0; 0 -1]

# The models: binary Hamiltonians with two or more auxiliary factors, on 4 × 4 cells.
sq() = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
hc() = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
const MODELS = [
    "BdG×spin, :pre" => () -> (H = sq(); add_zeeman!(H, 0.3; direction = :x);
                               add_superconductivity!(H, 0.2); H),
    "BdG×spin, :post" => () -> (H = sq(); add_zeeman!(H, 0.3; direction = :y, position = :post);
                                add_superconductivity!(H, 0.2; position = :post); H),
    "sublattice×spin, spin :post" => () -> (H = hc(); add_zeeman!(H, 0.2; direction = :x);
                                            add_soc!(H, 0.1; type = :ising); H),
    "sublattice×spin, spin :pre" => () -> (H = hc(); add_zeeman!(H, 0.2; direction = :y,
                                                                 position = :pre); H),
    "layer×sublattice (bilayer)" => () -> TB.bilayer_hamiltonian(:honeycomb, 2, 2;
                                                                 sublattice = true, t_inter = 0.3),
    "kagome×spin (q = 6)" => () -> (H = get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2);
                                    add_zeeman!(H, 0.25; direction = :x); H),
    "BdG×spin×sublattice (q = 8), :post" => () -> (H = hc(); add_zeeman!(H, 0.3; direction = :x);
                                                    add_superconductivity!(H, 0.2); H),
    "BdG×spin×sublattice (q = 8), :pre" => () -> (H = hc();
                                                   add_zeeman!(H, 0.3; direction = :x, position = :pre);
                                                   add_superconductivity!(H, 0.2; position = :pre); H),
    # Lx ≠ Ly, so that a mix-up of the x and y bits cannot pass: 8 × 4 and 4 × 8 cells, with
    # complex amplitudes (a transpose or a conjugation shows) on a non-symmetric lattice
    "spin×sublattice, 8 × 4 honeycomb, complex t" =>
        () -> (H = get_Hamiltonian("honeycomb", 0.8 + 0.3im; L = 5, Lx = 3);
               add_zeeman!(H, 0.2; direction = :y); add_soc!(H, 0.1; type = :ising); H),
    "BdG×spin, 4 × 8 square" =>
        () -> (H = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 2);
               add_onsite!(H, collect(range(-0.5, 0.5; length = 32)));
               add_zeeman!(H, 0.3; direction = :x); add_superconductivity!(H, 0.2); H),
]

factors(H) = TB._reg_factors(H.aux)
pos_bits(H) = TB._position_bits(H)
without(reg, fs...) = foldl((r, f) -> TB._reg_set_own(r, f, nothing), fs; init = reg)

@testset "auxiliary register and site layouts" begin

# Calls `old()` expecting the deprecation warning `pattern` and returns its result; under
# --depwarn=error checks that it throws and returns `nothing` (as test/deprecations.jl).
function deprecated_layout_call(old, pattern)
    if Base.JLOptions().depwarn == 2
        @test_throws ErrorException old()
        return nothing
    end
    return @test_logs (:warn, pattern) old()
end

@testset "the v0.2 fields are deprecated; aux_index replaces them" begin
    # the default is a warning (TB_AUX_READS=throw switches the harness to :throw_internal)
    get(ENV, "TB_AUX_READS", "") == "throw" || @test TB._AUX_FIELD_READS[] === :warn
    H = get_Hamiltonian("chain_1d", 1.0; L = 3)
    add_spin!(H)
    old = TB._AUX_FIELD_READS[]
    TB._AUX_FIELD_READS[] = :warn
    try
        s = deprecated_layout_call(() -> H.spin_s, r"`H.spin_s` is deprecated: use aux_index")
        s === nothing || @test s === aux_index(H, :spin)
        @test deprecated_layout_call(() -> H.nambu_s, r"`H.nambu_s` is deprecated") === nothing
        # once per field: the second read logs nothing
        Base.JLOptions().depwarn == 2 ||
            @test_logs (:warn, r"`H.layer_s` is deprecated") (H.layer_s; H.layer_s)
        # a write names the constructor keyword
        H2 = deepcopy(H)
        deprecated_layout_call(() -> (H2.spin_s = nothing),
                               r"`H.spin_s = s` is deprecated: build a copy with TBHamiltonian")
        Base.JLOptions().depwarn == 2 || @test !TB.has_aux(H2, :spin)
    finally
        TB._AUX_FIELD_READS[] = old
    end
    @test aux_index(H, :spin) === H.sites[1] && aux_index(H, :layer) === nothing
    @test_throws ArgumentError aux_index(H, :orbital)
    H0 = MODELS[1][2]()
    @test aux_index(TB.to_layout(H0, :antimirror), :spin) isa Index     # separate centre sites
    Hf = TB.to_layout(H0, TB.AntiMirrorLayout(H0; fuse = true, order = :canonical))
    @test_throws ArgumentError aux_index(Hf, :spin)                     # fused: no own Index
end

@testset "the antimirror_* names: deprecated wrappers with the results of private/dft" begin
    # never released, so never exported: the DFT code calls them qualified
    @test !any(n -> Base.isexported(TensorBinding, n),
               (:to_antimirror, :from_antimirror, :antimirror_state, :antimirror_element,
                :antimirror_diagonal, :antimirror_diagonal_mpo, :antimirror_identity))
    Hq = Dict(MODELS)["BdG×spin, 4 × 8 square"]()
    Ha = TB._to_antimirror(Hq)
    @test length(Ha.sites) == Hq.L + 1              # fused by default: one Nambu × spin site
    @test isclose(labmat(TB._from_antimirror(Ha)), labmat(Hq))
    lay, W, a = Ha.position_space.layout, Ha.mpo, (2, 1)   # a: one value per factor of lay.aux
    Hw = deprecated_layout_call(() -> TB.to_antimirror(Hq), r"`to_antimirror` is deprecated")
    Hw === nothing ||
        @test length(Hw.sites) == Hq.L + 1 && isclose(labmat(TB._from_antimirror(Hw)), labmat(Hq))
    Hb = deprecated_layout_call(() -> TB.from_antimirror(Ha), r"`from_antimirror` is deprecated")
    Hb === nothing || @test isclose(labmat(Hb), labmat(Hq))
    ψ = deprecated_layout_call(() -> TB.antimirror_state(lay, 5; aux = a), r"`antimirror_state` is deprecated")
    ψ === nothing || @test inner(ψ, TB._antimirror_state(lay, 5; aux = a)) ≈ 1
    e = deprecated_layout_call(() -> TB.antimirror_element(lay, W, (5, a), (6, a)),
                               r"`antimirror_element` is deprecated")
    e === nothing || @test e ≈ TB._antimirror_element(lay, W, (5, a), (6, a))
    D = deprecated_layout_call(() -> TB.antimirror_diagonal(lay, W), r"`antimirror_diagonal` is deprecated")
    D === nothing || @test size(D) == (Hq.N, 4) && D ≈ TB._antimirror_diagonal(lay, W)
    V = real.(TB._antimirror_diagonal(lay, W))
    Vm = deprecated_layout_call(() -> TB.antimirror_diagonal_mpo(lay, V),
                                r"`antimirror_diagonal_mpo` is deprecated")
    Vm === nothing || @test TB._antimirror_diagonal(lay, Vm) ≈ V atol = 1e-12
    Id = deprecated_layout_call(() -> TB.antimirror_identity(lay), r"`antimirror_identity` is deprecated")
    Id === nothing || @test Id isa MPO && length(Id) == length(lay.sites)
    # the same site order through the layout API, with the whole API
    Hl = TB.to_layout(Hq, TB.AntiMirrorLayout(Hq; fuse = true))
    @test dim.(Hl.sites) == dim.(Ha.sites)
    @test isclose(labmat(Hl), labmat(Hq))
    @test isclose(TB.layout_diagonal(Hl, Hl.mpo), TB.layout_diagonal(Hq, Hq.mpo))
end

# The tests of the deprecated fields themselves read them silently.
allowing_field_reads(f) = (old = TB._AUX_FIELD_READS[]; TB._AUX_FIELD_READS[] = :allow;
                           try f() finally TB._AUX_FIELD_READS[] = old end)

allowing_field_reads() do
@testset "the v0.2 fields on the register" begin
    H = get_Hamiltonian("chain_1d", 1.0; L = 3)
    @test H.aux === TB.AuxRegister() && TB.site_layout(H) === TB.BinaryLayout()
    @test !TB.has_aux(H, :spin) && H.spin_s === nothing
    add_spin!(H)
    @test TB.has_aux(H, :spin) && TB.aux_dim(H, :spin) == 2 && H.spin_s === H.sites[1]
    @test :spin_s in propertynames(H) && :aux in propertynames(H)
    H2 = deepcopy(H)
    H2.spin_s = nothing
    @test !TB.has_aux(H2, :spin) && TB.has_aux(H, :spin)
    @test_throws ArgumentError TB.has_aux(H, :orbital)
    @test_throws ArgumentError TB.aux_dim(H, :nambu)
    @test_throws ArgumentError TB.TBHamiltonian(H; spinn_s = nothing)
    # the register is immutable and structural: equal content is ===
    @test TB.AuxRegister(; spin = H.spin_s) === H.aux
end

@testset "separate centre sites (the default): the v0.2 fields read the own sites" begin
    H = MODELS[1][2]()
    Hl = TB.to_layout(H, :antimirror)
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && !TB.site_layout(Hl).fuse
    @test Hl.aux.fused === nothing && isempty(Hl.aux.slots)
    @test Hl.spin_s === Hl.aux.own.spin && Hl.spin_s in Hl.sites && TB.aux_dim(Hl, :spin) == 2
    @test Hl.nambu_s === Hl.aux.own.nambu && Hl.nambu_s in Hl.sites
    @test occursin("layout: anti-mirror", sprint(show, Hl)) && !occursin("fused", sprint(show, Hl))
end

@testset "fused register (fuse = true): the v0.2 fields error, the accessors work" begin
    H = MODELS[1][2]()
    Hl = TB.to_layout(H, TB.AntiMirrorLayout(H; fuse = true, order = :canonical))
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout
    @test Hl.aux.fused !== nothing && first.(Hl.aux.slots) == (:nambu, :spin)
    @test TB.has_aux(Hl, :spin) && TB.has_aux(Hl, :nambu) && TB.aux_dim(Hl, :spin) == 2
    err = try Hl.spin_s; nothing catch e; e end
    @test err isa ArgumentError && occursin("has_aux(H, :spin)", sprint(showerror, err))
    @test_throws ArgumentError (Hl.nambu_s = nothing)
    @test_throws ArgumentError TB.TBHamiltonian(Hl; spin_s = nothing)
    @test Hl.layer_s === nothing                       # absent factors read as in v0.2
    @test occursin("layout: anti-mirror, fused nambu×spin", sprint(show, Hl))
    @test !occursin("layout", sprint(show, H))
end
end # allowing_field_reads

@testset "the guard predicate" begin
    H = MODELS[1][2]()
    Hl = TB.to_layout(H, :antimirror)
    @test TB._is_binary_order(H) && !TB._is_binary_order(Hl)
    @test_throws ArgumentError TB._require_binary_site_order(Hl, "x")
    @test_throws ArgumentError TB._require_binary_position_space(Hl, "x")
    @test TB._require_all_cells(Hl, "x") === nothing
    @test_throws ArgumentError TB._pos_sites(Hl)
    @test TB.add_interaction!(deepcopy(Hl), 0.1) isa TB.TBHamiltonian  # ported in A3
    @test_throws ArgumentError TB.probe_state(Hl, 1)
    # the chain layout reads labels like the binary one
    Hc = get_Hamiltonian("chain_1d", 1.0; L = 4)
    add_spin!(Hc); add_superconductivity!(Hc, 0.2)
    Hch = TB.to_layout(Hc, :auto)
    @test TB.site_layout(Hch) === TB.ChainLayout() && TB._is_binary_order(Hch)
    @test Hch.sites[end-1:end] == [aux_index(Hc, :spin), aux_index(Hc, :nambu)] && Hch.aux_side === :post   # Nambu outermost
    @test length(TB._pos_sites(Hch)) == 4
    @test isclose(labmat(Hch), labmat(Hc))
end

@testset "to_layout round trips: $name" for (name, build) in MODELS
    H = build()
    fs = factors(H)
    nf = length(fs)
    Ly = H.L - H.Lx
    # the default: every factor on its own site at the centre, in canonical order
    Hl = TB.to_layout(H, :auto)
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && Hl.aux.fused === nothing
    @test length(Hl.sites) == H.L + nf
    @test Hl.sites[Ly .+ (1:nf)] == [Hl.aux.own[f] for f in fs]
    @test isclose(labmat(Hl), labmat(H))
    Hb = TB.to_layout(Hl, :binary)
    @test Hb.sites == H.sites && Hb.aux === H.aux && TB.site_layout(Hb) === TB.BinaryLayout()
    @test isclose(labmat(Hb), labmat(H))
    # fused on request (fuse = true): one site at the centre, the factors as its slots
    Hf = TB.to_layout(H, TB.AntiMirrorLayout(H; fuse = true, order = :canonical))
    @test length(Hf.sites) == H.L + 1
    @test collect(first.(Hf.aux.slots)) == fs        # canonical order
    @test isclose(labmat(Hf), labmat(H))
    @test isclose(labmat(TB.to_layout(Hf, :binary)), labmat(H))
    Hu = TB.aux_unfuse(Hf)
    @test Hu.aux.fused === nothing && length(Hu.sites) == length(H.sites)
    @test isclose(labmat(Hu), labmat(H))
    # the sites-order fusing of private/dft gives the same matrix
    lay = TB.AntiMirrorLayout(H; fuse = true, order = :sites)
    @test isclose(labmat(TB.to_layout(H, lay)), labmat(H))
end

@testset "aux_block (primitive 2): $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    bits = pos_bits(H)
    for f in factors(H)
        idx = TB._aux_index(H, f)
        q = TB.aux_dim(H, f)
        reg′ = without(H.aux, f)
        for a in 1:q, b in 1:q
            ref = labmat(TB._project_aux_block(H.mpo, idx, a, b), reg′, bits)
            Wb = TB.aux_block(H.mpo, H, f => (a, b))
            @test isclose(labmat(Wb, reg′, bits), ref)
            Hlb = TB.aux_block(Hl, f => (a, b))
            @test TB.aux_block(Hl.mpo, Hl, f => (a, b)) isa MPO
            @test TB._chain_sites(TB.aux_block(Hl.mpo, Hl, f => (a, b))) == Hlb.sites
            @test !TB.has_aux(Hlb, f) && Set(factors(Hlb)) == Set(setdiff(factors(H), [f]))
            @test isclose(labmat(Hlb), ref)
        end
    end
    # two factors at once, off-diagonal: sequential v0.2 blocks as the reference
    fs = factors(H)
    f1, f2 = fs[1], fs[2]
    i1, i2 = TB._aux_index(H, f1), TB._aux_index(H, f2)
    for (a1, b1, a2, b2) in ((1, 2, 1, 2), (2, 1, 1, 1), (1, 1, 2, 1))
        ref = TB._project_aux_block(TB._project_aux_block(H.mpo, i1, a1, b1), i2, a2, b2)
        reg′ = without(H.aux, f1, f2)
        R = labmat(ref, reg′, bits)
        @test isclose(labmat(TB.aux_block(H.mpo, H, f1 => (a1, b1), f2 => (a2, b2)), reg′, bits), R)
        @test isclose(labmat(TB.aux_block(Hl, f1 => (a1, b1), f2 => (a2, b2))), R)
    end
    # the spin sector of SCF/RPA (_project_spin_sector)
    if TB.has_aux(H, :spin)
        for σ in 1:2
            ref = TB._project_spin_sector(H, σ)
            @test isclose(labmat(TB.aux_block(H, :spin => (σ, σ))), labmat(ref))
            @test isclose(labmat(TB.aux_block(Hl, :spin => (σ, σ))), labmat(ref))
        end
    end
end

@testset "aux_blocks (primitive 3) in the order of _project_aux_sectors: $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    aux = TB._aux_projection(H; autoenable = false, nambu_proj = TB.has_aux(H, :nambu),
                             spin_proj = TB.has_aux(H, :spin), layer_proj = TB.has_aux(H, :layer),
                             sublat_proj = TB.has_aux(H, :sublattice))
    refs = collect(TB._project_aux_sectors(H.mpo, aux))
    order = Tuple(f for f in (:spin, :nambu, :layer, :sublattice) if TB.has_aux(H, f))
    regs = TB.AuxRegister()
    bits = pos_bits(H)
    for Hx in (H, Hl)
        blks = TB.aux_blocks(Hx.mpo, Hx, factors(H)...; order)
        @test length(blks) == length(refs)
        bx = pos_bits(Hx)                       # the layout's sites carry the layout tag
        for ((T, s), blk) in zip(refs, blks)
            @test isclose(labmat(blk.block, regs, bx), labmat(T, regs, bits))
            TB.has_aux(H, :sublattice) && @test blk.sector.sublattice == s
        end
    end
    # a restricted sector
    if TB.has_aux(H, :spin)
        one = TB.aux_blocks(Hl.mpo, Hl, factors(H)...; order, sectors = (spin = 2,))
        @test all(b.sector.spin == 2 for b in one)
        @test length(one) == length(refs) ÷ 2
    end
end

@testset "aux_trace (primitive 4): $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    bits = pos_bits(H)
    for f in factors(H)
        q = TB.aux_dim(H, f)
        reg′ = without(H.aux, f)
        ref = sum(labmat(TB.aux_block(H.mpo, H, f => (a, a)), reg′, bits) for a in 1:q)
        @test isclose(labmat(TB.aux_trace(H.mpo, H, f), reg′, bits), ref)
        @test isclose(labmat(TB.aux_trace(Hl, f)), ref)
    end
    # every factor: the position-space trace
    Tall = TB.aux_trace(Hl, factors(H)...)
    @test isempty(factors(Tall)) && length(Tall.sites) == H.L
    @test isclose(labmat(Tall), labmat(TB.aux_trace(H, factors(H)...)))
end

@testset "aux_operator and aux_embed (primitive 1): $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    pos = TB._pos_sites(H)
    # a complex, non-diagonal position-space operator on the same position sites
    W = get_Hamiltonian("square_2d", 0.7; L = H.L, Lx = H.Lx, ref_sites = pos).mpo
    W = +(W, TB.get_diagonal_mpo(H.L, pos, ComplexF64[0.1i + 0.05im for i in 1:2^H.L]); cutoff = 1e-14)
    Wl = TB.to_layout(W, H, Hl)
    for f in factors(H)
        q = TB.aux_dim(H, f)
        M = q == 2 ? σx + 0.3σz : ComplexF64[i == j ? 0.2i : 0.1(i + 2j) for i in 1:q, j in 1:q]
        ref = TB._lift_to_aux_sites(H, W, Dict{Index, Any}(TB._aux_index(H, f) => M))
        @test isclose(labmat(H, TB.aux_embed(W, H, f => M)), labmat(H, ref))
        @test isclose(labmat(Hl, TB.aux_embed(Wl, Hl, f => M)), labmat(H, ref))
        refI = TB._lift_to_aux_sites(H, MPO(pos, "Id"), Dict{Index, Any}(TB._aux_index(H, f) => M))
        @test isclose(labmat(Hl, TB.aux_operator(Hl, f => M)), labmat(H, refI))
        @test isclose(labmat(H, TB.aux_operator(H, f => M)), labmat(H, refI))
    end
    # two factors at once
    fs = factors(H)
    M1 = TB.aux_dim(H, fs[1]) == 2 ? σy : Matrix{ComplexF64}(I, TB.aux_dim(H, fs[1]), TB.aux_dim(H, fs[1]))
    M2 = TB.aux_dim(H, fs[2]) == 2 ? σz : diagm(ComplexF64.(1:TB.aux_dim(H, fs[2])))
    ref = TB._lift_to_aux_sites(H, W, Dict{Index, Any}(TB._aux_index(H, fs[1]) => M1,
                                                       TB._aux_index(H, fs[2]) => M2))
    @test isclose(labmat(Hl, TB.aux_embed(Wl, Hl, fs[1] => M1, fs[2] => M2)), labmat(H, ref))
    # the BdG lift of a complex term: τ_p ⊗ W + τ_h ⊗ (−W*)
    if TB.has_aux(H, :nambu)
        ref = TB._lift_normal_term(H, W, Dict{Index, Any}(); cutoff = 1e-14)
        Pp, Ph = ComplexF64[1 0; 0 0], ComplexF64[0 0; 0 1]
        lift = +(TB.aux_embed(Wl, Hl, :nambu => Pp), TB.aux_embed((-1) * dag(Wl), Hl, :nambu => Ph);
                 cutoff = 1e-14)
        @test isclose(labmat(Hl, lift), labmat(H, ref))
    end
end

@testset "aux_state, layout_state, layout_element (primitive 5): $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    fs = factors(H)
    getv(σ, f) = σ[findfirst(==(f), (:nambu, :spin, :layer, :sublattice))]
    bits = pos_bits(H)
    for x in (1, 6, H.N), σ in Iterators.product((1:(TB.has_aux(H, f) ? TB.aux_dim(H, f) : 1)
                                                 for f in (:nambu, :spin, :layer, :sublattice))...)
        ref = TB._ldos_make_psi0(H, x, σ...)
        vals = NamedTuple{Tuple(fs)}(Tuple(getv(σ, f) for f in fs))
        vref = TB._label_vector(ref, H.aux, bits)
        @test TB._label_vector(TB.layout_state(H, x - 1; aux = vals), H.aux, bits) ≈ vref
        @test TB._label_vector(TB.layout_state(Hl, x - 1; aux = vals), Hl.aux,
                               TB._position_bits(Hl)) ≈ vref
    end
    # elements against the dense matrix
    A = labmat(H)
    vals = NamedTuple{Tuple(fs)}(Tuple(1 for _ in fs))
    vals2 = NamedTuple{Tuple(fs)}(Tuple(TB.aux_dim(H, f) for f in fs))
    lin(n, v) = 1 + n + H.N * sum((v[f] - 1) * prod((TB.aux_dim(H, g) for g in fs[1:k-1]); init = 1)
                                 for (k, f) in enumerate(fs))
    for (n, v, m, w) in ((0, vals, 1, vals), (5, vals2, 5, vals), (9, vals, 13, vals2))
        @test TB.layout_element(Hl, Hl.mpo, (n, v), (m, w)) ≈ A[lin(n, v), lin(m, w)] atol = 1e-12
    end
    @test_throws ArgumentError TB.layout_state(Hl, 0; aux = (spin = 1,)) # factors missing
    # a superposition on one factor
    if TB.has_aux(H, :spin)
        v = merge(vals, (spin = [1, 1] / √2,))
        ψ = TB.layout_state(Hl, 3; aux = v)
        @test TB.aux_expectation(Hl, ψ, :spin => σx) ≈ 1 atol = 1e-12            # primitive 7
        @test TB.aux_expectation(Hl, ψ, :spin => σz) ≈ 0 atol = 1e-12
        # one vector per own site (the default), or one on the fused site (fuse = true)
        sv = TB.aux_state(Hl; v...)
        @test Set(keys(sv)) == Set(Hl.aux.own[f] for f in fs) &&
              all(length(sv[Hl.aux.own[f]]) == TB.aux_dim(H, f) for f in fs)
        Hf = TB.to_layout(H, TB.AntiMirrorLayout(H; fuse = true, order = :canonical))
        svf = TB.aux_state(Hf; v...)
        @test only(keys(svf)) == Hf.aux.fused && length(svf[Hf.aux.fused]) == prod(last.(Hf.aux.slots))
    end
end

@testset "layout_diagonal and layout_diagonal_mpo (primitive 6): $name" for (name, build) in MODELS
    H = build()
    Hl = TB.to_layout(H, :auto)
    Db = TB.layout_diagonal(H, H.mpo)
    @test size(Db) == (H.N, (TB.aux_dim(H, f) for f in factors(H))...)
    @test vec(Db) ≈ diag(labmat(H))
    @test TB.layout_diagonal(Hl, Hl.mpo) ≈ Db atol = 1e-12
    V = randn(size(Db)...)
    @test TB.layout_diagonal(Hl, TB.layout_diagonal_mpo(Hl, V)) ≈ V
    @test TB.layout_diagonal(H, TB.layout_diagonal_mpo(H, V)) ≈ V
    # the position sites by axis, in label order, in both layouts
    for Hx in (H, Hl)
        @test TB.position_sites(Hx, :y) == TB._pos_sites(H)[1:H.L-H.Lx]
        @test TB.position_sites(Hx, :x) == TB._pos_sites(H)[H.L-H.Lx+1:end]
    end
end

@testset "the internal-read switch" begin
    H = MODELS[end][2]()
    old = TB._AUX_FIELD_READS[]
    TB._AUX_FIELD_READS[] = :throw_internal
    try
        @test H.spin_s isa Index                      # a read from a test is allowed
        Hl = TB.to_layout(H, :auto)                   # nothing inside reads the fields
        @test TB.has_aux(TB.aux_block(Hl, :spin => (1, 1)), :nambu)
        @test TB.to_layout(Hl, :binary).aux === H.aux
        @test occursin("TBHamiltonian", sprint(show, Hl))
        # a read made by the package's source throws, also through broadcast and a
        # comprehension (Base and generator frames are skipped up to the src frame)
        src = joinpath(pkgdir(TensorBinding), "src", "core", "_virtual_aux_read_check.jl")
        include_string(TensorBinding, """
            _vr_read1(H) = H.spin_s
            _vr_read2(H) = getproperty.(Ref(H), (:spin_s, :nambu_s))
            _vr_read3(H) = [getproperty(H, f) for f in (:spin_s,)]
            _vr_write(H) = (H.spin_s = nothing)
            """, src)
        # defined just now: looked up in the latest world (a plain TB._vr_read1 here reads
        # the binding from the world of this block, which Julia 1.12 reports as a
        # deprecation, an UndefVarError under --depwarn=error)
        vr(name) = Base.invokelatest(getglobal, TB, name)
        @test_throws ErrorException Base.invokelatest(vr(:_vr_read1), H)
        @test_throws ErrorException Base.invokelatest(vr(:_vr_read2), H)
        @test_throws ErrorException Base.invokelatest(vr(:_vr_read3), H)
        @test_throws ErrorException Base.invokelatest(vr(:_vr_write), deepcopy(H))
    finally
        TB._AUX_FIELD_READS[] = old
    end
end

# ------------------------------------------------------------------------------------
# The checks added after the review of A1: models with none or one factor, the unfused
# anti-mirror layout, the v0.2 kernels on the chain layout, reductions as MPOs on common
# sites, references independent of _label_matrix, the state form of to_layout, the
# interaction kernels, element types, aux_embed edge cases, argument checks.
# ------------------------------------------------------------------------------------

# the dense partial trace over factor k of a label matrix (index (n, a_1, …, a_m), n fastest)
function dense_ptrace(A, N, qs, k)
    m = length(qs)
    T = reshape(A, N, qs..., N, qs...)
    rest = [i for i in 1:m if i != k]
    Q = isempty(rest) ? 1 : prod(qs[rest])
    out = zeros(eltype(A), N * Q, N * Q)
    for I in CartesianIndices(T)
        t = Tuple(I)
        t[1 + k] == t[m + 2 + k] || continue
        r = 1 + (t[1] - 1) + N * (isempty(rest) ? 0 : (LinearIndices(Tuple(qs[rest]))[t[1 .+ rest]...] - 1))
        c = 1 + (t[m + 2] - 1) + N * (isempty(rest) ? 0 : (LinearIndices(Tuple(qs[rest]))[t[m + 2 .+ rest]...] - 1))
        out[r, c] += T[I]
    end
    return out
end

@testset "position-only and one-factor Hamiltonians in the anti-mirror layout" begin
    # no factor: the probes of the LDOS go through physical_site_state (review finding 1)
    H = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 3)
    add_onsite!(H, collect(range(-0.6, 0.4; length = 32)))
    H.scale = 5.0
    Ha = TB.to_layout(H, :antimirror)
    @test Ha.sites != H.sites && TB.site_layout(Ha) isa TB.AntiMirrorLayout
    for x in (1, 2, 13, 32)
        @test TB._label_vector(TB.physical_site_state(Ha, x), Ha.aux, TB._position_bits(Ha)) ≈
              TB._label_vector(TB.physical_site_state(H, x), H.aux, TB._position_bits(H)) atol = 1e-14
    end
    # exact recursions (32 sites: no truncation at this cutoff and bond cap), so the two
    # layouts agree to rounding; at the default cutoff they differ at its level (1e-6 here)
    ω = [-1.0, 0.3]
    kw = (; cutoff = 1e-14, maxdim = 400)
    for mode in (:mps, :mpo)
        @test TensorBinding.get_ldos_spatial(Ha, 16, ω; mode, kw...) ≈
              TensorBinding.get_ldos_spatial(H, 16, ω; mode, kw...) atol = 1e-10
    end
    @test TensorBinding.get_ldos_online(Ha, 16, 2, ω; kw...) ≈
          TensorBinding.get_ldos_online(H, 16, 2, ω; kw...) atol = 1e-10
    # one factor: it keeps its own site, at the centre
    Hh = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3)
    Hhl = TB.to_layout(Hh, :auto)
    @test Hhl.aux.fused === nothing && aux_index(Hhl, :sublattice) === aux_index(Hh, :sublattice)
    @test findfirst(==(aux_index(Hh, :sublattice)), Hhl.sites) == Hh.L - Hh.Lx + 1
    @test isclose(labmat(Hhl), labmat(Hh))
    @test isclose(labmat(TB.aux_block(Hhl, :sublattice => (1, 2))),
                  labmat(TB._project_aux_block(Hh.mpo, aux_index(Hh, :sublattice), 1, 2), TB.AuxRegister(),
                         pos_bits(Hh)))
    @test TB.to_layout(Hhl, :binary).sites == Hh.sites
end

@testset "the unfused anti-mirror layout (fuse = false)" begin
    H = MODELS[7][2]()                                  # BdG × spin × sublattice, :post
    lay = TB.AntiMirrorLayout(H; fuse = false, order = :canonical)
    Hs = TB.to_layout(H, lay)
    @test Hs.aux.fused === nothing && length(Hs.sites) == H.L + 3
    @test isclose(labmat(Hs), labmat(H))
    bits = pos_bits(H)
    reg′ = without(H.aux, :spin)
    @test isclose(labmat(TB.aux_block(Hs, :spin => (2, 1))),
                  labmat(TB._project_aux_block(H.mpo, aux_index(H, :spin), 2, 1), reg′, bits))
    W = get_Hamiltonian("square_2d", 0.7; L = H.L, Lx = H.Lx, ref_sites = TB._pos_sites(H)).mpo
    ref = TB._lift_to_aux_sites(H, W, Dict{Index, Any}(aux_index(H, :nambu) => σz, aux_index(H, :sublattice) => σx))
    @test isclose(labmat(Hs, TB.aux_embed(TB.to_layout(W, H, Hs), Hs, :nambu => σz,
                                          :sublattice => σx)), labmat(H, ref))
    Hb = TB.to_layout(Hs, :binary)
    @test Hb.sites == H.sites && isclose(labmat(Hb), labmat(H))
end

@testset "the v0.2 kernels on the chain layout (review finding 2)" begin
    for position in (:pre, :post)
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 4)
        add_zeeman!(Hc, 0.3; direction = :x, position)
        add_superconductivity!(Hc, 0.2; position)
        Hc.scale = 3.0
        Hch = TB.to_layout(Hc, :chain)
        @test Hch.sites[end] == aux_index(Hc, :nambu)                  # Nambu outermost, at the end
        aux(Hx) = TB._aux_projection(Hx; autoenable = false, nambu_proj = true, spin_proj = true)
        refs = collect(TB._project_aux_sectors(Hc.mpo, aux(Hc)))
        got = collect(TB._project_aux_sectors(Hch.mpo, aux(Hch)))
        @test length(got) == length(refs)
        for ((a, _), (b, _)) in zip(refs, got)
            @test isclose(labmat(b, TB.AuxRegister(), pos_bits(Hch)),
                          labmat(a, TB.AuxRegister(), pos_bits(Hc)))
        end
        ω = [-0.7, 0.4]
        kw = (; cutoff = 1e-14, maxdim = 400)
        for mode in (:mpo, :mps)
            @test TensorBinding.get_ldos_spatial(Hch, 16, ω; mode, kw...) ≈
                  TensorBinding.get_ldos_spatial(Hc, 16, ω; mode, kw...) atol = 1e-10
        end
        # a factor added in the chain layout goes after the others
        Hs = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.3); L = 3)
        Hsc = TB.to_layout(Hs, :chain)
        add_spin!(Hsc)
        @test Hsc.sites[end] == aux_index(Hsc, :spin) && Hsc.sites[end-1] == aux_index(Hsc, :sublattice)
        @test_throws ArgumentError add_zeeman!(deepcopy(Hsc), 0.1; position = :pre)
    end
end

@testset "reductions on common sites, and independent references: $name" for (name, build) in MODELS[[1, 5, 7, 10]]
    H = build()
    Hl = TB.to_layout(H, :auto)
    fs = factors(H)
    qs = [TB.aux_dim(H, f) for f in fs]
    A = labmat(H)
    for (k, f) in enumerate(fs)
        # the sum of the diagonal blocks equals the trace, as MPOs on the same sites
        blocks = [TB.aux_block(Hl.mpo, Hl, f => (a, a)) for a in 1:qs[k]]
        T = TB.aux_trace(Hl.mpo, Hl, f)
        @test all(TB._chain_sites(b) == TB._chain_sites(T) for b in blocks)
        S = foldl((x, y) -> +(x, y; alg = "directsum"), blocks)
        @test norm(S - T) <= 1e-10 * max(1.0, norm(T))   # the Nambu trace of a BdG H is 0
        # against a dense partial trace of the label matrix
        Hred = TB.aux_trace(Hl, f)
        @test isclose(labmat(Hred), dense_ptrace(A, H.N, qs, k))
    end
    # matrix elements against inner products of v0.2 probes (_ldos_make_psi0)
    getv(σ, f) = σ[findfirst(==(f), (:nambu, :spin, :layer, :sublattice))]
    lin(n, σ) = 1 + n + H.N * sum((getv(σ, f) - 1) * prod(qs[1:k-1]; init = 1) for (k, f) in enumerate(fs))
    # the last value of every factor present (1 for an absent one), and all ones
    σs = [Tuple(TB.has_aux(H, f) ? TB.aux_dim(H, f) : 1 for f in (:nambu, :spin, :layer, :sublattice)),
          (1, 1, 1, 1)]
    for (x, σ) in ((1, σs[2]), (6, σs[1])), (y, τ) in ((2, σs[2]), (6, σs[1]), (5, σs[1]))
        ψx, ψy = TB._ldos_make_psi0(H, x, σ...), TB._ldos_make_psi0(H, y, τ...)
        @test inner(ψx', H.mpo, ψy) ≈ A[lin(x - 1, σ), lin(y - 1, τ)] atol = 1e-12
    end
end

@testset "to_layout of states, kernels and fields; aux_unfuse of an operator" begin
    H = MODELS[7][2]()
    K = TB.get_diagonal_mpo(H.L, TB._pos_sites(H), Float64[0.1i for i in 1:H.N])
    Hk = TB.TBHamiltonian(H; interaction_mpo = K, scale = 3.3, center = 0.2)
    Hl = TB.to_layout(Hk, :auto)
    @test Hl.scale == 3.3 && Hl.center == 0.2 && Hl.Lx == H.Lx && Hl.aux_side === H.aux_side
    reg0 = TB.AuxRegister()
    @test TB._chain_sites(Hl.interaction_mpo) == [s for s in Hl.sites if !(s in TB.auxiliary_sites(Hl))]
    @test isclose(labmat(Hl.interaction_mpo, reg0, TB._position_bits(Hl)), labmat(K, reg0, pos_bits(H)))
    Hb = TB.to_layout(Hl, :binary)
    @test TB._chain_sites(Hb.interaction_mpo) == TB._pos_sites(H)
    @test isclose(labmat(Hb.interaction_mpo, reg0, pos_bits(H)), labmat(K, reg0, pos_bits(H)))
    # a state both ways
    ψ = TB.layout_state(H, 5; aux = (nambu = 2, spin = [0.6, 0.8], sublattice = 1))
    ψl = TB.to_layout(ψ, H, Hl)
    @test TB._label_vector(ψl, Hl.aux, TB._position_bits(Hl)) ≈ TB._label_vector(ψ, H.aux, pos_bits(H)) atol = 1e-14
    ψb = TB.to_layout(ψl, Hl, H)
    @test TB._chain_sites(ψb) == H.sites
    @test abs(inner(ψb, ψ)) ≈ 1 atol = 1e-12
    # an operator other than H.mpo unfused alongside its Hamiltonian
    O = TB.aux_operator(Hl, :spin => σx, :sublattice => σz)
    Hu = TB.aux_unfuse(Hl)
    @test TB._chain_sites(TB.aux_unfuse(O, Hl)) == Hu.sites
    @test isclose(labmat(Hu, TB.aux_unfuse(O, Hl)), labmat(Hl, O))
    # a position-only term from label order to the chain order (to_layout(W, H))
    @test isclose(labmat(TB.to_layout(K, Hl), reg0, TB._position_bits(Hl)), labmat(K, reg0, pos_bits(H)))
    # the same layout again is a no-op, also for an equal copy
    Hd = deepcopy(Hl)
    @test TB.to_layout(Hd, TB.site_layout(Hl)) === Hd
end

@testset "element types, aux_embed edge cases, argument checks" begin
    # a real model keeps real tensors in both layouts
    H = MODELS[5][2]()                                   # bilayer: layer × sublattice
    Hl = TB.to_layout(H, :auto)
    isreal_mpo(W) = all(t -> eltype(t) <: Real, W)
    if isreal_mpo(H.mpo)
        @test isreal_mpo(Hl.mpo)
        @test isreal_mpo(TB.aux_block(Hl.mpo, Hl, :layer => (1, 2)))
        @test isreal_mpo(TB.aux_block(H.mpo, H, :layer => (1, 2)))
        @test isreal_mpo(TB.aux_trace(Hl.mpo, Hl, :sublattice))
    end
    # aux_embed of a term without link indices, and of a zero factor matrix
    Hq = MODELS[1][2]()
    Hql = TB.to_layout(Hq, :auto)
    pos = [s for s in Hql.sites if !(s in TB.auxiliary_sites(Hql))]
    Wid = MPO([op("Id", s) for s in pos])
    @test isclose(labmat(Hql, TB.aux_embed(Wid, Hql, :spin => σz)),
                  labmat(Hql, TB.aux_operator(Hql, :spin => σz)))
    @test norm(labmat(Hql, TB.aux_embed(Wid, Hql, :spin => zeros(2, 2)))) == 0
    @test isclose(labmat(Hql, TB.aux_embed(Wid, Hql, :spin => [1 0; 0 -1])),
                  labmat(Hql, TB.aux_operator(Hql, :spin => σz)))  # an Int matrix
    # argument checks
    @test_throws ArgumentError TB.aux_block(Hql.mpo, Hql, :spin => 1)
    @test_throws ArgumentError TB.aux_blocks(Hql.mpo, Hql, :spin; sectors = (nambu = 1,))
    @test_throws ArgumentError TB.TBHamiltonian(Hql; sites = Hql.sites)
    @test TB.TBHamiltonian(Hql; sites = Hql.sites, aux = Hql.aux).sites == Hql.sites
    Hf = get_Hamiltonian("fibonacci", (A = 1.0, B = 0.5); L = 5)
    @test_throws ArgumentError TB.position_sites(Hf)
    # antimirror_diagonal columns follow lay.aux, as antimirror_state does, whatever the slot
    # order of the fused site (the implementations of the deprecated names)
    Hh = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
    add_zeeman!(Hh, 0.2; direction = :x)                 # [pos…, sublattice, spin]
    lay = TB.AntiMirrorLayout(Hh; fuse = true, order = :canonical)   # fused (spin, sublattice)
    @test lay.fused !== nothing && lay.fuse_order != 1:length(lay.aux)
    Wl = TB._to_antimirror(Hh.mpo, lay)
    D = TB._antimirror_diagonal(lay, Wl)
    for n in (0, 7), a1 in 1:2, a2 in 1:2               # lay.aux = [sublattice, spin]
        @test D[n + 1, 2(a1 - 1) + a2] ≈ TB._antimirror_element(lay, Wl, (n, (a1, a2)), (n, (a1, a2))) atol = 1e-12
    end
    @test TB._antimirror_diagonal(lay, TB._antimirror_diagonal_mpo(lay, real.(D))) ≈ real.(D) atol = 1e-12
end

@testset "layout_matrix: the dense operator in label order, the same in every layout" begin
    Hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout = :binary)
    TB.add_onsite!(Hb, i -> 0.05 * i)
    add_zeeman!(Hb, 0.3; direction = :x)               # spin (:pre) × sublattice (:post)
    N = 2^Hb.L
    Mb = TB.layout_matrix(Hb)
    # get_matrix reads Hb.sites big-endian, each site by its role (a factor or a label bit)
    G = TB.get_matrix(Hb.mpo, Hb.sites)
    sp, sl, pbits = TB.aux_index(Hb, :spin), TB.aux_index(Hb, :sublattice), TB._position_bits(Hb)
    bin(n, σ, s) = 1 + foldl((k, x) -> k * dim(x) + (x == sp ? σ : x == sl ? s : (n >> pbits[x]) & 1),
                             Hb.sites; init = 0)
    # layout_matrix: (n, spin, sublattice), n fastest
    idx = [(n, σ, s) for s in 0:1 for σ in 0:1 for n in 0:N-1]
    P = [bin(t...) for t in idx]
    @test Mb ≈ G[P, P] atol = 1e-12
    # every layout gives the same matrix, and W defaults to H itself
    for Hl in (TB.to_layout(Hb, :auto), TB.to_layout(Hb, TB.AntiMirrorLayout(Hb; fuse = true)))
        @test TB.layout_matrix(Hl) ≈ Mb atol = 1e-12
        @test TB.layout_matrix(Hl, Hl.mpo) ≈ Mb atol = 1e-12
    end
    Hc = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
    add_spin!(Hc); add_zeeman!(Hc, 0.2; direction = :z)
    Hcb = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
    add_spin!(Hcb); add_zeeman!(Hcb, 0.2; direction = :z)
    @test TB.layout_matrix(Hc) ≈ TB.layout_matrix(Hcb) atol = 1e-12
    @test_throws ArgumentError TB.layout_matrix(Hb, Hc.mpo)
    # order = :geometry: row i is the atom at H.geometry(i), sublattice fastest within a cell,
    # the other factors slowest; the same in every layout
    Pg = [bin(n, σ, s) for σ in 0:1 for n in 0:N-1 for s in 0:1]     # (s, n, spin), s fastest
    @test TB.layout_matrix(Hb; order = :geometry) ≈ G[Pg, Pg] atol = 1e-12
    for Hl in (TB.to_layout(Hb, :auto), TB.to_layout(Hb, TB.AntiMirrorLayout(Hb; fuse = true)))
        @test TB.layout_matrix(Hl; order = :geometry) ≈ G[Pg, Pg] atol = 1e-12
    end
    @test TB.layout_matrix(Hc; order = :geometry) ≈ TB.layout_matrix(Hc) atol = 0   # no sublattice
    Hk = get_Hamiltonian("kagome", 1.0; L = 2, layout = :auto)                       # n_sub = 3
    Hkb = get_Hamiltonian("kagome", 1.0; L = 2, layout = :binary)
    @test TB.layout_matrix(Hk; order = :geometry) ≈ TB.get_matrix(Hkb.mpo, Hkb.sites) atol = 1e-12
    @test_throws ArgumentError TB.layout_matrix(Hb; order = :atoms)
end

end # testset

end # module LayoutRegisterTests
