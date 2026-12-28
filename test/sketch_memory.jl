# A sketched pass within a memory budget (0.3.2, core/Sketch.jl, _sketch_plan). A pass that would
# need more recomputes part of the sketches of its left blocks from checkpoints and runs its
# steps in blocks of test vectors. That changes what is held, not what is computed: the results
# agree to rounding, and a pass that fits keeps its numbers bit for bit. Under the limit of the
# purifications' default a first sketch that does not fit even so is narrowed to one that does.

using Test, Logging, Random
using TensorBinding, ITensors, ITensorMPS, LinearAlgebra

const _TBM = TensorBinding

_sm_bond(n, χ, d, j) = min(χ, d^min(j, n - j, 12))
_sm_states(n, χ, d, T) = [randn(T, _sm_bond(n, χ, d, j - 1), d, _sm_bond(n, χ, d, j)) for j in 1:n]
_sm_mpos(n, χ, T) = [randn(T, _sm_bond(n, χ, 4, j - 1), 2, 2, _sm_bond(n, χ, 4, j)) for j in 1:n]
# the vector of a train of cores [α, d, β]
_sm_vec(c) = vec(reduce((a, b) -> reshape(reshape(a, :, size(a, ndims(a))) *
                                          reshape(b, size(b, 1), :), :, size(b, 3)), c))

function _sm_with_budget(f, bytes)
    old = _TBM._SKETCH_PASS_BUDGET[]
    _TBM._SKETCH_PASS_BUDGET[] = bytes
    try
        return f()
    finally
        _TBM._SKETCH_PASS_BUDGET[] = old
    end
end

# a core of given dimensions without its numbers, for the count
struct _SketchFakeCore
    dims::Tuple
end
Base.size(c::_SketchFakeCore) = c.dims
Base.size(c::_SketchFakeCore, k::Int) = c.dims[k]

@testset "sketched products within a memory budget" begin
    @test _TBM._SKETCH_PASS_BUDGET[] == 2.0^33

    @testset "the bonds held" begin
        # equal bonds: s in memory hold s bonds, then s − 1 beyond the first checkpoint, …
        hold(n, s) = _TBM._sketch_hold(fill(2.0, n), 2.0 * s)
        @test hold(5, 5) == trues(5)                                  # everything
        @test hold(10, 4) == Bool[0, 0, 0, 0, 1, 0, 0, 0, 1, 1]
        @test hold(4, 1) === nothing
        for s in 2:6, n in 1:25
            h = hold(n, s)
            h === nothing && continue
            ck = findall(h)
            # a segment and the checkpoints on its left, one after the other, fit in s
            tail = something(findprev(!, h, n), 0) + 1
            firsts = [0; ck[ck .<= tail]]
            for (k, c) in enumerate(firsts)
                stop = k < length(firsts) ? firsts[k + 1] - 1 : n
                @test (k - 1) + (stop - c) <= s
            end
        end
    end

    @testset "$T, $(length(χs)) term(s), d = $d: every plan gives the same cores" for T in (Float64, ComplexF64),
            (n, d, χs) in ((13, 2, ((5, 8),)), (13, 2, ((5, 8), (0, 6), (3, 4))), (9, 4, ((6, 9),)))
        Random.seed!(11)
        cs    = (1.0, -0.6, 0.3)
        terms = Any[(T(cs[i]), χW == 0 ? nothing : _sm_mpos(n, χW, T), _sm_states(n, χx, d, T))
                    for (i, (χW, χx)) in enumerate(χs)]
        dout  = fill(d, n)
        shape = _TBM._sketch_pass_shape(terms, dout, T)
        rank  = _TBM._sketch_rank_bounds(terms, dout)
        for sz in (12, 13)                                            # 13: odd, for the pairs
            number = Int[min(sz, r) for r in rank]
            ref    = _sm_vec(_TBM._sketch_range(terms, sz, number, dout, 0, T))
            whole  = _TBM._sketch_pass_bytes(shape, sz, rank, T)
            @test !_TBM._sketch_plan(shape, dout, sz, rank, T, whole).lean
            least  = _TBM._sketch_plan(shape, dout, sz, rank, T, 0.0)
            @test least.lean && least.bytes < (d == 2 ? 0.75 : 1) * whole
            seen = Set()
            for budget in range(least.bytes, whole; length = 25)
                p = _TBM._sketch_plan(shape, dout, sz, rank, T, budget)
                @test p.bytes <= budget
                (p.lean && (p.hold, p.keep) ∉ seen) || continue
                push!(seen, (p.hold, p.keep))
                y = _sm_vec(_TBM._sketch_range_lean(terms, sz, number, dout, 0, T, p))
                @test norm(y - ref) < 1e-12 * norm(ref)
            end
            @test length(seen) >= 2                                   # M held, and computed twice
            d == 2 && @test any(p -> !all(first(p)), seen)            # with recomputed sketches
        end
    end

    @testset "short registers and single precision ($T)" for T in (Float32, ComplexF32, Float64, ComplexF64)
        Random.seed!(13)
        for n in (2, 3, 9), sz in (1, 3, 12)
            terms = Any[(T(1), _sm_mpos(n, 3, T), _sm_states(n, 5, 2, T)),
                        (T(-0.5), nothing, _sm_states(n, 2, 2, T))]
            dout  = fill(2, n)
            shape = _TBM._sketch_pass_shape(terms, dout, T)
            rank  = _TBM._sketch_rank_bounds(terms, dout)
            number = Int[min(sz, r) for r in rank]
            ref   = _sm_vec(_TBM._sketch_range(terms, sz, number, dout, 0, T))
            # the smallest blocks, every sketch recomputed: more than any plan does
            pair  = T <: Real ? 2 : 1
            hold  = falses(n - 1); hold[end] = true
            for keep in (true, false)
                p = _TBM._SketchPlan(true, hold, fill(pair, n - 1), fill(1, n), zeros(n - 1),
                                     zeros(n), keep, 0.0, 0.0)
                y = _sm_vec(_TBM._sketch_range_lean(terms, sz, number, dout, 0, T, p))
                @test eltype(y) === T
                @test norm(y - ref) < 1e4 * eps(real(T)) * norm(ref)
            end
        end
    end

    @testset "the garbage of a lean pass" begin
        g = _TBM._SketchGarbage(0.0, 0.0, 100.0)
        _TBM._sketch_drop!(g, 80);              @test (g.young, g.old) == (80, 0)
        _TBM._sketch_drop!(g, 60; old = true);  @test (g.young, g.old) == (80, 60)
        _TBM._sketch_drop!(g, 30);              @test (g.young, g.old) == (0, 60)    # a quick one
        _TBM._sketch_drop!(g, 10)
        _TBM._sketch_drop!(g, 50; old = true);  @test (g.young, g.old) == (0, 0)     # a full one
        # nothing is collected below 64 MiB
        plan = _TBM._SketchPlan(true, trues(1), [1], [1, 1], [1.0], [1.0, 1.0], true, 1e3, 0.0)
        @test _TBM._SketchGarbage(plan).quota == 2.0^26
    end

    @testset "the entry points" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 10, layout = :binary)
        s = collect(H.sites)
        Random.seed!(5)
        x, y = random_mps(ComplexF64, s; linkdims = 9), random_mps(ComplexF64, s; linkdims = 4)
        f(info) = _TBM._sketch_sum(((1, H.mpo, x), (-0.4, nothing, y)); cutoff = 1e-13, info)
        i0, i1 = Ref{Any}(nothing), Ref{Any}(nothing)
        a = f(i0)
        b = _sm_with_budget(() -> f(i1), 0.0)
        @test !i0[].lean && i1[].lean && i1[].bytes < i0[].bytes
        @test norm(a - b) < 1e-7 * norm(a)
        @test maxlinkdim(a) == maxlinkdim(b)
        # an explicit product = :sketch has a budget and no limit
        A = _TBM._mpo_product(H.mpo, H.mpo; alg = :sketch, cutoff = 1e-14, maxdim = 30)
        C = _sm_with_budget(() -> _TBM._mpo_product(H.mpo, H.mpo; alg = :sketch, cutoff = 1e-14,
                                                    maxdim = 30), 0.0)
        @test _TBM._mpo_distance(A, C) < 1e-6 * norm(A)
    end

    @testset "a first sketch that does not fit is narrowed" begin
        # B is written with four times the bond it needs, so the first sketch is far wider than
        # the product asks for
        n = 11
        s = siteinds("Qubit", n)
        Random.seed!(7)
        function random_mpo(χ)
            l = [Index(_sm_bond(n, χ, 4, j), "Link,l=$j") for j in 1:(n - 1)]
            return MPO([random_itensor(Float64, [i for i in (j > 1 ? l[j - 1] : nothing, s[j]', s[j],
                                                             j < n ? l[j] : nothing)
                                                 if i !== nothing]...) for j in 1:n])
        end
        A, C = random_mpo(3), random_mpo(3)
        B = +(C, C, C, C; alg = "directsum")
        kw = (; cutoff = 1e-12)
        free = Ref{Any}(nothing)
        P = _TBM._sketch_product(A, B; kw..., info = free)
        @test maxlinkdim(P) == 9 && free[].sketch == 36 && free[].passes == 1
        # the bytes of the leanest pass with sz vectors
        t = [(1.0, _TBM._sketch_mpo_arrays(A, s, Float64),
              _TBM._sketch_state_arrays(B, prime.(s), Float64; t = s))]
        dout  = fill(4, n)
        shape = _TBM._sketch_pass_shape(t, dout, Float64)
        rank  = _TBM._sketch_rank_bounds(t, dout)
        least(sz) = _TBM._sketch_plan(shape, dout, sz, rank, Float64, 0.0).bytes
        info = Ref{Any}(nothing)
        N = _TBM._sketch_product(A, B; kw..., info, limit = least(24))
        @test N isa MPO
        @test info[].sketch == 24 && info[].passes == 1
        @test info[].bytes <= least(24)
        @test _TBM._mpo_distance(N, P) < 1e-6 * norm(P)
        @test info[].narrowed && !free[].narrowed
        # 14 vectors do not cover the bond of 9 (oversampled: 19), and 19 do not fit: no second
        # pass, and the bytes are those of 19; below 13, the oversampled bond of A, no pass runs
        r = _TBM._sketch_product(A, B; kw..., limit = least(14))
        @test r isa _TBM._OverLimit && r.bytes == least(19)
        @test _TBM._sketch_product(A, B; kw..., limit = prevfloat(least(19))) isa _TBM._OverLimit
        r = _TBM._sketch_product(A, B; kw..., limit = least(12))
        @test r isa _TBM._OverLimit && r.bytes == least(13)
        @test r.free == free[].bytes
        # a short first pass and a second one narrowed to what fits
        N = _TBM._sketch_product(A, B; kw..., guess = 1, info, limit = least(20))
        @test N isa MPO && info[].passes == 2 && info[].sketch == 20 && info[].narrowed
        @test _TBM._mpo_distance(N, P) < 1e-6 * norm(P)
        # the count grows with the sketch, which the search for the widest that fits relies on
        for T in (Float64, ComplexF64), n in (8, 15, 24), (a, b) in ((3, 12), (20, 40), (60, 30))
            core(χ, d, j) = _SketchFakeCore((_sm_bond(n, χ, 4, j - 1), d..., _sm_bond(n, χ, 4, j)))
            t = [(1, [core(a, (2, 2), j) for j in 1:n], [core(b, (4,), j) for j in 1:n])]
            sh, rk = _TBM._sketch_pass_shape(t, fill(4, n), T), _TBM._sketch_rank_bounds(t, fill(4, n))
            by(sz) = _TBM._sketch_plan(sh, fill(4, n), sz, rk, T, 0.0).bytes
            @test issorted([by(sz) for sz in 1:3:min(150, maximum(rk))])
        end
    end

    @testset "the count at large bonds" begin
        bond(n, χ, j) = Int(min(χ, 4.0^j, 4.0^(n - j)))
        core(n, χ, j) = _SketchFakeCore((bond(n, χ, j - 1), 4, bond(n, χ, j)))
        op(n, χ, j)   = _SketchFakeCore((bond(n, χ, j - 1), 2, 2, bond(n, χ, j)))
        # the McWeeny update at χ: factors of bond χ and 2χ
        function plan(n, χ, T, budget; sz = _TBM._sketch_size(χ))
            t = [(1, [op(n, χ, j) for j in 1:n], [core(n, 2χ, j) for j in 1:n])]
            dout = fill(4, n)
            rank = _TBM._sketch_rank_bounds(t, dout)
            return _TBM._sketch_plan(_TBM._sketch_pass_shape(t, dout, T), dout, sz, rank, T, budget)
        end
        # the figures of the docstrings: χ = 500 on 24 sites in ComplexF64
        @test 187e9 < plan(24, 500, ComplexF64, Inf).bytes < 189e9
        @test 41e9 < plan(24, 500, ComplexF64, 0.0).bytes < 43e9
        # where the 4 GiB of the default end
        for (T, χ) in ((Float64, (308, 280, 268)), (ComplexF64, (245, 222, 212))), (i, n) in enumerate((20, 30, 40))
            @test plan(n, χ[i], T, 2.0^32).bytes <= 2.0^32
            @test plan(n, χ[i] + 1, T, 2.0^32).bytes > 2.0^32
        end
        # recomputing costs less than one more pass
        p = plan(40, 200, ComplexF64, 2.0^32)
        @test p.lean && p.work > 0
        # less budget, less memory, more work
        ps = [plan(24, 200, ComplexF64, b) for b in 2.0^30 .* (12, 9, 5, 4, 3)]
        @test !ps[1].lean
        @test issorted([q.work for q in ps]) && issorted([q.bytes for q in ps]; rev = true)
    end
end
