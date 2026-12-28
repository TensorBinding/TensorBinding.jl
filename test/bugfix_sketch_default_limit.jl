# The default sketch of the purifications has a memory limit (0.3.1). A sketched product that
# holds the sketch of every left block needs about 3χ³ numbers per bond in the McWeeny update
# (188 GB per pass with the transients of a step at χ = 500 on 24 sites in ComplexF64, where the
# zip-up's largest intermediate is 16 GB). Under the default a pass stays within
# `_SKETCH_DEFAULT_LIMIT[]` bytes (4 GiB), by recomputing (0.3.2, sketch_memory.jl), and a
# product that does not fit is computed by the zip-up, with a note once per session;
# `product = :sketch` sketches every product. The tests lower the limit to zero to reach it on
# small chains.

using Test, Logging
using TensorBinding, ITensors, ITensorMPS, LinearAlgebra

const _TBL = TensorBinding

# a gapped chain (a staggered potential ±1), as in product_defaults.jl
function _sl_gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = _TBL._sum_terms(H.mpo, stag; cutoff = _TBL._sum_cutoff(2.0^L))
    return _TBL._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end

_sl_dense(M::MPO) = _TBL._mpo_dense_matrix(M)
_sl_notes(logs) = count(l -> l.id in (:purification_sketch_limit, :purification_sketch_limit_floor),
                        logs)

# the logs of f() at Info and above, and its value
_sl_logs(f) = Test.collect_test_logs(f; min_level = Logging.Info)

function _sl_with_limit(f, bytes)
    old = _TBL._SKETCH_DEFAULT_LIMIT[]
    _TBL._SKETCH_DEFAULT_LIMIT[] = bytes
    try
        return f()
    finally
        _TBL._SKETCH_DEFAULT_LIMIT[] = old
    end
end

@testset "default sketch: memory limit" begin
    @test _TBL._SKETCH_DEFAULT_LIMIT[] == 2.0^32

    @testset "the count of a pass" begin
        # a real sum takes its columns in pairs (the real and imaginary parts of a vector)
        @test _TBL._sketch_cols(13, Float64) == 14
        @test _TBL._sketch_cols(13, ComplexF64) == 13
        # per column, W[k, o, m, r] and x[a, d, b] at each site: held χ_W,j·χ_x,j; forward
        # d·χ_W,j−1·(2χ_x,j + 3χ_W,j) (2χ_W,j in complex); backward 2χ_x,j−1·(d·χ_W,j +
        # d_out·χ_W,j−1)
        W = [zeros(1, 2, 2, 3), zeros(3, 2, 2, 5), zeros(5, 2, 2, 1)]
        x = [zeros(1, 4, 2), zeros(2, 4, 7), zeros(7, 4, 1)]
        s = _TBL._sketch_pass_shape([(1, W, x)], [4, 4, 4], Float64)
        @test s.held == [6, 35]
        @test s.fwd == [4 * 1 * (4 + 9), 4 * 3 * (14 + 15)]
        @test s.bwd == [2 * 1 * (12 + 4), 2 * 2 * (20 + 12), 2 * 7 * (4 + 20)]
        @test _TBL._sketch_pass_shape([(1, W, x)], [4, 4, 4], ComplexF64).fwd ==
              [4 * 1 * (4 + 6), 4 * 3 * (14 + 10)]
        # a term without W: x·S and x·P only
        sx = _TBL._sketch_pass_shape([(1, nothing, x)], [4, 4, 4], Float64)
        @test (sx.held, sx.fwd, sx.bwd) == ([2, 7], [8, 28], [4, 8, 28])
        # every sketch held plus the largest step (a backward step at site j carries min(sz,
        # rank[j]) columns, the last one): sz = 9, 10 real columns, the forward step at site 2
        @test _TBL._sketch_pass_bytes(s, 9, [4, 6], Float64) == 8 * (10 * 41 + 10 * 348)
        sc = _TBL._sketch_pass_shape([(1, W, x)], [4, 4, 4], ComplexF64)
        @test _TBL._sketch_pass_bytes(sc, 9, [4, 6], ComplexF64) == 16 * (9 * 41 + 9 * 288)
        s1 = _TBL._sketch_pass_shape([(1, W[1:1], x[1:1])], [4], Float64)
        @test _TBL._sketch_pass_bytes(s1, 9, Int[], Float64) == 0
        # the shape of a product of qubit MPOs (d = d_out = 4) with bonds χW[j + 1], χx[j + 1]
        qshape(χW, χx, ow) = (; held = [χW[j + 1] * χx[j + 1] for j in 1:(length(χW) - 2)],
            fwd = [4.0 * χW[j] * (2χx[j + 1] + ow * χW[j + 1]) for j in 1:(length(χW) - 2)],
            bwd = [2.0 * χx[j] * (4χW[j + 1] + 4χW[j]) for j in 1:(length(χW) - 1)])
        bond(n, χ) = [min(χ, 4.0^j, 4.0^(n - j)) for j in 0:n]
        # the helper is the kernel's shape for qubit MPOs
        χW, χx = bond(4, 3.0), bond(4, 6.0)
        Wq = [zeros(Int(χW[j]), 2, 2, Int(χW[j + 1])) for j in 1:4]
        xq = [zeros(Int(χx[j]), 4, Int(χx[j + 1])) for j in 1:4]
        for (T, ow) in ((Float64, 3), (ComplexF64, 2))
            k = _TBL._sketch_pass_shape([(1, Wq, xq)], [4, 4, 4, 4], T)
            q = qshape(χW, χx, ow)
            @test (k.held, k.fwd, k.bwd) == (q.held, q.fwd, q.bwd)
        end
        rk(sh, n) = [Int(min(4.0^j, 4.0^(n - j), sh.held[j])) for j in 1:(n - 1)]
        # the figure of the comments: the McWeeny update at χ = 500 on 24 sites in ComplexF64,
        # at a binding maxdim (750 columns): 92 GB of sketches, 188 GB with the transients
        u = qshape(bond(24, 500), bond(24, 1000), 2)
        @test 91e9 < 16 * 750 * sum(u.held) < 93e9
        @test 187e9 < _TBL._sketch_pass_bytes(u, 750, rk(u, 24), ComplexF64) < 189e9
        # full rank on 8 sites in ComplexF64 at 256 columns: 1.3 GiB, the forward step at the
        # widest site (counting four sketches of the widest bond would give 4.3 GiB)
        f = qshape(bond(8, Inf), bond(8, Inf), 2)
        @test 1.2 * 2^30 < _TBL._sketch_pass_bytes(f, 256, rk(f, 8), ComplexF64) < 1.4 * 2^30
    end

    H5 = _sl_gapped(5)
    A, B = H5.mpo, _TBL.purification_initial_guess(H5; maxdim = 16)
    ckw = (; cutoff = 1e-10, maxdim = 16)

    @testset "the kernel stops before a pass over the limit" begin
        inf = Ref{Any}(nothing)
        P = _TBL._sketch_product(A, B; ckw..., info = inf)
        @test !inf[].lean
        Pl = _TBL._sketch_product(A, B; ckw..., limit = inf[].bytes)   # at the limit: as it was
        @test _sl_dense(Pl) == _sl_dense(P)
        r = _TBL._sketch_product(A, B; ckw..., limit = 0.0)
        @test r isa _TBL._OverLimit
        @test 0 < r.bytes <= inf[].bytes
        Pl = _TBL._sketch_product(A, B; ckw..., limit = r.bytes)       # what it needs: run
        @test Pl isa MPO
        @test norm(_sl_dense(Pl) - _sl_dense(P)) < 1e-4 * norm(_sl_dense(P))
        @test _TBL._sketch_product(A, B; ckw..., limit = prevfloat(r.bytes)) isa _TBL._OverLimit
        # a first pass that comes out short (guess = 1: 11 columns, where H²·H² has bonds of rank
        # 16) and doubles: the limit is checked again before the wider pass, and the flags
        # `info` are left as they were
        Q = _TBL._sketch_product(A, A; cutoff = 1e-12)
        inf = Ref{Any}(nothing)
        _TBL._sketch_product(Q, Q; ckw..., guess = 1, info = inf)
        @test inf[].passes >= 2
        r1 = _TBL._sketch_product(Q, Q; ckw..., guess = 1, limit = 0.0)
        inf = Ref{Any}(:untouched)
        r2 = _TBL._sketch_product(Q, Q; ckw..., guess = 1, limit = r1.bytes, info = inf)
        @test r2 isa _TBL._OverLimit
        @test r2.bytes > r1.bytes
        @test inf[] === :untouched
    end

    @testset "the loop's product" begin
        lkw = (; ckw..., seed = 3, name = "McWeeny")
        P, fell = _TBL._loop_product(A, B; product = :sketch, limit = nothing, info = nothing, lkw...)
        @test !fell
        @test _sl_dense(P) == _sl_dense(_TBL._mpo_product(A, B; alg = :sketch, seed = 3, ckw...))
        P, fell = _TBL._loop_product(A, B; product = :sketch, limit = 2.0^32, info = nothing, lkw...)
        @test !fell
        P, fell = _TBL._loop_product(A, B; product = :densitymatrix, limit = 0.0, info = nothing,
                                     lkw...)
        @test !fell
        info = Ref{Any}((; capped = true, blind = true))
        (Z, fell) = @test_logs (:info, r"computed by the zip-up \(assembled as for product = :lean, then") _TBL._loop_product(
            A, B; product = :sketch, limit = 0.0, info, lkw...)
        @test fell
        @test info[] === nothing                               # the flags of the sketch: cleared
        Zr = _TBL._lean_product(A, B; cutoff = 1e-10, maxdim = 16)
        ITensorMPS.truncate!(Zr; cutoff = 1e-10, maxdim = 16)
        @test _sl_dense(Z) == _sl_dense(Zr)
        # below 1e-11 the zip-up runs at 1e-11, which the note names, and the closing
        # truncation at the loop's cutoff; no warning of _lean_product's
        (Z, _) = @test_logs (:info, r"at cutoff 1e-11 rather than the loop's 1\.0e-13") _TBL._loop_product(
            A, B; product = :sketch, limit = 0.0, info = nothing, merge(lkw, (; cutoff = 1e-13))...)
        Zr = _TBL._lean_product(A, B; cutoff = 1e-11, maxdim = 16)
        ITensorMPS.truncate!(Zr; cutoff = 1e-13, maxdim = 16)
        @test _sl_dense(Z) == _sl_dense(Zr)
        # factors that do not commute: the fallback is A·B, as the sketch is
        Zm = MPO(H5.sites, [i == 1 ? "Z" : "Id" for i in 1:5])
        Bn = _TBL._sum_terms(A, Zm; cutoff = 1e-12)
        Ad, Bd = _sl_dense(A), _sl_dense(Bn)
        @test norm(Ad * Bd - Bd * Ad) > 0.1 * norm(Ad * Bd)
        (Z, _) = with_logger(NullLogger()) do
            _TBL._loop_product(A, Bn; product = :sketch, limit = 0.0, info = nothing, lkw...)
        end
        @test norm(_sl_dense(Z) - Ad * Bd) < 1e-4 * norm(Ad * Bd)
        @test norm(_sl_dense(_TBL._sketch_product(A, Bn; ckw...)) - Ad * Bd) < 1e-4 * norm(Ad * Bd)
        # a loop that fell back names these products when it stops above tol, at a binding
        # maxdim too
        zipup = "some products were computed by the zip-up, at a cutoff of at least 1e-11"
        logs, _ = _sl_logs(() -> _TBL._warn_not_purified("McWeeny", 1e-12, 1e-10, 100, A, 1e-3, 5,
                                                         "stalled"; fell = true))
        @test length(logs) == 1 && occursin(zipup, logs[1].message)
        @test !occursin("densitymatrix", logs[1].message)
        logs, _ = _sl_logs(() -> _TBL._warn_not_purified("McWeeny", 1e-12, 1e-10, maxlinkdim(A), A,
                                                         1e-3, 5, "stalled"; fell = true))
        @test length(logs) == 1 && occursin("raise maxdim", logs[1].message) &&
              occursin(zipup, logs[1].message)
        logs, _ = _sl_logs(() -> _TBL._warn_not_purified("McWeeny", 1e-12, 1e-10, 100, A, 1e-3, 5,
                                                         "stalled"))
        @test length(logs) == 1 && occursin("product = :densitymatrix", logs[1].message) &&
              !occursin(zipup, logs[1].message)
        # the floored cutoff has a note of its own, so that it is announced after a note
        # without it
        logs, _ = _sl_logs() do
            _TBL._loop_product(A, B; product = :sketch, limit = 0.0, info = nothing, lkw...)
            _TBL._loop_product(A, B; product = :sketch, limit = 0.0, info = nothing,
                               merge(lkw, (; cutoff = 1e-13))...)
        end
        @test [l.id for l in logs] == [:purification_sketch_limit, :purification_sketch_limit_floor]
    end

    H = _sl_gapped(6)
    kw = (; maxdim = 16)
    ρs = mcweeny_purify(H; kw..., product = :sketch)

    @testset "below the limit the default is the sketch" begin
        ρd = mcweeny_purify(H; kw...)
        @test _sl_dense(ρd) == _sl_dense(ρs)
        @test _TBL._DENSITY_PRODUCT[ρd] === :sketch
    end

    # a pass that holds every sketch would need up to 0.3 MB here: at 128 kB the products
    # recompute and stay sketched, where 0.3.1 computed them by the zip-up (8e-5 off)
    @testset "a limit that only a recomputing pass fits keeps the sketch" begin
        logs, ρm = _sl_logs(() -> _sl_with_limit(() -> mcweeny_purify(H; kw...), 2.0^17))
        @test _sl_notes(logs) == 0
        @test _TBL._DENSITY_PRODUCT[ρm] === :sketch
        @test norm(_sl_dense(ρm) - _sl_dense(ρs)) < 1e-10 * norm(_sl_dense(ρs))
        # one product of the loop's kind at half the memory of its whole pass: it recomputes,
        # and is neither a zip-up nor narrowed
        M = _TBL._dsum(3.0 * ρs,
                       -2.0 * _TBL._sketch_product(ρs, ρs; cutoff = 1e-12, maxdim = 16))
        info = Ref{Any}(nothing)
        step(limit) = _TBL._loop_product(ρs, M; product = :sketch, limit, info, cutoff = 1e-12,
                                         maxdim = 16, seed = 1, name = "McWeeny")
        Yw, fell, changed = step(Inf)
        whole = info[].bytes
        @test !fell && !changed && !info[].lean
        Yl, fell, changed = step(whole / 2)
        @test !fell && !changed && info[].lean && info[].bytes <= whole / 2
        @test norm(_sl_dense(Yl) - _sl_dense(Yw)) < 1e-10 * norm(_sl_dense(Yw))
    end

    # a limit that some first sketches fit only when narrowed: no zip-up and no note, but the
    # projector is not the one of `product = :sketch`, and a request for that does not get it
    @testset "a limit that narrows a sketch marks the projector" begin
        H._density_cache = nothing
        logs, ρn = _sl_logs(() -> _sl_with_limit(() -> _TBL.get_density(H; kw...), 2.0^16.5))
        @test _sl_notes(logs) == 0
        @test _TBL._DENSITY_PRODUCT[ρn] === :sketch_limited
        @test norm(_sl_dense(ρn) - _sl_dense(ρs)) < 1e-5 * norm(_sl_dense(ρs))
        @test _TBL.get_density(H; kw...) === ρn
        @test _TBL.get_density(H; kw..., product = :sketch) !== ρn
        H._density_cache = nothing
    end

    @testset "above it the default's products are zip-ups" begin
        logs, ρl = _sl_logs(() -> _sl_with_limit(() -> mcweeny_purify(H; kw...), 0.0))
        @test _sl_notes(logs) >= 1
        P = _sl_dense(ρl)
        @test P != _sl_dense(ρs)
        @test norm(P * P - P) < 1e-3 * norm(P)                  # still a projector
        @test norm(P - _sl_dense(ρs)) < 1e-3 * norm(P)          # and the same one
        @test abs(tr(P) - 32) < 1e-2                            # half filling of 64 states
        @test _TBL._DENSITY_PRODUCT[ρl] === :sketch_limited
        # deterministic: the choice follows from the run
        ρl2 = with_logger(NullLogger()) do
            _sl_with_limit(() -> mcweeny_purify(H; kw...), 0.0)
        end
        @test _sl_dense(ρl2) == P
        # a product = :sketch you pass is not limited
        logs, ρe = _sl_logs(() -> _sl_with_limit(() -> mcweeny_purify(H; kw..., product = :sketch),
                                                 0.0))
        @test _sl_notes(logs) == 0
        @test _sl_dense(ρe) == _sl_dense(ρs)
        # SP2
        logs, ρ2 = _sl_logs(() -> _sl_with_limit(() -> sp2_purify(H; kw...), 0.0))
        @test _sl_notes(logs) >= 1
        P2 = _sl_dense(ρ2)
        @test norm(P2 * P2 - P2) < 1e-3 * norm(P2)
        @test _TBL._DENSITY_PRODUCT[ρ2] === :sketch_limited
        logs, _ = _sl_logs(() -> _sl_with_limit(() -> sp2_purify(H; kw..., product = :sketch), 0.0))
        @test _sl_notes(logs) == 0
    end

    @testset "the density cache" begin
        H._density_cache = nothing
        ρl = with_logger(NullLogger()) do
            _sl_with_limit(() -> _TBL.get_density(H; kw...), 0.0)
        end
        @test _TBL._DENSITY_PRODUCT[ρl] === :sketch_limited
        @test _TBL.get_density(H; kw...) === ρl                 # the default reuses it
        # an explicit :sketch does not, and is not limited
        logs, ρe = _sl_logs(() -> _sl_with_limit(() -> _TBL.get_density(H; kw..., product = :sketch),
                                                 0.0))
        @test _sl_notes(logs) == 0
        @test ρe !== ρl
        @test _sl_dense(ρe) == _sl_dense(ρs)
        @test _TBL.get_density(H; kw...) === ρe
    end

    @testset "every entry point: the default limited, :sketch not" begin
        Hd = _sl_gapped(5)
        Hs = get_Hamiltonian("chain_1d", 1.0; L = 4)
        with_logger(NullLogger()) do; add_spin!(Hs); end
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 4, scale = 4.0)
        _TBL.add_interaction!(Hc, 1.0)
        Hw = get_Hamiltonian("chain_1d", 1.0; L = 4)
        Hp = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
        calls = [
            "get_density"     => p -> (Hd._density_cache = nothing;
                                       _TBL.get_density(Hd; kw..., product = p)),
            "_get_projector(:sp2)" => p -> (Hd._density_cache = nothing;
                                       _TBL._get_projector(Hd; method = :sp2, kw..., product = p)),
            "_get_projector(:mcweeny)" => p -> (Hd._density_cache = nothing;
                                       _TBL._get_projector(Hd; method = :mcweeny, kw..., product = p)),
            "sign_mpo"        => p -> _TBL.sign_mpo(Hd.mpo, collect(Hd.sites); scale = 3.5, kw...,
                                                    product = p),
            "get_dos_drho"    => p -> _TBL.get_dos_drho(Hd, 0.5; kw..., product = p),
            "get_ldos_drho"   => p -> _TBL.get_ldos_drho(Hd, 0.5; kw..., product = p),
            "scf :magnetic"   => p -> get_scf(Hs, 1.0, :magnetic; maxiters = 1, verbose = false,
                                              product = p),
            "scf :cdw"        => p -> get_scf(Hc, :cdw; density_method = :mcweeny, maxiters = 1,
                                              verbose = false, product = p),
            "scf :swave"      => p -> get_scf(Hw, 2.0, :swave; maxiters = 1, verbose = false,
                                              product = p),
            "scf :pwave"      => p -> get_scf(Hp, 0.5, :pwave; maxiters = 1, verbose = false,
                                              product = p),
        ]
        for (name, f) in calls
            logs, _ = _sl_logs(() -> _sl_with_limit(() -> f(nothing), 0.0))
            @test (name, _sl_notes(logs) >= 1) == (name, true)
            logs, _ = _sl_logs(() -> _sl_with_limit(() -> f(:sketch), 0.0))
            @test (name, _sl_notes(logs)) == (name, 0)
        end
    end
end
