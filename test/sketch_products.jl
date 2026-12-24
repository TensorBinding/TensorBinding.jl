using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: _sketch_sum, _sketch_mpo_sum, _sketch_apply, _sketch_product,
                     _sketch_vectors, _sketch_size

# Successive randomized compression of sums of MPO–MPS and MPO–MPO products (0.3.1): exact
# where nothing is cut, within a few percent of the SVD truncation of the exact product where
# something is, bit-identical for the same seed.
@testset "sketched products (SRC)" begin
    Random.seed!(20261217)
    densev(ψ::MPS, s) = vec(Array(prod(ψ), s...))
    densem(M::MPO, s) = vec(Array(prod(M), prime.(s)..., s...))
    rel(a, b) = norm(a - b) / norm(b)
    function randmpo(::Type{T}, s, w) where {T}
        n = length(s)
        l = [Index(w, "Link,l=$j") for j in 1:(n - 1)]
        MPO(map(1:n) do j
            legs = Index[i for i in (j > 1 ? l[j - 1] : nothing, prime(s[j]), s[j],
                                     j < n ? l[j] : nothing) if i !== nothing]
            ITensor(randn(T, dim.(legs)...) / 2, legs...)
        end)
    end
    exact(W::MPO, x::MPS) = apply(W, x; alg = "naive", truncate = false)
    exact(A::MPO, B::MPO) = apply(A, B; alg = "naive", truncate = false)

    @testset "test vectors" begin
        G = _sketch_vectors(Float64, 4, 7, 0, 3)
        @test eltype(G) == ComplexF64                                  # complex for real sums too
        @test all(c -> norm(c) ≈ 2, eachcol(G))
        @test all(abs.(G[:, [1, 5]]) .≈ 1)                             # every 4th: phase vectors
        @test !any(c -> all(abs.(c) .≈ 1), eachcol(G[:, [2, 3, 4, 6, 7]]))
        @test _sketch_vectors(Float64, 4, 12, 0, 3)[:, 1:7] == G      # nested
        @test _sketch_vectors(Float64, 4, 7, 1, 3) != G                # seeded
        @test _sketch_vectors(Float64, 4, 7, 0, 4) != G                # per site
        @test _sketch_vectors(ComplexF64, 4, 7, 0, 3) == G
        @test eltype(_sketch_vectors(Float32, 4, 7, 0, 3)) == ComplexF32
        # the generator is the package's own, not Julia's RNG: pinned values
        @test _sketch_vectors(Float64, 2, 3, 0, 1) ≈
              [-0.4691862691251514-0.8830992270772413im 0.1381420267451494-0.9245882628466524im 0.16074545672844076+0.16744439847225606im;
               -0.05896604679108816-0.9982599888435032im -0.9715819806826794+0.42671041640165525im -1.1523844708835942-0.7862145399493495im] rtol = 1e-13
        @test _sketch_size(10) == 20 && _sketch_size(40) == 60

        # a real term carries the real and imaginary parts of the complex sketch (columns
        # 2l − 1, 2l): the same numbers as the complex method on the complexified arrays
        Ω  = _sketch_vectors(Float64, 2, 4, 0, 1)
        x  = randn(3, 2, 5)
        for w in (nothing, randn(2, 2, 2, 3))
            S  = randn(3, w === nothing ? 1 : 2, 8)
            Sc = complex.(S[:, :, 1:2:end], S[:, :, 2:2:end])
            y  = TensorBinding._sketch_left(S, w, x, Ω)
            yc = TensorBinding._sketch_left(Sc, w === nothing ? nothing : complex(w), complex(x), Ω)
            @test y[:, :, 1:2:end] ≈ real(yc) rtol = 1e-13
            @test y[:, :, 2:2:end] ≈ imag(yc) rtol = 1e-13
        end
    end

    @testset "exact where nothing is cut ($T)" for T in (Float64, ComplexF64)
        s = siteinds("Qubit", 8)
        x = random_mps(T, s; linkdims = 6)
        W = randmpo(T, s, 4)
        y = _sketch_apply(W, x; cutoff = 0.0)
        @test siteinds(y) == s
        @test rel(densev(y, s), densev(exact(W, x), s)) < 1e-12
        @test ITensorMPS.ortho_lims(y) == 8:8
        @test sqrt(abs(inner(y, y))) ≈ norm(y[8]) rtol = 1e-12           # left-orthonormal

        # a sum with an identity term and a complex coefficient
        x2, x3 = random_mps(T, s; linkdims = 3), random_mps(T, s; linkdims = 5)
        W2 = randmpo(T, s, 3)
        c = T <: Complex ? 0.5 - 0.25im : -0.5
        y = _sketch_sum([(2.0, W, x), (c, nothing, x2), (1, W2, x3)]; cutoff = 0.0)
        ref = 2 .* densev(exact(W, x), s) .+ c .* densev(x2, s) .+ densev(exact(W2, x3), s)
        @test eltype(y[1]) == (T <: Complex ? ComplexF64 : Float64)
        @test rel(densev(y, s), ref) < 1e-12

        # a cancelling sum
        z = _sketch_sum([(1.0, W, x), (-1.0, W, x)]; cutoff = 0.0)
        @test norm(densev(z, s)) < 1e-12 * norm(densev(exact(W, x), s))

        # MPO × MPO, alone and with an identity term
        s6 = siteinds("Qubit", 6)
        A, B = randmpo(T, s6, 3), randmpo(T, s6, 5)
        P = _sketch_product(A, B; cutoff = 0.0)
        @test rel(densem(P, s6), densem(exact(A, B), s6)) < 1e-12
        P = _sketch_mpo_sum([(1.0, A, B), (2.0, nothing, B)]; cutoff = 0.0)
        @test rel(densem(P, s6), densem(exact(A, B), s6) .+ 2 .* densem(B, s6)) < 1e-12
        @test ITensorMPS.ortho_lims(P) == 6:6

        # one site
        s1 = siteinds("Qubit", 1)
        x1, W1 = random_mps(T, s1), randmpo(T, s1, 1)
        @test rel(densev(_sketch_apply(W1, x1; cutoff = 0.0), s1), densev(exact(W1, x1), s1)) < 1e-14
    end

    @testset "truncation: near the SVD of the exact product" begin
        s = siteinds("Qubit", 12)
        x = random_mps(ComplexF64, s; linkdims = 16)
        W = randmpo(ComplexF64, s, 5)
        E = exact(W, x)
        e = densev(E, s)
        for m in (8, 24)
            best = truncate!(copy(E); maxdim = m)
            r = Ref{Any}()
            y = _sketch_apply(W, x; cutoff = 0.0, maxdim = m, info = r)
            @test maxlinkdim(y) <= m
            @test rel(densev(y, s), e) <= 1.5 * rel(densev(best, s), e)
            @test r[].sketch <= _sketch_size(m)
        end
        best = truncate!(copy(E); cutoff = 1e-6)
        y = _sketch_apply(W, x; cutoff = 1e-6)
        @test rel(densev(y, s), e) <= 1.25 * rel(densev(best, s), e)
        @test maxlinkdim(y) <= maxlinkdim(best) + 2
    end

    @testset "the sketch grows while short" begin
        s = siteinds("Qubit", 10)
        x = random_mps(s; linkdims = 8)
        W = randmpo(Float64, s, 4)
        r = Ref{Any}()
        y = _sketch_apply(W, x; cutoff = 0.0, guess = 1, info = r)
        @test r[].passes > 1
        @test rel(densev(y, s), densev(exact(W, x), s)) < 1e-12
    end

    @testset "same seed, same bits" begin
        s = siteinds("Qubit", 10)
        x = random_mps(ComplexF64, s; linkdims = 12)
        W = randmpo(ComplexF64, s, 4)
        y1 = _sketch_apply(W, x; cutoff = 1e-8, maxdim = 20)
        y2 = _sketch_apply(W, x; cutoff = 1e-8, maxdim = 20)
        @test all(j -> array(y1[j]) == array(y2[j]), 1:10)
        y3 = _sketch_apply(W, x; cutoff = 1e-8, maxdim = 20, seed = 7)
        @test rel(densev(y3, s), densev(y1, s)) < 0.1
    end

    @testset "Float32" begin
        s = siteinds("Qubit", 8)
        x = random_mps(Float32, s; linkdims = 4)
        W = randmpo(Float32, s, 3)
        y = _sketch_sum([(1.0f0, W, x)]; cutoff = 0.0)
        @test eltype(y[1]) == Float32
        @test rel(densev(y, s), densev(exact(W, x), s)) < 1e-5
    end

    @testset "argument checks" begin
        s, t = siteinds("Qubit", 6), siteinds("Qubit", 6)
        x, xt = random_mps(s; linkdims = 2), random_mps(t; linkdims = 2)
        W = randmpo(Float64, s, 2)
        @test_throws ArgumentError _sketch_sum([]; cutoff = 0.0)
        @test_throws ArgumentError _sketch_sum([(1.0, nothing, x), (1.0, nothing, xt)]; cutoff = 0.0)
        @test_throws ArgumentError _sketch_apply(W, xt; cutoff = 0.0)
        @test_throws ArgumentError _sketch_apply(W, x; cutoff = 0.0, maxdim = 0)
        @test_throws ArgumentError _sketch_sum([(1.0, W, W)]; cutoff = 0.0)
        @test_throws ArgumentError _sketch_mpo_sum([(1.0, W, x)]; cutoff = 0.0)
    end

    # delta (Diag) tensors on the CPU, as interleave_mpo writes them: on the host, not on a
    # device (they were refused as device tensors)
    @testset "Diag storage" begin
        s  = siteinds("Qubit", 5)
        Iδ = MPO([delta(s[j]', s[j]) for j in 1:5])
        W  = randmpo(Float64, s, 3)
        @test TensorBinding._check_sketch_host(Iδ) === nothing
        @test rel(densem(_sketch_product(W, Iδ; cutoff = 0.0), s), densem(W, s)) < 1e-12
        @test rel(densem(_sketch_product(Iδ, W; cutoff = 0.0), s), densem(W, s)) < 1e-12
        x  = random_mps(s; linkdims = 3)
        @test rel(densev(_sketch_apply(Iδ, x; cutoff = 0.0), s), densev(x, s)) < 1e-12
    end
end

# The sketches of the left blocks are held until the backward pass (0.3.1): a warning, once,
# when they would take more than half of the free memory; a small product is quiet.
struct _SketchFakeCore
    dims::NTuple{3,Int}
end
Base.size(c::_SketchFakeCore, k::Int) = c.dims[k]
@testset "sketched products: memory warning" begin
    big = 2^20 * 32                      # the bond of the exact product at each cut
    cols = cld(Int(Sys.free_memory() ÷ 16), big)   # enough test vectors to hold it all
    terms = [(1.0, nothing, [_SketchFakeCore((1, 2, big)) for _ in 1:3])]
    @test_logs (:warn, r"sketches of its left blocks") TensorBinding._warn_sketch_memory(
        terms, 3, cols, ComplexF64)
    small = [(1.0, nothing, [_SketchFakeCore((1, 2, 8)) for _ in 1:3])]
    @test_logs TensorBinding._warn_sketch_memory(small, 3, 24, ComplexF64)
end
