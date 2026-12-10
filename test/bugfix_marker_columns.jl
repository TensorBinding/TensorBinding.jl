# The column evaluation of the Chern marker (0.3, `evaluation = :columns`; port of Tiago Antão's
# local marker, APSOS shared copy): the marker of an orbital α from the column and the row of P at
# α (P|α⟩, P†|α⟩) and one exact bracket ⟨u|P|v⟩, instead of operator products. It must equal the
# marker's definition, Re 2πiΛ²⟨α|Q A P B Q − P A Q B P|α⟩/A_cell with A = sin((x̂ − x_α)/Λ),
# B = sin((ŷ − y_α)/Λ), for the same P, Hermitian or not, in the binary and the anti-mirror
# layouts, with a sublattice factor and with orbital coordinates off the cell's position. The
# reference reads P in label order (layout_matrix), not through the probes of the code. The
# columns are truncated at `column_cutoff` only (not `cutoff` or `maxdim`; Fable review,
# 10 Dec 2026), and the `evaluation` keyword leaves the 0.2 paths bit for bit.
module MarkerColumnsTests

using Test, Logging, Random, LinearAlgebra, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, chern_marker, get_C_op_MPO_from_P

const LAM = 10.0

# a dense operator in the chain order of _mpo_dense_matrix as an MPO on the chain sites `kets`
function to_mpo(X::AbstractMatrix, kets)
    rs = reverse(kets)
    T = ITensor(reshape(Matrix{ComplexF64}(X), dim.(rs)..., dim.(rs)...), prime.(rs)..., rs...)
    return MPO(T, collect(kets); cutoff = 1e-15)
end

# the marker of every cell by its definition, from P in label order (state 1 + n + N·(s − 1))
function dense_marker(H, P::MPO, xf, yf)
    Pl = TB.layout_matrix(H, P)
    N = 2^H.L; nsub = TB.has_aux(H, :sublattice) ? TB.aux_dim(H, :sublattice) : 1
    xp(n) = xf(n * nsub, 0); yp(n) = yf(n * nsub, 0)       # the position operators' value on cell n
    xc = [xp((j - 1) % N) for j in 1:N*nsub]; yc = [yp((j - 1) % N) for j in 1:N*nsub]
    a1 = (xp(1) - xp(0), yp(1) - yp(0)); a2 = (xp(2^H.Lx) - xp(0), yp(2^H.Lx) - yp(0))
    Acell = abs(a1[1] * a2[2] - a1[2] * a2[1])
    Q = I - Pl
    C = zeros(N)
    for n in 0:N-1, s in 1:nsub
        j = 1 + n + N * (s - 1); i = n * nsub + s - 1
        a = sin.((xc .- xf(i, 0)) ./ LAM); b = sin.((yc .- yf(i, 0)) ./ LAM)
        # (Q A P B Q − P A Q B P)[j, j], row j of Q and P unconjugated
        z = transpose(Q[j, :] .* a) * (Pl * (b .* Q[:, j])) - transpose(Pl[j, :] .* a) * (Q * (b .* Pl[:, j]))
        C[n+1] += real(2im * π * LAM^2 * z) / Acell
    end
    return C
end

function exact_projector(H)
    Hd = TB._mpo_dense_matrix(H.mpo)
    E = eigen(Hermitian((Hd + Hd') / 2))
    V = E.vectors[:, 1:count(<(0), E.values)]
    return to_mpo(V * V', TB._mpo_ket_sites(H.mpo))
end

function columns(H, P, xf, yf; kw...)
    C = get_C_op_MPO_from_P(P, H.L, H.sites, xf, yf; Lambda = LAM, evaluation = :columns, kw...)
    return [real(C(uc)) for uc in 1:2^H.L]
end
# the anti-mirror layout goes through chern_marker's internal call (get_C_op_MPO_from_P reads
# H.sites as label bits)
function columns_layout(H, P, xf, yf)
    C = TB._chern_marker(P, H.L, H.sites, xf, yf; Λ = LAM, evaluation = :columns, layout_H = H)
    return [real(C(uc)) for uc in 1:2^H.L]
end
marker(H, P, xf, yf) = TB._in_layout(H) ? columns_layout(H, P, xf, yf) : columns(H, P, xf, yf)

chernhex(layout) = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.3, ms = 0.1, uniformhaldane = true,
                                                uniformsemenoff = true); L = 4, Lx = 2, Ly = 2, layout)
function haldane_honeycomb(layout; t2 = 0.2, M = 0.1)
    H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, Ly = 2, layout)
    add_onsite!(H, M; sublat = 1); add_onsite!(H, -M; sublat = 2)
    ν = Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1, (1, -1, 1, 1) => -1,
             (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1)
    add_hopping_2D!(H, (dx, dy, fs, ts) -> im * t2 * get(ν, (dx, dy, fs, ts), 0); Lx = 2, Ly = 2, nn = 2)
    H.scale = 4.0
    return H
end
xs(i, _) = Float64(mod(i, 4)); ys(i, _) = Float64(div(i, 4))

@testset "Chern marker: evaluation = :columns" begin
    @testset "the definition, for the same P ($layout)" for layout in (:binary, :auto)
        H = chernhex(layout)
        P = exact_projector(H)
        @test marker(H, P, xs, ys) ≈ dense_marker(H, P, xs, ys) atol = 1e-9
        # a non-Hermitian P (a truncated P is not Hermitian): P† gives the row
        Random.seed!(7)
        Pd = TB._mpo_dense_matrix(P); G = randn(ComplexF64, size(Pd)); G .*= 1e-2 * norm(Pd) / norm(G)
        Pn = to_mpo(Pd + G, TB._mpo_ket_sites(H.mpo))
        @test marker(H, Pn, xs, ys) ≈ dense_marker(H, Pn, xs, ys) atol = 1e-9
    end

    @testset "a sublattice factor, orbitals off the cell's position ($layout)" for layout in (:binary, :auto)
        H = haldane_honeycomb(layout)
        P = exact_projector(H)
        g = H.geometry_uc
        xg(i, _) = g(i + 1)[1]; yg(i, _) = g(i + 1)[2]
        @test marker(H, P, xg, yg) ≈ dense_marker(H, P, xg, yg) atol = 1e-9
        # the B atom off the cell's position: A|α⟩ = a|α⟩ with a ≠ 0
        xa(i, _) = g(i + 1)[1] + (isodd(i) ? 0.5 : 0.0); ya(i, _) = g(i + 1)[2] + (isodd(i) ? 0.2887 : 0.0)
        @test marker(H, P, xa, ya) ≈ dense_marker(H, P, xa, ya) atol = 1e-9
    end

    @testset "chern_marker(…; evaluation = :columns): no operator warning, the marker of its P ($layout)" for layout in (:binary, :auto)
        H = chernhex(layout)
        logs, C = Test.collect_test_logs(min_level = Logging.Warn) do
            chern_marker(H, xs, ys; method = :mcweeny, maxdim = 64, evaluation = :columns)
        end
        @test !any(l -> occursin("marker operator", string(l.message)), logs)
        @test [real(C(uc)) for uc in 1:16] ≈ dense_marker(H, H._density_cache, xs, ys) atol = 1e-9
    end

    @testset "column_cutoff, maxdim; agreement with sequential = true" begin
        H = chernhex(:binary)
        P = exact_projector(H)
        def = columns(H, P, xs, ys)
        # column_cutoff reaches the columns through both entry points; cutoff and maxdim do not
        coarse = columns(H, P, xs, ys; column_cutoff = 0.05)
        @test coarse != def
        C = TB._chern_marker(P, H.L, H.sites, xs, ys; Λ = LAM, evaluation = :columns, column_cutoff = 0.05)
        @test [real(C(uc)) for uc in 1:16] == coarse
        C = chern_marker(H, xs, ys; method = :mcweeny, maxdim = 64, evaluation = :columns, column_cutoff = 0.05)
        @test [real(C(uc)) for uc in 1:16] ≈ columns(H, H._density_cache, xs, ys; column_cutoff = 0.05) atol = 1e-14
        @test columns(H, P, xs, ys; maxdim = 1) == def
        @test columns(H, P, xs, ys; cutoff = 1e-2) == def
        # the same quantity as the sequential evaluation, for a Hermitian P
        seq = get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; Lambda = LAM, sequential = true)
        @test def ≈ [real(seq(uc)) for uc in 1:16] atol = 1e-4
    end

    @testset "the bulk of a 16 × 16 Chern insulator" begin
        H = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.2, ms = 0.1, uniformhaldane = true,
                                         uniformsemenoff = true); L = 8, Lx = 4, Ly = 4, layout = :binary)
        P = ITensors.@disable_warn_order exact_projector(H)      # dense: 16-index tensors
        x16(i, _) = Float64(mod(i, 16)); y16(i, _) = Float64(div(i, 16))
        C = get_C_op_MPO_from_P(P, H.L, H.sites, x16, y16; Lambda = LAM, evaluation = :columns)
        c = real(C(8 * 16 + 8 + 1))
        @test abs(abs(c) - 1) < 0.02
        @test c ≈ ITensors.@disable_warn_order(dense_marker(H, P, x16, y16))[8*16+8+1] atol = 1e-8
    end

    @testset "the 0.2 paths are unchanged" begin
        H = chernhex(:binary)
        P = exact_projector(H)
        vals(C) = [C(uc) for uc in 1:16]
        kw = (Lambda = LAM, maxdim = 64)
        seq = vals(get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw..., sequential = true))
        @test vals(get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw..., evaluation = :sequential)) == seq
        op = @test_logs (:warn, r"marker operator is assembled") match_mode = :any vals(
            get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw...))
        quiet(f) = with_logger(f, NullLogger())          # the operator path's warning
        @test quiet(() -> vals(get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw...,
                                                   evaluation = :operator))) == op
        # sequential = true with quenched = false runs the flat operator path, as up to 0.2
        flat = quiet(() -> vals(get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw..., quenched = false)))
        @test quiet(() -> vals(get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw..., quenched = false,
                                                   sequential = true))) == flat
    end

    @testset "argument checks" begin
        H = chernhex(:binary)
        P = exact_projector(H)
        f(; kw...) = get_C_op_MPO_from_P(P, H.L, H.sites, xs, ys; kw...)
        @test_throws ArgumentError f(evaluation = :foo)
        @test_throws ArgumentError f(evaluation = :columns, sequential = true)
        @test_throws ArgumentError f(evaluation = :columns, quenched = false)
        @test_throws ArgumentError f(evaluation = :sequential, quenched = false)
        @test_throws ArgumentError f(evaluation = :columns, pk_mpo = MPO(H.sites, "Id"))
        @test_throws ArgumentError f(column_cutoff = 1e-10)
        @test_throws ArgumentError f(evaluation = :sequential, column_cutoff = 1e-10)
        # chern_marker checks before it computes the projector
        H._density_cache = nothing
        @test_throws ArgumentError chern_marker(H, xs, ys; method = :mcweeny, evaluation = :foo)
        @test_throws ArgumentError chern_marker(H, xs, ys; method = :mcweeny, evaluation = :columns,
                                                quenched = false)
        @test_throws ArgumentError chern_marker(H, xs, ys; method = :mcweeny, column_cutoff = 1e-10)
        @test H._density_cache === nothing
    end
end

end # module
