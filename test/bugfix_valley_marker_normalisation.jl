# valley_chern_marker evaluates ⟨α|PK C_op PK|α⟩ with PK = P (1 ± sign V)/2 P, a projector
# inside the occupied space. The marker operator is C_op = 2πi(Q X P Y Q − P X Q Y P), and
# PK·Q = 0 removes its first half; the second alone is half the Chern marker (checked below
# with dense matrices on the Haldane model, PK = P). Up to 0.2.2 the valley marker was that
# half; since 0.3 it is doubled: the occupied-band marker restricted to the valley's states. The test compares the MPO marker with a dense evaluation of
# the definition on gapped graphene (on-site ±0.5t, 8 × 8 cells), where the bulk value is
# the Berry flux through the half Brillouin zone around K over 2π: 0.303 at this size,
# 0.317 in the large-size limit (it was 0.152).
module ValleyMarkerNormalisationTests

using Test, LinearAlgebra, TensorBinding
const TB = TensorBinding

mean(x) = sum(x) / length(x)   # Statistics is not a test dependency

const l, Λ = 3, 15.0          # 2^l × 2^l cells; Λ of the sin-quenched positions
const n = 2^l
# the cells at least a quarter of the side away from every edge
const BULK = [uc for uc in 1:n^2 if n ÷ 4 <= (uc - 1) % n < n - n ÷ 4 &&
                                     n ÷ 4 <= (uc - 1) ÷ n < n - n ÷ 4]

honeycomb() = TB.get_Hamiltonian("honeycomb", (t = 1.0,); L = 2l, Lx = l, Ly = l)
function semenoff(; M = 0.5)
    H = honeycomb()
    TB.add_onsite!(H, +M; sublat = 1)
    TB.add_onsite!(H, -M; sublat = 2)
    return H
end
function haldane(; t2 = 0.1, phi = π / 2)
    H = honeycomb()
    ph = Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1, (1, -1, 1, 1) => -1,
              (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1)
    TB.add_hopping_2D!(H, (dx, dy, fs, ts) -> t2 * exp(im * phi * get(ph, (dx, dy, fs, ts), 0));
                       Lx = l, Ly = l, nn = 2)
    return H
end

dense(H, W = H.mpo) = (A = Matrix(TB.layout_matrix(H, W; order = :geometry)); (A + A') / 2)
function projector_below(A, e)
    E, U = eigen(Hermitian(A))
    return U[:, E .< e] * U[:, E .< e]'
end

# the marker of cell uc as get_C_op_MPO_from_P evaluates it (sin-quenched positions, summed
# over the cell's atoms): ⟨α|C_op|α⟩ without K, ⟨Kα|C_op|Kα⟩ with K
function dense_marker(H, P, uc; K = nothing)
    N = size(P, 1)
    geom = H.geometry_uc
    xs = [geom(i)[1] for i in 1:N]; ys = [geom(i)[2] for i in 1:N]
    p(i) = geom(2i + 1)                       # the first atom of cell i (0-indexed)
    a1 = p(1) .- p(0); a2 = p(n) .- p(0)
    Acell = abs(a1[1] * a2[2] - a1[2] * a2[1])
    C = 0.0
    for sub in 1:2
        α = (uc - 1) * 2 + sub
        a = Λ .* sin.((xs .- xs[α]) ./ Λ); b = Λ .* sin.((ys .- ys[α]) ./ Λ)
        v = K === nothing ? (e = zeros(ComplexF64, N); e[α] = 1; e) : K[:, α]
        Pv = P * v; Qv = v - Pv
        QXPYQ = dot(a .* Qv, P * (b .* Qv))
        PXQYP = dot(a .* Pv, b .* Pv - P * (b .* Pv))
        C += real(2im * π * (QXPYQ - PXQYP)) / Acell
    end
    return C
end

@testset "valley_chern_marker: the Chern marker of the valley's states (×2 since 0.3)" begin
    # the P X Q Y P half alone (K = P) is half the Chern marker, cell by cell (C ≈ −0.97 here)
    Hh = haldane()
    Ph = projector_below(dense(Hh), 0.0)
    Ch = [dense_marker(Hh, Ph, uc) for uc in BULK]
    @test mean(Ch) < -0.9
    @test maximum(abs, [2 * dense_marker(Hh, Ph, uc; K = Ph) for uc in BULK] - Ch) < 1e-10

    H = semenoff()
    P = projector_below(dense(H), 0.0)
    λ, W = eigen(Hermitian(dense(H, TB.get_valley_operator(H))))
    S = W * Diagonal([abs(x) < 1e-8 ? 0.0 : sign(x) for x in λ]) * W'
    PK = P * ((I + S) / 2) * P
    ref = [2 * dense_marker(H, P, uc; K = (PK + PK') / 2) for uc in BULK]
    @test mean(ref) ≈ 0.3034 atol = 1e-3

    CK = TB.valley_chern_marker(H; valley = :K, sequential = true, maxdim = 200, l = l,
                                Lambda = Λ)
    vals = [real(CK(uc)) for uc in BULK]
    # 1.8e-3 and 2.5e-4 here; where sign_mpo puts the 16 zero modes of V moves a cell by up to
    # 1e-2 and the mean by 2e-3. The half returned before 0.3 is 0.15 off.
    @test maximum(abs, vals - ref) < 2e-2
    @test mean(vals) ≈ mean(ref) atol = 3e-3
end

end # module
