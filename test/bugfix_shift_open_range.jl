# An open shift past the register is the zero operator (0.3.1). `build_shift_mpo` kept only
# the low L bits of q, so `shift_mpo(sites, q; cyclic = false)` with |q| ≥ 2^L was the open
# shift by |q| mod 2^L (by 2^L: the identity) instead of zero. A torus keeps the residue.
module ShiftOpenRangeTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

function shift_dense(L, q, cyclic)
    N = 2^L
    M = zeros(N, N)
    for n in 0:N-1
        m = n + q
        cyclic && (m = mod(m, N))
        0 <= m < N && (M[m+1, n+1] = 1.0)
    end
    return M
end

@testset "shift_mpo: open shift past the register" begin
    L = 3
    s = siteinds("Qubit", L)
    for q in (-11, -9, -8, -7, -3, 0, 3, 7, 8, 9, 11, 64)
        for cyclic in (false, true)
            K = TB.shift_mpo(s, q; cyclic)
            @test TB._mpo_dense_matrix(K) ≈ shift_dense(L, q, cyclic) atol = 1e-14
        end
    end
    # the positional builder and the pair helper take the same rule
    @test norm(TB.build_shift_mpo(s, 8, false)) == 0
    @test TB._mpo_dense_matrix(TB.build_shift_mpo(s, 9, true)) ≈ shift_dense(L, 1, true)
    K, Kd = TB.shift_pair_mpos(s, 8)
    @test norm(K) == 0 && norm(Kd) == 0
    # a large register: no overflow in the range test
    s62 = siteinds("Qubit", 62)
    @test norm(TB.shift_mpo(s62, 2^62; cyclic = false)) == 0
    @test maxlinkdim(TB.shift_mpo(s62, 2^61; cyclic = false)) == 2
end

# The hops built on such a shift vanish: the adders leave H as it was, with no NaN.
@testset "open hops past the register add nothing" begin
    for layout in (:binary, :auto)
        H = get_Hamiltonian("chain_1d", 1.0; L = 4, layout)
        M0 = TB._mpo_dense_matrix(H.mpo)
        for nn in (16, 40)
            add_hopping!(H, 0.3; nn)
            @test TB._mpo_dense_matrix(H.mpo) ≈ M0 atol = 1e-12
        end
        add_nh_nonreciprocal_hopping!(H, 1.0, 0.5; nn = 16)
        M1 = TB._mpo_dense_matrix(H.mpo)
        @test M1 ≈ M0 atol = 1e-12
        @test !any(isnan, M1)
    end
end

end # module
