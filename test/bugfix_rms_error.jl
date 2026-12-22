# The SCF residual `rms_error` from the exact difference (0.3.1). Up to 0.3.0 it took `a - b`,
# ITensorMPS's density-matrix sum, which truncates against the norms of the two profiles, so a
# difference far below them was partly or wholly dropped: the four SCF loops stop on it, and
# could stop on a residual they did not see (found in a DFTB loop: 3.6e-10 reported where the
# dense residual was 1.05e-7).
module RmsErrorTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

@testset "rms_error: the exact difference of two profiles" begin
    # a 1e-6 bump on 4 of 128 sites over a background of 0.5 (0.3.0 read 4.4e-8)
    L = 7
    s = siteinds("Qubit", L)
    vb = fill(0.5, 2^L)
    va = copy(vb); va[[3, 40, 77, 120]] .+= 1e-6
    a = MPS(reshape(va, ntuple(_ -> 2, L)), s)
    b = MPS(reshape(vb, ntuple(_ -> 2, L)), s)
    @test TB.rms_error(a, b) ≈ norm(va - vb) / sqrt(2^L) rtol = 1e-6
    @test TB.rms_error(a, a) < 1e-14                      # a direct sum: zero to rounding

    # one site of a 2^30-site profile: 0.1 over 0.5, rms 0.1/2^15
    L = 30
    s = siteinds("Qubit", L)
    bg = TB.constant_mps(s, 0.5)
    site = MPS(s, [isodd(i) ? "1" : "0" for i in 1:L])
    a = TB._dsum(bg, 0.1 * site)
    @test TB.rms_error(a, bg) ≈ 0.1 / 2^15 rtol = 1e-6
    @test TB.rms_error(bg, a) ≈ 0.1 / 2^15 rtol = 1e-6
end

end # module
