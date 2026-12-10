# The Chern-marker operator path (0.3): the marker operator is assembled from up to 24 MPO × MPO
# zip-up products, which neither `cutoff` nor `maxdim` controls (local errors of 3e-2 to 0.3 on a
# 16 × 16 Chern insulator from the exact P; review of the P·P products, 7 Dec 2026). It warns
# once per session, and the docstrings name `sequential = true`, the column evaluation, as the
# route for local markers. The warning changes no value.
module MarkerOperatorWarningTests

using Test, Logging, TensorBinding
using TensorBinding: get_Hamiltonian, chern_marker

@testset "Chern marker: the operator path warns, the column evaluation does not" begin
    Lx, Ly = 2, 2
    Nx     = 2^Lx
    H  = get_Hamiltonian("chernhex", (t=1.0, t2=0.3, ms=0.1,
                                      uniformhaldane=true, uniformsemenoff=true);
                         L=Lx + Ly, Lx=Lx, Ly=Ly)
    xf = (i, _) -> Float64(mod(i, Nx))
    yf = (i, _) -> Float64(div(i, Nx))
    kw = (method=:mcweeny, maxdim=64, cutoff=1e-10)
    marker(C) = [real(C(α)) for α in 1:H.N]
    pat = (:warn, r"marker operator is assembled from MPO × MPO zip-up products")

    # a fresh TestLogger per @test_logs: maxlog = 1 does not hide the warning here
    C_seq  = @test_logs min_level = Logging.Warn chern_marker(H, xf, yf; sequential=true, kw...)
    C_op   = @test_logs pat match_mode = :any chern_marker(H, xf, yf; kw...)
    C_flat = @test_logs pat match_mode = :any chern_marker(H, xf, yf; quenched=false, kw...)

    # on these 32 states the two quenched evaluations agree (2e-6 apart, 10 Dec 2026)
    @test marker(C_seq) ≈ marker(C_op) atol = 1e-5
    @test all(isfinite, marker(C_flat))
end

end # module
