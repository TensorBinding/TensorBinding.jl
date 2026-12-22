# haydock_cf's size-aware default cutoff (0.3.1). The zip-up step truncated at a fixed 1e-8,
# relative to the norm of H·Φₙ, and lost the carry hop of a chain from about 2^26 sites: b off
# by 0.41 from 2^28 for |x⟩⟨x| at the carry. `cutoff = nothing` is now min(1e-8, 0.1/D) for
# the zip-up (1e-8 for the sketch); the coefficients are exact to 1e-10 up to 2^60 sites.
module HaydockCutoffTests

using Test, TensorBinding, ITensors, ITensorMPS, Logging
const TB = TensorBinding

basis(s, n) = MPS(s, [string((n >> (length(s) - k)) & 1) for k in 1:length(s)])

@testset "haydock_cf: size-aware zip-up cutoff" begin
    L = 28
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    x = 2^(L - 1) - 1                                   # the carry 011…1
    p, p1 = basis(H.sites, x), basis(H.sites, x + 1)
    # a bond operator at the carry: not a basis operator, so the default is the zip-up
    S = +(outer(p', p1), outer(p1', p); alg = "directsum")
    @test TB._resolve_product(:haydock, nothing, H.mpo, S; start = S) === :zipup
    n = 8
    run(; kw...) = with_logger(NullLogger()) do
        TB.haydock_cf(H.mpo, S, n; maxdim = 64, kw...)
    end
    a, b = run()
    aref, bref = run(cutoff = 1e-14)                    # below 0.4/D: the carry is kept
    @test maximum(abs, b .- bref) < 1e-10
    @test maximum(abs, a .- aref) < 1e-12
    # the 0.3.0 default, for the record: the carry hop is lost
    _, b8 = run(cutoff = 1e-8)
    @test maximum(abs, b8 .- bref) > 0.1
    # a small register: the default is 1e-8, as before
    Hs = get_Hamiltonian("chain_1d", 1.0; L = 6, layout = :binary)
    Ss = MPO(Hs.sites, "Id")
    @test TB.haydock_cf(Hs.mpo, Ss, 4)[2] == TB.haydock_cf(Hs.mpo, Ss, 4; cutoff = 1e-8)[2]
end

end # module
