# A 32-bit start purified on the host warns on a deep register (0.3.1). The loop runs in the
# start's element type, which does not resolve the chain ends and the carries of a register of
# more than about 2^24 states (on a gapped chain the McWeeny result was 4e-3 to 5e-2 off the
# Float64 one at 2^28–2^40 sites, whatever the cutoff). The TBHamiltonian methods build a
# Float64 start and stay quiet.
module PurificationPrecisionTests

using Test, TensorBinding, ITensors, ITensorMPS, NDTensors, Logging
const TB = TensorBinding

to32(M) = MPO([NDTensors.Adapt.adapt(Float32, t) for t in M])
function precision_warnings(f)
    logs, _ = Test.collect_test_logs(f; min_level = Logging.Warn)
    return count(l -> occursin("does not resolve the boundary", string(l.message)), logs)
end

@testset "purification: a 32-bit start on a deep register warns" begin
    for (L, expect) in ((10, 0), (26, 1))
        H = get_Hamiltonian("ssh", (t = 1.0, d = -0.5); L, layout = :binary)
        TB._ensure_scale!(H)
        ρ0 = TB.purification_initial_guess(H)
        @test precision_warnings(() -> TB.mcweeny_purify(to32(ρ0); maxdim = 16)) == expect
        @test precision_warnings(() -> TB.sp2_purify(to32(ρ0), 2^(L - 1); maxdim = 16)) == expect
        @test precision_warnings(() -> TB.mcweeny_purify(ρ0; maxdim = 16)) == 0
        # a Float32 H through the TBHamiltonian method: the start is promoted, no warning
        H32 = TB.TBHamiltonian(H; mpo = to32(H.mpo))
        @test precision_warnings(() -> TB.mcweeny_purify(H32; maxdim = 16)) == 0
    end
end

end # module
