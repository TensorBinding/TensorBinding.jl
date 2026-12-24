# A sketched purification whose last product was cut at `maxdim` on a bond deeper than the
# sketch's test vectors see warns, once (0.3.1). On a gapped chain of 2^16 to 2^60 sites at
# maxdim 6 to 10 such runs returned end entries 1e-2 to 0.8 off the exact projector with no
# warning (the runs converge below tol); at a maxdim the bond stays below they are 1e-4 off
# and stay quiet, as does a register the test vectors see whole at a binding bond.
module SketchBlindWarningTests

using Test, TensorBinding, ITensors, ITensorMPS, Logging
const TB = TensorBinding

# the chain with on-site +1/−1 on even/odd sites (gap 2)
function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end

blind_warnings(f) = filter(l -> occursin("cut the bond of its last product", string(l.message)),
                           first(Test.collect_test_logs(f; min_level = Logging.Warn)))

@testset "sketched purification at a binding maxdim on a deep register" begin
    H = gapped(24)
    for (run, name) in ((() -> mcweeny_purify(H; maxdim = 6), "McWeeny"),
                        (() -> sp2_purify(H; maxdim = 6), "SP2"))
        logs = blind_warnings(run)
        @test length(logs) == 1
        @test startswith(string(logs[1].message), "$name purification (product = :sketch)")
    end
    # the bond below maxdim: quiet
    @test isempty(blind_warnings(() -> mcweeny_purify(H; maxdim = 16)))
    @test isempty(blind_warnings(() -> sp2_purify(H; maxdim = 16)))
    # another product: quiet
    @test isempty(blind_warnings(() -> mcweeny_purify(H; maxdim = 6, product = :zipup)))
    # a register the test vectors see whole (2^10 states), the bond at maxdim: quiet
    Hh = get_Hamiltonian("honeycomb", 1.0; L = 10, layout = :auto)
    with_logger(NullLogger()) do
        add_onsite!(Hh, 0.5; sublat = 1)
        add_onsite!(Hh, -0.5; sublat = 2)
    end
    @test isempty(blind_warnings(() -> sp2_purify(Hh; maxdim = 32)))
end

end # module
