# Keywords that were dropped without a word warn (0.3.1); the results are unchanged.
#   - get_Hamiltonian on the multi-atom lattices: `cutoff` (their build tolerance is `tol`)
#     and a boundary other than open (they are built open; `:obc` and `:OBC` are open);
#   - get_scf(…, :pwave) in the binary order: `distance` (the driver keeps distance = 1).
module IgnoredKeywordsTests

using Test, TensorBinding, ITensors, ITensorMPS, Logging
const TB = TensorBinding

function warnings_with(f, needle)
    logs, val = Test.collect_test_logs(f; min_level = Logging.Warn)
    return count(l -> occursin(needle, string(l.message)), logs), val
end
dense(H) = TB._mpo_dense_matrix(H.mpo)

@testset "get_Hamiltonian: multi-atom lattices warn on cutoff and boundary" begin
    for layout in (:binary, :auto)
        H0 = get_Hamiltonian("honeycomb", 1.0; L = 4, layout)
        n, H = warnings_with(() -> get_Hamiltonian("honeycomb", 1.0; L = 4, layout, cutoff = 1e-1),
                             "cutoff = 0.1 is ignored")
        @test n == 1
        @test dense(H) ≈ dense(H0) atol = 1e-12                  # built as before
        n, H = warnings_with(() -> get_Hamiltonian("kagome", 1.0; L = 4, layout,
                                                   boundary = :periodic), "boundary = :periodic")
        @test n == 1
        @test dense(H) ≈ dense(get_Hamiltonian("kagome", 1.0; L = 4, layout)) atol = 1e-12
        n, _ = warnings_with(() -> get_Hamiltonian("lieb", 1.0; L = 4, layout, boundary = :open,
                                                   tol = 1e-10), "is ignored")
        @test n == 0
        n, _ = warnings_with(() -> get_Hamiltonian("lieb", 1.0; L = 4, layout, bc = :OBC),
                             "is ignored")
        @test n == 0                                             # :OBC is open, as in the builders
    end
end

@testset "get_scf(…, :pwave): distance in the binary order warns" begin
    H = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
    run(; kw...) = TB.get_scf(H, 0.5, :pwave; maxiters = 1, verbose = false, kw...)
    n, _ = warnings_with(() -> run(distance = 2), "`distance` is not passed on")
    @test n == 1
    n, _ = warnings_with(() -> run(), "`distance` is not passed on")
    @test n == 0
end

end # module
