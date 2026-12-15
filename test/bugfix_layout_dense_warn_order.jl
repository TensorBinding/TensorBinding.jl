# The dense readers of the layout API (layout_matrix, layout_diagonal and the label vector of
# a state) contract the whole operator or state into one ITensor, which has one index per site,
# two for an MPO. From 14 indices (7 MPO sites, 14 MPS sites) ITensors prints a warning and
# a stack trace to stdout, so layout_matrix printed one for any H of 7 sites or more (2^6
# cells with a sublattice; the topology notebook, 13 Dec 2026). The readers contract with the
# warning off and leave the threshold as it was, also when the contraction throws; the values
# are those of the same contraction.
module LayoutDenseWarnOrderTests

using Test, LinearAlgebra, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

# What f() prints to stdout (ITensors prints its order warning there, not to the log), and
# its value.
function printed(f)
    mktemp() do path, io
        v = redirect_stdout(f, io)
        flush(io)
        return read(path, String), v
    end
end

# the plain contraction the readers did up to now, for the check that `printed` sees the warning
function contract_plain(ts)
    T = ITensor(1.0)
    for t in ts
        T *= t
    end
    return T
end

@testset "layout readers: no ITensors order warning on a dense read" begin
    threshold = ITensors.get_warn_order()
    Ms = Dict{Symbol,Matrix{ComplexF64}}()
    for lay in (:binary, :auto)
        H = TB.get_Hamiltonian("honeycomb", (t = 1.0,); L = 8, Lx = 4, Ly = 4, layout = lay)
        @test length(H.sites) == 9                      # 18 indices in one tensor
        out, _ = printed(() -> contract_plain(H.mpo))
        @test occursin("Contraction resulted in ITensor with 18 indices", out)   # what the readers avoid
        out, M = printed(() -> TB.layout_matrix(H; order = :geometry))
        @test isempty(out)
        @test ITensors.get_warn_order() == threshold
        Ms[lay] = M
    end
    @test Ms[:binary] ≈ Ms[:auto] atol = 1e-12         # the same matrix in every layout
    @test Ms[:binary] ≈ Ms[:binary]' atol = 1e-12
    @test size(Ms[:binary]) == (512, 512)

    # 14 sites: the diagonal of an operator and the label vector of a state
    H = TB.get_Hamiltonian("chain_1d", 1.0; L = 14, layout = :binary)
    TB.add_onsite!(H, [cos(0.3n) for n in 0:2^14-1])     # exact, by TT-SVD
    out, d = printed(() -> TB.layout_diagonal(H, H.mpo))
    @test isempty(out)
    @test vec(d) ≈ [cos(0.3n) for n in 0:2^14-1] atol = 1e-8
    ψ = TB.layout_state(H, 1234)
    out, v = printed(() -> TB._label_vector(ψ, getfield(H, :aux), TB._position_bits(H)))
    @test isempty(out)
    @test v == [n == 1234 ? 1.0 : 0.0 for n in 0:2^14-1]
    @test ITensors.get_warn_order() == threshold

    # a contraction that throws (an interrupted or failed dense read) restores the threshold too
    @test_throws MethodError TB._contract_all(Any[ITensor(1.0), "not a tensor"])
    @test ITensors.get_warn_order() == threshold
    old = ITensors.set_warn_order(20)                   # a threshold the user set is kept
    TB._contract_all(H.mpo)
    @test ITensors.get_warn_order() == 20
    ITensors.set_warn_order(old)
end

end # module
