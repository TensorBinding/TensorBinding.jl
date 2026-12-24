# The markers' projector takes `product` (0.3): chern_marker, valley_chern_marker, winding_marker
# and get_thouless_pump purify P with it (`method = :mcweeny` or `:sp2`). A marker at an edge or a
# domain wall reads the boundary of P, which the zip-up loop loses at the default cutoff (7 Dec
# 2026). The density cache records the product: a true-metric request
# reuses only a projector purified with it (get_density included; before, any cached projector at
# the method and level answered); a :zipup or :lean request reuses only a zip-up or lean one
# (0.3.1; any up to 0.3.0), and the default (:sketch since 0.3.1) only a true-metric one.
# `cutoff = nothing` is 1e-8 for the zip-up, as before. The comparisons with the zip-up loop
# pass `product = :zipup`.
module MarkerProductTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, chern_marker, winding_marker

chernhex() = get_Hamiltonian("chernhex", (t=1.0, t2=0.3, ms=0.1,
                                          uniformhaldane=true, uniformsemenoff=true);
                             L=4, Lx=2, Ly=2)
ssh() = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = -0.3); L = 3)
function semenoff_honeycomb(; M = 0.4)
    H = get_Hamiltonian("honeycomb", 1.0; L = 2, Lx = 1, Ly = 1, layout = :binary)
    add_onsite!(H, M; sublat = 1); add_onsite!(H, -M; sublat = 2)
    H.scale = 3.5                         # add_onsite! resets the scale
    return H
end
chain() = get_Hamiltonian("chain_1d", 1.0; L = 3, scale = 2.5, layout = :binary)
pump_H(base, t) = (H = deepcopy(base); add_onsite!(H, n -> 0.5 * cos(2π * (t + n / 3))); H.scale = 3.0; H)
xf = (i, _) -> Float64(mod(i, 4))
yf = (i, _) -> Float64(div(i, 4))
vals(C, n) = [real(C(α)) for α in 1:n]
recorded(H) = TB._DENSITY_PRODUCT[H._density_cache]

@testset "the markers' projector takes product; the density cache records it" begin
    @testset "the density cache" begin
        H = chernhex()
        Pz = TB.get_density(H; maxdim = 64, product = :zipup)
        @test recorded(H) === :zipup
        # a true-metric request does not take the zip-up projector (it did before), nor does the
        # default (:sketch since 0.3.1)
        @test TB.get_density(H; maxdim = 64) !== Pz && recorded(H) === :sketch
        H._density_cache = Pz; TB._DENSITY_PRODUCT[Pz] = :zipup     # put the zip-up one back
        Pd = TB.get_density(H; maxdim = 64, product = :densitymatrix)
        @test Pd !== Pz && recorded(H) === :densitymatrix
        # the default takes a true-metric projector; a zip-up or lean request does not (0.3.1:
        # it took any, and after a default call returned the sketched projector), the RPA
        # bubbles' lookup (:any) does
        @test TB.get_density(H; maxdim = 64) === Pd
        @test TB._get_projector(H; method = :mcweeny, maxdim = 64, product = :densitymatrix) === Pd
        @test TB._cached_density(H, TB._density_key(:mcweeny); product = :any) === Pd
        Pz2 = TB.get_density(H; maxdim = 64, product = :zipup)
        @test Pz2 !== Pd && recorded(H) === :zipup
        @test TB._mpo_dense_matrix(Pz2) == TB._mpo_dense_matrix(Pz)  # the zip-up loop, recomputed
        @test TB._get_projector(H; method = :mcweeny, maxdim = 64, product = :lean) === Pz2
        @test TB.get_density(H; maxdim = 64) !== Pz2 && recorded(H) === :sketch
        H._density_cache = Pd; TB._DENSITY_PRODUCT[Pd] = :densitymatrix
        @test TB._get_projector(H; method = :mcweeny, maxdim = 64, product = :densitymatrix) === Pd
        # another true-metric product purifies again
        Pe = TB._get_projector(H; method = :mcweeny, maxdim = 64, product = :exact)
        @test Pe !== Pd && recorded(H) === :exact
        # a copy keeps the record
        Hc = deepcopy(H)
        @test TB._DENSITY_PRODUCT[Hc._density_cache] === :exact
        # SP2 too
        H._density_cache = nothing
        Ps = TB._get_projector(H; method = :sp2, maxdim = 64, product = :zipup)
        @test TB._get_projector(H; method = :sp2, maxdim = 64, product = :densitymatrix) !== Ps
        @test recorded(H) === :densitymatrix
    end
    @testset "chern_marker" begin
        H = chernhex(); kw = (method = :mcweeny, maxdim = 64, sequential = true)
        # the zip-up's default cutoff is 1e-8, bit for bit
        a = vals(chern_marker(H, xf, yf; kw..., product = :zipup), H.N); H._density_cache = nothing
        b = vals(chern_marker(H, xf, yf; kw..., product = :zipup, cutoff = 1e-8), H.N); H._density_cache = nothing
        @test a == b
        # with a true-metric product: the projector of get_density(H; product), at its cutoff
        Pd = TB.get_density(H; maxdim = 64, product = :densitymatrix)
        ref = vals(chern_marker(H, xf, yf; kw...), H.N)              # reuses Pd
        @test H._density_cache === Pd
        H._density_cache = nothing
        new = vals(chern_marker(H, xf, yf; kw..., product = :densitymatrix), H.N)
        @test recorded(H) === :densitymatrix
        @test new ≈ ref atol = 1e-12
        @test maximum(abs, new - a) < 1e-2                           # a gapped bulk: close to the zip-up
        @test_throws ArgumentError chern_marker(H, xf, yf; method = :kpm, product = :densitymatrix)
        @test_throws ArgumentError chern_marker(H, xf, yf; method = :mcweeny, product = :foo)
    end
    @testset "valley_chern_marker, winding_marker, get_thouless_pump" begin
        H = semenoff_honeycomb()
        Vz = vals(TB.valley_chern_marker(H; maxdim = 40, sequential = true, product = :zipup), H.N)
        H._density_cache = nothing
        Vd = vals(TB.valley_chern_marker(H; maxdim = 40, sequential = true,
                                         product = :densitymatrix), H.N)
        @test recorded(H) === :densitymatrix
        @test maximum(abs, Vd - Vz) < 1e-2
        S = ssh()
        Wz = vals(winding_marker(S; method = :mcweeny, maxdim = 30, product = :zipup), 8)
        S._density_cache = nothing
        Wd = vals(winding_marker(S; method = :mcweeny, maxdim = 30, product = :densitymatrix), 8)
        @test recorded(S) === :densitymatrix
        @test maximum(abs, Wd - Wz) < 1e-2
        @test_throws ArgumentError winding_marker(S; method = :kpm, product = :densitymatrix)
        base = chain(); x = (i, N) -> Float64(i + 1)
        cz = TB.get_thouless_pump(t -> pump_H(base, t), 3, 1.0, x; maxdim = 30, product = :zipup)
        cd = TB.get_thouless_pump(t -> pump_H(base, t), 3, 1.0, x; maxdim = 30,
                                  product = :densitymatrix)
        @test cz == TB.get_thouless_pump(t -> pump_H(base, t), 3, 1.0, x; maxdim = 30, cutoff = 1e-8,
                                       product = :zipup)       # the zip-up's default cutoff
        @test abs(cd - cz) < 1e-2
    end
end

end # module
