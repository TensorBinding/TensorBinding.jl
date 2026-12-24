# A Chern marker whose `l` does not match the lattice is an error (0.3.1). The unit-cell area
# is |a₁ × a₂| with a₂ read at cell 2^l; when 2^l is not the row length of xfunc/yfunc
# (l = 1 on a 4 × 4 lattice: a₂ = (2, 0) ∥ a₁ = (1, 0)) the area was 0 and every local marker
# ±Inf or NaN, with no error.
module MarkerCellAreaTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

XSQ(Nx) = (i, _) -> Float64(mod(i, Nx))
YSQ(Nx) = (i, _) -> Float64(div(i, Nx))

@testset "Chern marker: a zero cell area is an ArgumentError" begin
    H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, Ly = 2, layout = :binary)
    P = TB.mcweeny_purify(H; maxdim = 16)
    for l in (0, 1)
        err = try
            TB.get_C_op_MPO_from_P(P, H.L, H.sites, XSQ(4), YSQ(4); l, maxdim = 16)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("cell area of 0", sprint(showerror, err))
    end
    @test_throws ArgumentError chern_marker(H, XSQ(4), YSQ(4); l = 1, maxdim = 16)
    # the matching l builds the marker, finite on every cell
    C = TB.get_C_op_MPO_from_P(P, H.L, H.sites, XSQ(4), YSQ(4); l = 2, maxdim = 16)
    @test all(isfinite, [C(a) for a in 1:H.N])
end

end # module
