# The Chern marker on the brick-wall honeycomb of honeycomb_positions, one site per position
# (0.3.2). The steps from site 0 to its neighbours in x and y are bonds there, not lattice
# vectors, and |a₁ × a₂| = √3/2 is 2/3 of the area of a site, 3√3/4: every marker came out 3/2
# too large (−1.5 in the bulk of a C = −1 insulator).
module MarkerBrickTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

@testset "the area of a cell" begin
    area(g, l, L) = TB._marker_cell_area((i, _) -> g(i + 1)[1], (i, _) -> g(i + 1)[2], l, L)
    for (l, L) in ((2, 4), (3, 6), (2, 7), (4, 6))
        @test area(TB._square_geometry(2^l), l, L) == 1
        @test area(TB._tri_geometry(2^l), l, L) ≈ sqrt(3) / 2
        @test area(TB._hex_geometry(2^l), l, L) ≈ 3sqrt(3) / 4
    end
    # a table of exactly 2^L positions: nothing is read past its end
    for (l, L) in ((2, 4), (3, 5), (2, 5), (4, 6))
        rs = TB.honeycomb_positions(L; Lx = l)
        @test size(rs, 1) == 2^L
        @test TB._marker_cell_area((i, _) -> rs[i + 1, 1], (i, _) -> rs[i + 1, 2], l, L) ≈
              3sqrt(3) / 4
    end
    # fewer than four cells along x or y: the steps, as before
    @test area(TB._hex_geometry(2), 1, 4) ≈ sqrt(3) / 2
    @test area(TB._hex_geometry(8), 3, 4) ≈ sqrt(3) / 2
    # an l that is not an Int, with functions that take the indices it gives
    xf(i, Lc) = Float64(mod(i, Lc))
    yf(i, Lc) = Float64(div(i, Lc))
    @test TB._marker_cell_area(xf, yf, 2.0, 4) == TB._marker_cell_area(xf, yf, 2, 4) == 1
    # the honeycomb with a sublattice factor: one position per cell, evenly spaced
    H = get_Hamiltonian("honeycomb", (t = 1.0,); L = 6)
    g = H.geometry_uc
    r(i) = g(2i + 1)
    a = r(1) - r(0); b = r(2^H.Lx) - r(0)
    @test TB._marker_cell_area((i, _) -> r(i)[1], (i, _) -> r(i)[2], H.Lx, 6) ==
          abs(a[1] * b[2] - a[2] * b[1])
    # positions without a period of two keep the steps from cell 0, and an l that is not the
    # row length is refused as before or read as before
    bumpy(i, _) = mod(i, 8) + 0.1 * sin(i)
    row(i, _) = div(i, 8)
    @test TB._marker_cell_area(bumpy, row, 3, 6) ==
          abs((bumpy(1, 8) - bumpy(0, 8)) * (row(8, 8) - row(0, 8)))
    sq = TB._square_geometry(4)
    @test_throws ArgumentError area(sq, 1, 4)
    @test area(sq, 3, 6) == 2
    @test area(TB._square_geometry(2), 2, 4) == 2
end

# The marker of the half-filled H at the positions rs, from dense matrices, with 3√3/4 a site.
function dense_marker(H, rs)
    Hd = Hermitian(Matrix(TB._mpo_dense_matrix(to_layout(H, :binary).mpo)))
    E, V = eigen(Hd)
    P = V[:, E .< 0] * V[:, E .< 0]'
    Q = I - P
    X, Y = Diagonal(rs[:, 1]), Diagonal(rs[:, 2])
    return real(diag(2π * im * (Q * X * P * Y * Q - P * X * Q * Y * P))) / (3sqrt(3) / 4)
end

@testset "the marker of Haldane's model against a dense one ($layout)" for layout in (:binary, :auto)
    L = 6
    N = 2^L
    rs = TB.honeycomb_positions(L)
    H = get_Hamiltonian("haldane", (t2 = 0.2, phi = π / 2, M = 0.1); L, rs, layout)
    C = dense_marker(H, rs)
    # the centre: C = −1 up to the finite size, where the marker gave −1.48
    centre = [ix + 8iy + 1 for iy in 3:4, ix in 3:4]
    @test abs(sum(C[centre]) / 4 + 1) < 0.05
    kw = (; method = :mcweeny, maxdim = 64, Lambda = 1000)
    for evaluation in (:columns, :sequential)
        c = chern_marker(H; kw..., evaluation)
        got = [real(c(a)) for a in 1:N]
        @test maximum(abs, got - C) < 2e-3 * maximum(abs, C)
    end
    # 4 × 16 and 16 × 4 sites, with the row length passed ("haldane" does not record it)
    for l in (2, 4)
        rsl = TB.honeycomb_positions(L; Lx = l)
        Hl = get_Hamiltonian("haldane", (t2 = 0.2, phi = π / 2, M = 0.1); L, rs = rsl, layout)
        Cl = dense_marker(Hl, rsl)
        c = chern_marker(Hl; kw..., l, evaluation = :columns)
        @test maximum(abs(real(c(a)) - Cl[a]) for a in 1:N) < 2e-3 * maximum(abs, Cl)
    end
end

@testset "\"chernhex\" at the positions of the honeycomb" begin
    L = 6
    rs = TB.honeycomb_positions(L)
    H = get_Hamiltonian("chernhex", Dict(:t => 1.0, :t2 => 0.2, :ms => 0.1,
                                         :uniformhaldane => true, :uniformsemenoff => true); L)
    C = dense_marker(H, rs)
    c = chern_marker(H, (i, _) -> rs[i + 1, 1], (i, _) -> rs[i + 1, 2];
                     method = :mcweeny, maxdim = 64, Lambda = 1000, evaluation = :columns)
    @test abs(sum(C[ix + 8iy + 1] for iy in 3:4, ix in 3:4) / 4 - 1) < 0.05
    @test maximum(abs(real(c(a)) - C[a]) for a in 1:2^L) < 2e-3 * maximum(abs, C)
end

end # module
