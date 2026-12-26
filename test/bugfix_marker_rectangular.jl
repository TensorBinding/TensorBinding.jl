# The Chern marker's default `l` is the row length of the lattice, H.Lx (0.3.2). It was
# L ÷ 2: on a rectangular lattice the cell area |a₁ × a₂| was read with a₂ at cell 2^(L÷2),
# which is not one row up, and every local marker came out scaled (halved on 4 × 16 cells).
module MarkerRectangularTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

@testset "Chern marker: the default l is H.Lx ($(2^Lx) × $(2^Ly) cells, $layout)" for
        (Lx, Ly) in ((1, 3), (3, 1), (2, 2)), layout in (:binary, :auto)
    H = get_Hamiltonian("chernhex", Dict(:t => 1.0, :t2 => 0.2, :ms => 0.1);
                        L = Lx + Ly, Lx, Ly, layout)
    xf(i, _) = Float64(mod(i, 2^Lx))
    yf(i, _) = Float64(div(i, 2^Lx))
    kw = (; method = :mcweeny, maxdim = 64, evaluation = :columns)
    vals(C) = [real(C(a)) for a in 1:H.N]
    ref = vals(chern_marker(H, xf, yf; l = Lx, kw...))
    @test maximum(abs, ref) > 1e-3
    @test vals(chern_marker(H, xf, yf; kw...)) == ref
    # a given l is passed on; L ÷ 2 scales the marker by 2^(Lx − L÷2) (or has no area)
    if Lx == 1
        C = @test_logs((:warn, r"look like more than one row"), match_mode = :any,
                       chern_marker(H, xf, yf; l = 2, kw...))
        @test vals(C) ≈ ref ./ 2
    end
end

@testset "Chern marker: an l above the row length warns" begin
    area(g, l, L) = TB._marker_cell_area((i, _) -> g(i + 1)[1], (i, _) -> g(i + 1)[2], l, L)
    geometries = (TB._square_geometry, TB._tri_geometry, TB._tri_bravais_geometry,
                  TB._hex_geometry)
    for geometry in geometries, Lx in 1:4
        for l in Lx+1:5                             # the row length is 2^Lx, 2^l is too long
            @test_logs (:warn, r"look like more than one row") area(geometry(2^Lx), l, 6)
        end
        @test_logs area(geometry(2^Lx), Lx, 6)      # the row length: silent
    end
    # "haldane" does not record its row length: the default l = L ÷ 2 on 4 × 16 sites
    H = get_Hamiltonian("haldane", (t2 = 0.2, phi = π / 2, M = 0.1); L = 6,
                        rs = TB.honeycomb_positions(6; Lx = 2))
    kw = (; method = :mcweeny, maxdim = 16, evaluation = :columns)
    @test_logs (:warn, r"look like more than one row") match_mode = :any chern_marker(H; kw...)
end

@testset "Chern marker: the default l with the geometry of H ($layout)" for layout in (:binary, :auto)
    # a two-atom cell and coordinates from H.geometry_uc: Haldane's model on 2 × 8 cells
    H = get_Hamiltonian("honeycomb", (t = 1.0,); L = 4, Lx = 1, Ly = 3, layout)
    sgn = Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1, (1, -1, 1, 1) => -1,
               (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1)
    add_hopping_2D!(H, (dx, dy, a, b) -> 0.2 * cis(π / 2 * get(sgn, (dx, dy, a, b), 0));
                    Lx = 1, Ly = 3, nn = 2)
    kw = (; method = :mcweeny, maxdim = 64, evaluation = :columns)
    vals(C) = [real(C(uc)) for uc in 1:16]
    ref = vals(chern_marker(H; l = 1, kw...))
    @test maximum(abs, ref) > 1e-3
    @test vals(chern_marker(H; kw...)) == ref
end

end # module
