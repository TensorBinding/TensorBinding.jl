# The high-symmetry points of hsk_honeycomb and hsk_triangular (0.3). A label (kx, ky) has the
# reduced phases (θ1, θ2) = (k·a1, k·a2) = 2π (kx/Nx, ky/Ny), with the package's lattice vectors
# a1 = (1, 0), a2 = (1/2, √3/2). Up to 0.2:
#   - hsk_honeycomb put M at (Nx/2, Ny/4), the phases (π, π/2): the Cartesian point (π, 0),
#     3/4 of the way from Γ to the corner K' = (4π/3, 0), not a zone-edge midpoint;
#   - hsk_triangular put K at (Nx/3, Ny/3), the phases (2π/3, 2π/3), where the band
#     ε = 2t[cos θ1 + cos θ2 + cos(θ1 − θ2)] vanishes (not a corner), and M at (π, 0), an M
#     point of another edge than the one ending at that K.
# The fix is Tiago Antão's (APSOS shared copy, 5 Dec 2026).
using Test
using LinearAlgebra
using TensorBinding
const TB_hsk = TensorBinding

@testset "hsk_honeycomb / hsk_triangular: the points they name" begin
    a1, a2 = [1.0, 0.0], [0.5, sqrt(3) / 2]
    A = [a1'; a2']                           # rows a1, a2: θ = A k
    cart(p, Nx, Ny) = A \ (2π .* [p[1] / Nx, p[2] / Ny])
    θ(p, Nx, Ny) = 2π .* (p[1] / Nx, p[2] / Ny)

    # the lattices hsk_honeycomb and hsk_triangular describe: "honeycomb" and
    # "triangular_bravais", Bravais in the cell index (r = r0 + ix a1 + iy a2 over every row).
    # The brick layouts "triangular_2d" and "hex_2d" are not (two rows per true cell), so
    # their labels are not crystal momenta and the hsk points do not apply to them.
    for (name, nsub) in (("honeycomb", 2), ("triangular_bravais", 1))
        H = get_Hamiltonian(name, (t = 1.0,); L = 4, Lx = 2, Ly = 2, layout = :binary)
        c(ix, iy) = (ix + iy * 4) * nsub + 1
        r0 = H.geometry(c(0, 0))
        @test all(H.geometry(c(ix, iy)) ≈ r0 .+ ix .* a1 .+ iy .* a2 for ix in 0:3, iy in 0:3)
    end
    # the triangular bonds are a1, a2 and a1 − a2 (so ε = 2t[cos θ1 + cos θ2 + cos(θ1 − θ2)])
    let H = get_Hamiltonian("triangular_bravais", (t = 1.0,); L = 6, Lx = 3, Ly = 3, layout = :binary)
        M = TB_hsk._mpo_dense_matrix(H.mpo)
        c(ix, iy) = ix + iy * 8 + 1
        nb = Set((ix - 3, iy - 3) for ix in 0:7, iy in 0:7 if abs(M[c(ix, iy), c(3, 3)]) > 1e-9)
        @test nb == Set([(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])
    end
    let H = get_Hamiltonian("triangular_2d", (t = 1.0,); L = 4, Lx = 2, Ly = 2, layout = :binary)
        c(ix, iy) = ix + iy * 4 + 1
        @test !(H.geometry(c(0, 2)) .- H.geometry(c(0, 0)) ≈ 2 .* a2)   # brick: not Bravais
    end

    for (Lx, Ly) in ((4, 4), (6, 6), (5, 3))
        Nx, Ny = 2^Lx, 2^Ly
        # honeycomb: h(k) = t(1 + e^{-iθ1} + e^{-iθ2}); M between K and K' at |k| = 2π/√3
        hs = TB_hsk.hsk_honeycomb(Lx, Ly)
        h(p) = abs(1 + cis(-θ(p, Nx, Ny)[1]) + cis(-θ(p, Nx, Ny)[2]))
        @test hs.M == (Nx ÷ 2, Ny ÷ 2)
        @test norm(cart(hs.M, Nx, Ny)) ≈ 2π / sqrt(3)
        @test h(hs.M) ≈ 1.0                                  # saddle point, |h| = t
        # M is the midpoint of the zone edge from K to K' (up to the rounding of K, K')
        @test norm(cart(hs.M, Nx, Ny) .- (cart(hs.K, Nx, Ny) .+ cart(hs.Kp, Nx, Ny)) ./ 2) <
              2π * 2 / min(Nx, Ny)
        @test h(hs.K) < 4π / min(Nx, Ny) && h(hs.Kp) < 4π / min(Nx, Ny)   # Dirac points (rounded)
        # triangular: ε(K) = −3t at the corner, ε(M) = −2t at the edge midpoint
        ht = TB_hsk.hsk_triangular(Lx, Ly)
        ε(p) = (t = θ(p, Nx, Ny); 2 * (cos(t[1]) + cos(t[2]) + cos(t[1] - t[2])))
        @test ht.M == (Nx ÷ 2, Ny ÷ 2)
        @test ε(ht.M) ≈ -2.0
        @test ε(ht.K) < -3 + 0.1                             # the band minimum −3t (rounded)
        @test norm(cart(ht.K, Nx, Ny) .- [4π / 3, 0.0]) < 2π * 2 / min(Nx, Ny)
        # honeycomb K at Cartesian (4π/3, 0), K' at (2π/3, 2π/√3) (the valley operator's names)
        @test norm(cart(hs.K, Nx, Ny) .- [4π / 3, 0.0]) < 2π * 2 / min(Nx, Ny)
        @test norm(cart(hs.Kp, Nx, Ny) .- [2π / 3, 2π / sqrt(3)]) < 2π * 2 / min(Nx, Ny)
        # the old honeycomb M, (Nx/2, Ny/4), is the Cartesian point (π, 0): 3/4 of the way
        # from Γ to K' = (4π/3, 0), inside the zone (|k| = π < 2π/√3)
        @test cart((Nx ÷ 2, Ny ÷ 4), Nx, Ny) ≈ [π, 0.0] atol = 1e-12
        @test cart((Nx ÷ 2, Ny ÷ 4), Nx, Ny) ≈ 0.75 .* [4π / 3, 0.0] atol = 1e-12
    end

    # K and K' of hsk_honeycomb are the valleys of get_valley_operator / valley_chern_marker
    # (PK = (I + V)/2): V = +1 at hs.K and −1 at hs.Kp, on Bloch waves of momentum +k (the
    # convention of get_bands), in both site orders
    Lx = Ly = 4; Nx, Ny = 2^Lx, 2^Ly
    hs = TB_hsk.hsk_honeycomb(Lx, Ly)
    for lay in (:binary, :auto)
        H = get_Hamiltonian("honeycomb", (t = 1.0,); L = Lx + Ly, Lx = Lx, Ly = Ly, layout = lay)
        Vd = TB_hsk.layout_matrix(H, TB_hsk.get_valley_operator(H); order = :geometry)
        vexp(p, α) = (v = zeros(ComplexF64, 2Nx * Ny);
                      for iy in 0:Ny-1, ix in 0:Nx-1
                          v[2 * (ix + iy * Nx) + α] = cispi(2 * (p[1] * ix / Nx + p[2] * iy / Ny)) / sqrt(Nx * Ny)
                      end; real(v' * Vd * v))
        for α in 1:2
            @test vexp(hs.K, α) > 0.8
            @test vexp(hs.Kp, α) < -0.8
        end
    end
end
