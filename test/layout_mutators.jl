# The model mutators in the anti-mirror layout (core/LayoutMutators.jl, core/AuxExtend.jl):
# each against the v0.2 mutator on the binary Hamiltonian, dense in label order, on Lx ≠ Ly
# lattices; the two 2D constructions that differ from v0.2 by design (the Rashba term with
# x and y bonds, the p-wave pairing along an axis) against dense matrices built from their
# definitions.
module LayoutMutatorsTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_spin!, add_zeeman!, add_soc!,
                     add_superconductivity!, add_hopping_2D!

labmat(H, W = H.mpo) = TB._label_matrix(H, W)
isclose(A, B; tol = 1e-9) = norm(A - B) <= tol * max(1.0, norm(B))

# a binary model and its anti-mirror copy, built natively or converted
function pair(name)
    if name == :honeycomb
        Hb = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3)
        Hl = TB._native_sublattice_hamiltonian(:honeycomb, 3, 2, 1.0)
        Hl.geometry, Hl.geometry_uc = Hb.geometry, Hb.geometry_uc
        Hl.scale = Hb.scale
        return Hb, Hl
    elseif name == :kagome
        Hb = get_Hamiltonian("kagome", 0.9; L = 5, Lx = 2)
        return Hb, TB.to_layout(Hb, :auto)
    else # square
        Hb = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 3)
        return Hb, TB.to_layout(Hb, :auto)
    end
end

@testset "mutators in the anti-mirror layout" begin

@testset "the native honeycomb is the binary one" begin
    Hb, Hl = pair(:honeycomb)
    @test isclose(labmat(Hl), labmat(Hb))
end

@testset "$name: onsite, spin, Zeeman, Ising SOC, s-wave" for name in (:honeycomb, :kagome, :square)
    Hb, Hl = pair(name)
    N = Hb.N
    V = collect(range(-0.4, 0.3; length = N))
    if TB.has_aux(Hb, :sublattice)
        add_onsite!(Hb, 0.35; sublat = 1);  TB._layout_add_onsite!(Hl, 0.35; sublat = 1)
    end
    add_onsite!(Hb, V);                     TB._layout_add_onsite!(Hl, V)
    add_onsite!(Hb, n -> 0.05 * (n % 5));   TB._layout_add_onsite!(Hl, n -> 0.05 * (n % 5))
    @test isclose(labmat(Hl), labmat(Hb))
    add_spin!(Hb);                          TB._layout_add_spin!(Hl)
    @test TB.has_aux(Hl, :spin) && length(Hl.sites) == Hl.L + 1
    @test isclose(labmat(Hl), labmat(Hb))
    add_zeeman!(Hb, 0.2; direction = :x);   TB._layout_add_zeeman!(Hl, 0.2; direction = :x)
    add_zeeman!(Hb, i -> 0.01i; direction = :y)
    TB._layout_add_zeeman!(Hl, i -> 0.01i; direction = :y)
    add_soc!(Hb, 0.07; type = :ising);      TB._layout_add_soc!(Hl, 0.07; type = :ising)
    @test isclose(labmat(Hl), labmat(Hb))
    add_superconductivity!(Hb, 0.25);       TB._layout_add_superconductivity!(Hl, 0.25)
    @test first.(Hl.aux.slots)[1:2] == (:nambu, :spin)
    @test isclose(labmat(Hl), labmat(Hb))
    @test Hl.scale ≈ Hb.scale
    # on the BdG Hamiltonian: an on-site term and a complex Zeeman profile (hole block −H*)
    add_onsite!(Hb, V);                     TB._layout_add_onsite!(Hl, V)
    add_zeeman!(Hb, 0.1; direction = :y);   TB._layout_add_zeeman!(Hl, 0.1; direction = :y)
    @test isclose(labmat(Hl), labmat(Hb))
end

@testset "add_hopping_2D!, $name, nn = $nn" for name in (:honeycomb, :square), nn in (1, 2)
    Hb, Hl = pair(name)
    f = (dx, dy, fs, ts) -> 0.1 * (1 + 0.5dx) + 0.03im * dy
    add_hopping_2D!(Hb, f; Lx = 3, Ly = 2, nn)
    TB._layout_add_hopping_2D!(Hl, f; Lx = 3, Ly = 2, nn)
    @test isclose(labmat(Hl), labmat(Hb))
    # a weak modulation on the bonds of the uniform hopping: the default relative cutoff
    # clips it (2–3e-5 of H in either layout, examples/nontracked/layout_api/a2/), so tight
    g = n -> 0.05 + 0.01 * (n % 7)
    add_hopping_2D!(Hb, g; Lx = 3, Ly = 2, nn, tol = 1e-14)
    TB._layout_add_hopping_2D!(Hl, g; Lx = 3, Ly = 2, nn, tol = 1e-14)
    @test isclose(labmat(Hl), labmat(Hb))
end

# dense per-axis shift of a 2^Lx × 2^Ly lattice, open
function dshift(Lx, Ly, dx, dy)
    Nx, Ny = 2^Lx, 2^Ly
    S = zeros(Nx * Ny, Nx * Ny)
    for iy in 0:Ny-1, ix in 0:Nx-1
        jx, jy = ix + dx, iy + dy
        (0 <= jx < Nx && 0 <= jy < Ny) && (S[1 + jx + jy * Nx, 1 + ix + iy * Nx] = 1)
    end
    return S
end

@testset "2D Rashba: x and y bonds with their spin matrices" begin
    _, Hl = pair(:square)
    H0 = labmat(Hl)
    λ = 0.13
    TB._layout_add_soc!(Hl, λ; type = :rashba)
    Sx, Sy = dshift(3, 2, 1, 0), dshift(3, 2, 0, 1)
    iσy = ComplexF64[0 1; -1 0]; miσx = ComplexF64[0 -im; -im 0]
    # label order: n fastest, then the spin
    HR = kron(iσy, λ * (Sx - Sx')) + kron(miσx, λ * (Sy - Sy'))
    @test isclose(labmat(Hl), kron(Matrix(1.0I, 2, 2), H0) + HR)
    @test isclose(labmat(Hl), labmat(Hl)')                       # Hermitian
end

@testset "2D p-wave needs a pairing; p_x + i p_y" begin
    _, Hl = pair(:square)
    H0 = labmat(Hl)
    @test_throws ArgumentError TB._layout_add_superconductivity!(deepcopy(Hl), 0.2)
    Δ = 0.2
    TB._layout_add_superconductivity!(Hl, Δ; pairing = :px_ipy)
    Sx, Sy = dshift(3, 2, 1, 0), dshift(3, 2, 0, 1)
    P = Δ * (Sx - Sx') + im * Δ * (Sy - Sy')
    # label order: n fastest, then Nambu (particle, hole)
    ref = [H0 P; P' -conj(H0)]
    @test isclose(labmat(Hl), ref)
end

@testset "non-Hermitian directional hops along an axis" begin
    _, Hl = pair(:square)
    H0 = labmat(Hl)
    tf, tb = 1.2, 0.7
    @test_throws ArgumentError TB.add_nh_nonreciprocal_hopping!(deepcopy(Hl), tf, tb)  # needs an axis
    TB.add_nh_nonreciprocal_hopping!(Hl, tf, tb; axis = :y)
    Sy = dshift(3, 2, 0, 1)
    @test isclose(labmat(Hl), H0 + tf * Sy + tb * Sy')
    # a profile at the destination of the forward hop, along x
    _, Hx = pair(:square)
    f = n -> 0.1 + 0.01n
    W = TB.nh_nonreciprocal_hopping_mpo(Hx, f, 0.5; axis = :x)
    Sx = dshift(3, 2, 1, 0)
    Df = Diagonal([f(n) for n in 0:31])
    @test isclose(TB._label_matrix(W, TB.AuxRegister(), TB._position_bits(Hx)), Df * Sx + 0.5 * Sx')
    # the binary order rejects `axis`
    Hb, _ = pair(:square)
    @test_throws ArgumentError TB.add_nh_skin_hopping!(Hb, 1.0, 0.1; axis = :x)
end

end # testset

end # module LayoutMutatorsTests
