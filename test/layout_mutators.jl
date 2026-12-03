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
    # the new factor on its own site at the centre (the default layout does not fuse)
    @test TB.has_aux(Hl, :spin) && Hl.aux.fused === nothing &&
          length(Hl.sites) == Hl.L + length(TB._reg_factors(Hl.aux))
    @test isclose(labmat(Hl), labmat(Hb))
    add_zeeman!(Hb, 0.2; direction = :x);   TB._layout_add_zeeman!(Hl, 0.2; direction = :x)
    add_zeeman!(Hb, i -> 0.01i; direction = :y)
    TB._layout_add_zeeman!(Hl, i -> 0.01i; direction = :y)
    add_soc!(Hb, 0.07; type = :ising);      TB._layout_add_soc!(Hl, 0.07; type = :ising)
    @test isclose(labmat(Hl), labmat(Hb))
    add_superconductivity!(Hb, 0.25);       TB._layout_add_superconductivity!(Hl, 0.25)
    # Nambu first at the centre, then spin (canonical order)
    Lyl = Hl.L - Hl.Lx
    @test Hl.sites[Lyl .+ (1:2)] == [Hl.aux.own.nambu, Hl.aux.own.spin]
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
    P = Δ * (Sx' - Sx) + im * Δ * (Sy' - Sy)       # the sign of the binary p-wave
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
    # a profile on the backward hop (source side), and nn within the axis
    _, Hy = pair(:square)
    g = n -> 0.2 + 0.03n
    W2 = TB.nh_nonreciprocal_hopping_mpo(Hy, 0.4, g; axis = :y)
    Dg = Diagonal([g(n) for n in 0:31])
    @test isclose(TB._label_matrix(W2, TB.AuxRegister(), TB._position_bits(Hy)), 0.4 * Sy + Sy' * Dg)
    @test_throws ArgumentError TB.nh_nonreciprocal_hopping_mpo(Hy, 1.0, 0.5; nn = 8, axis = :x)
end

# ---- after the review of A2 ----

@testset "out-of-range shifts, boundaries" begin
    _, Hl = pair(:square)                                 # 8 × 4
    reg0, bits = TB.AuxRegister(), TB._position_bits(Hl)
    lm(W) = TB._label_matrix(W, reg0, bits)
    @test norm(lm(TB.axis_shift_mpo(Hl, 8, 0))) == 0     # every cell leaves the lattice
    @test norm(lm(TB.axis_shift_mpo(Hl, 0, -5))) == 0
    @test isclose(lm(TB.axis_shift_mpo(Hl, 9, 0; boundary = :torus)),
                  lm(TB.axis_shift_mpo(Hl, 1, 0; boundary = :torus)))
    @test isclose(lm(TB.axis_shift_mpo(Hl, 1, 0; boundary = :periodic)),
                  lm(TB.axis_shift_mpo(Hl, 1, 0; boundary = :torus)))
    @test_throws ArgumentError TB.axis_shift_mpo(Hl, 1, 0; boundary = :helical)
    # add_hopping!'s :periodic is the torus here
    _, H1 = pair(:square); _, H2 = pair(:square)
    TB.add_hopping!(H1, 0.1; boundary = :periodic)
    TB.add_hopping_2D!(H2, 0.1; Lx = 3, Ly = 2, boundary = :torus)
    @test isclose(labmat(H1), labmat(H2))
end

@testset "p-wave: the binary sign, :px and :py on a torus, the KPM scale" begin
    # in-row bonds as the binary p-wave (pairingNNN): ⟨r + x̂, p|H|r, h⟩ the same
    Hb, Hl = pair(:square)
    Hb.scale = Hl.scale = 4.4
    TB._layout_add_superconductivity!(Hl, 0.2; pairing = :px)
    @test_logs (:info,) (:warn,) match_mode = :any add_superconductivity!(Hb, 0.2)
    Ab, Al = labmat(Hb), labmat(Hl)
    N = 32
    for (ix, iy) in ((0, 0), (3, 1), (6, 3))
        r, rx = ix + 8iy, ix + 1 + 8iy
        @test Al[1 + rx, N + 1 + r] ≈ Ab[1 + rx, N + 1 + r] atol = 1e-12   # particle ← hole
        @test Al[1 + r, N + 1 + rx] ≈ Ab[1 + r, N + 1 + rx] atol = 1e-12
        @test abs(Al[1 + rx, N + 1 + r]) ≈ 0.2 atol = 1e-12
    end
    @test Hl.scale ≈ 4.4 + 1.1 * 2 * 0.2                 # ‖Δ̂‖ = 2|Δ| along one axis
    _, Hp = pair(:square); Hp.scale = 4.4
    TB._layout_add_superconductivity!(Hp, 0.2; pairing = :px_ipy)
    @test Hp.scale ≈ 4.4 + 1.1 * 2 * sqrt(2) * 0.2
    for (p, dx, dy) in ((:px, 1, 0), (:py, 0, 1))
        _, Ht = pair(:square)
        H0 = labmat(Ht)
        TB._layout_add_superconductivity!(Ht, 0.3; pairing = p, boundary = :torus)
        S = TB._label_matrix(TB.axis_shift_mpo(Ht, dx, dy; boundary = :torus), TB.AuxRegister(),
                             TB._position_bits(Ht))
        P = 0.3 * (S' - S)
        @test isclose(labmat(Ht), [H0 P; P' -conj(H0)])
        @test norm(P + transpose(P)) < 1e-12               # antisymmetric
    end
    # the s-wave scale branch, against the binary one
    Hb2, Hl2 = pair(:square)
    add_spin!(Hb2); TB._layout_add_spin!(Hl2)
    Hb2.scale = Hl2.scale = 4.4
    add_superconductivity!(Hb2, 0.25); TB._layout_add_superconductivity!(Hl2, 0.25)
    @test Hl2.scale ≈ Hb2.scale && Hl2.scale > 4.4
end

@testset "2D Rashba: torus, BdG, square lattices only" begin
    _, Hl = pair(:square)
    H0 = labmat(Hl)
    TB._layout_add_soc!(Hl, 0.1 + 0.0im; type = :rashba, boundary = :periodic)  # a real complex λ
    Sx = TB._label_matrix(TB.axis_shift_mpo(Hl, 1, 0; boundary = :torus), TB.AuxRegister(),
                          TB._position_bits(Hl))
    Sy = TB._label_matrix(TB.axis_shift_mpo(Hl, 0, 1; boundary = :torus), TB.AuxRegister(),
                          TB._position_bits(Hl))
    HR = kron(ComplexF64[0 1; -1 0], 0.1 * (Sx - Sx')) + kron(ComplexF64[0 -im; -im 0], 0.1 * (Sy - Sy'))
    @test isclose(labmat(Hl), kron(Matrix(1.0I, 2, 2), H0) + HR)
    # BdG: particle-hole symmetry τ_x H* τ_x = −H
    add_superconductivity!(Hl, 0.2)
    A = labmat(Hl)
    # label order: n fastest, then Nambu, then spin; τ_x swaps the Nambu index only
    τx = kron(Matrix(1.0I, 2, 2), kron([0 1; 1 0], Matrix(1.0I, Hl.N, Hl.N)))
    @test norm(τx * conj(A) * τx + A) < 1e-11
    # honeycomb: refused (a sublattice factor)
    _, Hh = pair(:honeycomb)
    @test_throws ArgumentError TB._layout_add_soc!(Hh, 0.1; type = :rashba)
end

@testset "the unfused layout keeps separate sites; layers; complex profiles on BdG" begin
    Hb = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3)
    Hs = TB.to_layout(Hb, TB.AntiMirrorLayout(Hb; fuse = false, order = :canonical))
    add_zeeman!(Hb, 0.2; direction = :x); add_zeeman!(Hs, 0.2; direction = :x)
    @test Hs.aux.fused === nothing && length(Hs.sites) == Hs.L + 2
    add_superconductivity!(Hb, 0.2); add_superconductivity!(Hs, 0.2)
    @test Hs.aux.fused === nothing && length(Hs.sites) == Hs.L + 3
    @test isclose(labmat(Hs), labmat(Hb))
    @test isclose(labmat(TB.to_layout(Hs, :binary)), labmat(Hb))
    # a repeated layer counts twice, as in the binary order
    Bb = TB.bilayer_hamiltonian(:honeycomb, 2, 2; sublattice = true)
    Bl = TB.to_layout(Bb, :auto)
    add_onsite!(Bb, 0.3; layer = [1, 1]); add_onsite!(Bl, 0.3; layer = [1, 1])
    @test isclose(labmat(Bl), labmat(Bb))
    # complex profile on a BdG register: the v0.2 message
    _, Hc = pair(:square)
    add_spin!(Hc); add_superconductivity!(Hc, 0.2)
    err = try add_onsite!(Hc, n -> 0.1im * n); nothing catch e; e end
    @test err isa ErrorException && occursin("not Hermitian", sprint(showerror, err))
end

end # testset

end # module LayoutMutatorsTests
