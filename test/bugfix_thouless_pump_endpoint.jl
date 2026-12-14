# thouless_pump read M1Q(k·dt) with P((k−1)·dt), and M1Q(T) with P(T − dt): after k steps U is
# at t = k·dt, while P_array[k] is P((k−1)·dt). At a single site the error is of order dt·x
# (−0.34 at x = 16 on the Aubry–André pump of the topology example, Nt = 200). Since 0.3 it
# reads P(k·dt), and P(T) = P(0) at the end of the cycle. The tests give the pump exact
# projectors (as MPOs, exact on 5 qubits), replay its scheme with dense matrices, and check
# that a bulk unit cell, summed and divided by its length, gives the one particle per cycle
# (towards −x) of the filled band.
module ThoulessPumpEndpointTests

using Test, LinearAlgebra, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

const L, N  = 5, 32
const NT    = 60
const DT    = 2π / NT
const FERMI = -1.3

const AAH = (V = 2.0, t = 1.0, b = 1 / 3)
H_of(φ, sites) = TB.get_Hamiltonian("aah", (; AAH..., phi = φ); L = L, scale = 4.8,
                                     ref_sites = sites)

# the projector below FERMI, dense (rows numbered as the basis states, site 1 the most
# significant bit) and as an MPO on `sites`
function exact_projector(H)
    E, U = eigen(Hermitian(Matrix(TB._mpo_dense_matrix(H.mpo))))
    occ = E .< FERMI
    return U[:, occ] * U[:, occ]'
end
function mpo_of(A::AbstractMatrix, sites)
    # column-major: the first array dimension is the least significant bit
    T = ITensor(reshape(Matrix{ComplexF64}(A), ntuple(_ -> 2, 2L)),
                reverse(prime.(sites))..., reverse(sites)...)
    return MPO(T, sites; cutoff = 1e-15)
end

# the pump's scheme with dense matrices: the generator at (k−1)·dt, a second-order Taylor
# step, M1Q(k·dt) read with P(k·dt), P(T) = P(0)
function dense_pump(Ps, X, r; old = false)
    Nt = length(Ps)
    U = Matrix{ComplexF64}(I, N, N)
    traj = [real((Ps[1] * X * Ps[1])[r+1, r+1])]
    for k in 1:Nt
        Pdot = k == 1  ? (Ps[2] - Ps[1]) / DT :
               k == Nt ? (Ps[Nt] - Ps[Nt-1]) / DT : (Ps[k+1] - Ps[k-1]) / (2DT)
        h = Pdot * Ps[k] - Ps[k] * Pdot
        U = (I + DT * h + (DT^2 / 2) * h * h) * U
        Pk = old ? Ps[k] : (k < Nt ? Ps[k+1] : Ps[1])
        push!(traj, real((Pk * U' * X * U * Pk)[r+1, r+1]))
    end
    return traj[end] - traj[1], traj
end

@testset "thouless_pump: U(k·dt) read with P(k·dt), the cycle closed with P(0)" begin
    sites = TB.get_Hamiltonian("aah", (; AAH..., phi = 0.0); L = L, scale = 4.8).sites
    Pd = [exact_projector(H_of(k * DT, sites)) for k in 0:NT-1]
    Pm = [mpo_of(P, sites) for P in Pd]
    @test maximum(opnorm(Matrix(TB._mpo_dense_matrix(Pm[k])) - Pd[k]) for k in (1, 17, NT)) < 1e-10
    x  = TB.get_pump_xop(L, sites, (i, N) -> Float64(i))
    X  = Diagonal(Float64.(0:N-1))
    r  = N ÷ 2

    res = TB.thouless_pump(Pm, DT, x, sites; r_center = r, maxdim = 256, cutoff = 1e-14,
                           return_trajectory = true)
    Cd, trajd = dense_pump(Pd, X, r)
    # the trajectory differs from the dense replay by 1.6e-7 (2-norm), set by the cutoff
    @test res.C ≈ Cd atol = 1e-5
    @test res.trajectory ≈ trajd atol = 1e-5
    @test TB.thouless_pump(Pm, DT, x, sites; r_center = r, maxdim = 256, cutoff = 1e-14) ≈ res.C atol = 1e-5
    # the reading of 0.2.2 (P one step behind) is off by much more than the scheme's own error
    Cold, _ = dense_pump(Pd, X, r; old = true)
    @test abs(Cold - Cd) > 0.3

    # one bulk unit cell (3 sites), summed and divided by its length: one particle per cycle
    # towards −x, to the scheme's error of order dt (−0.972 at Nt = 60; an exact transport
    # gives −0.999); a single site is not quantised (−1.41 here). A check of the physics, not
    # of the fix: the reading of 0.2.2 gives a right cell too (−0.981), its error cancels there
    cell = (res.C + sum(TB.thouless_pump(Pm, DT, x, sites; r_center = r + j, maxdim = 256,
                                         cutoff = 1e-14) for j in (-1, 1))) / 3
    @test abs(cell + 1) < 0.05
    @test abs(res.C + 1) > 0.3
end

end # module
