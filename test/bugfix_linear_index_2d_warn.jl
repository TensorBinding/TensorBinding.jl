using TensorBinding, ITensors, ITensorMPS, Logging, Test
using TensorBinding: get_Hamiltonian, add_superconductivity!, add_nh_nonreciprocal_hopping!,
                     add_nh_skin_hopping!, nh_nonreciprocal_hopping_mpo, scf_pwave_equalspin,
                     get_matrix

# p-wave pairing, the non-Hermitian directional hops and the equal-spin p-wave SCF are
# built from shifts of the linear position index n = ix + iy·2^Lx. On a 2D Hamiltonian
# that bonds the last site of each row to the first of the next and makes no y bonds.
# They now warn there, as add_soc!(:rashba) does since 69b6977; the terms are unchanged.
# A shift by whole rows (a multiple of 2^Lx) is a pure y hop and stays silent.

const LINWARN = r"linear position index"

sq() = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)    # 4 × 4 cells
ch() = get_Hamiltonian("chain_1d", 1.0; L = 4)

@testset "1D constructions warn on a 2D Hamiltonian" begin
    @testset "p-wave pairing" begin
        @test_logs (:warn, LINWARN) add_superconductivity!(sq(), 0.3; type = :pwave)
        # the spinless :swave call redirects to :pwave: its @info, then the warning
        @test_logs (:info, r"p-wave") (:warn, LINWARN) add_superconductivity!(sq(), 0.3)
        @test_logs add_superconductivity!(ch(), 0.3; type = :pwave)          # 1D: silent
    end

    @testset "non-Hermitian directional hops" begin
        @test_logs (:warn, LINWARN) add_nh_nonreciprocal_hopping!(sq(), 0.7, 0.2)
        @test_logs (:warn, LINWARN) add_nh_skin_hopping!(sq(), 0.5, 0.2)
        @test_logs (:warn, LINWARN) nh_nonreciprocal_hopping_mpo(sq(), 0.7, 0.2)
        @test_logs add_nh_nonreciprocal_hopping!(ch(), 0.7, 0.2)              # 1D: silent

        # The term itself is unchanged: with nn = 1 it has the row-end bond 3 → 4 and no
        # y bond; with nn = 4 (one whole row) it is the pure y hop, and no warning.
        H = sq()
        K1 = @test_logs (:warn, LINWARN) nh_nonreciprocal_hopping_mpo(H, 0.7, 0.2)
        M1 = get_matrix(K1, H.sites)                  # M[a + 1, b + 1] = ⟨a|K|b⟩
        @test M1[5, 4] ≈ 0.7 && M1[4, 5] ≈ 0.2       # across the row end (3,0)–(0,1)
        @test abs(M1[5, 1]) < 1e-12                   # no y bond (0,0)–(0,1)
        K4 = @test_logs nh_nonreciprocal_hopping_mpo(H, 0.7, 0.2; nn = 4)
        M4 = get_matrix(K4, H.sites)
        @test M4[5, 1] ≈ 0.7 && M4[1, 5] ≈ 0.2       # the y bond
        @test abs(M4[5, 4]) < 1e-12 && abs(M4[2, 1]) < 1e-12
    end

    @testset "scf_pwave_equalspin" begin
        @test_logs (:warn, LINWARN) match_mode = :any scf_pwave_equalspin(
            sq(), 1.0; scale = 3.5, max_scf_iter = 0, verbose = false)
        @test_logs min_level = Logging.Warn scf_pwave_equalspin(
            sq(), 1.0; distance = 4, scale = 3.5, max_scf_iter = 0, verbose = false)
        @test_logs min_level = Logging.Warn scf_pwave_equalspin(
            ch(), 1.0; scale = 3.5, max_scf_iter = 0, verbose = false)
    end
end
