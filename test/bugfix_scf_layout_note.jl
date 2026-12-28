# The mean-field loops add a spin factor to a copy of a spinless Hamiltonian. In the anti-mirror
# layout that used up the one note of a session on where a new factor sits, which is for the
# Hamiltonian the caller holds (0.3.2).
module SCFLayoutNoteTests

using Test, TensorBinding, ITensorMPS, Logging
const TB = TensorBinding

notes(f) = (l = Test.TestLogger(min_level = Logging.Warn, respect_maxlog = false);
            r = with_logger(f, l); (r, count(m -> occursin("factor added to a Hamiltonian", m.message), l.logs)))

@testset "no layout note from the SCF loops' own copies" begin
    H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, scale = 6.0, layout = :auto)
    r, n = notes(() -> TB.scf_swave_superconducting(H, 1.5; max_scf_iter = 1, purif_maxiter = 25,
                                                    maxdim = 30, verbose = false))
    @test n == 0
    @test !has_aux(H, :spin)                       # the copy is the loop's own
    r, n = notes(() -> add_spin!(H))               # the caller's own still says so
    @test n == 1 && has_aux(H, :spin)
end

end # module
