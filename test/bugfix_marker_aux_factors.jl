# A Chern marker of a spinful, Nambu or layered H is an ArgumentError in every layout (0.3.2).
# In the binary order the assembly took the site after the first L for the sublattice, so the
# auxiliary factor was read as a position bit: the markers of two decoupled spin copies came
# out unrelated to those of one copy, with no warning.
module MarkerAuxFactorTests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

message(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : rethrow() end

@testset "Chern markers refuse a spin, Nambu or layer factor ($layout)" for layout in (:binary, :auto)
    xf(i, _) = Float64(mod(i, 4)); yf(i, _) = Float64(div(i, 4))
    hex() = get_Hamiltonian("chernhex", Dict(:t => 1.0, :t2 => 0.2, :ms => 0.1); L = 4, Lx = 2, Ly = 2, layout)
    spinful = add_spin!(hex())
    nambu = add_superconductivity!(add_spin!(hex()), 0.1)
    for H in (spinful, nambu)
        @test occursin("chern_marker takes a sublattice factor at most",
                       message(() -> chern_marker(H, xf, yf; method = :mcweeny, maxdim = 16)))
        @test occursin("valley_chern_marker takes a sublattice factor at most",
                       message(() -> TB.valley_chern_marker(H, xf, yf; maxdim = 16)))
        @test occursin("chern_marker_gpu takes a sublattice factor at most",
                       message(() -> TB.chern_marker_gpu(H, xf, yf; maxdim = 16)))
        # refused before the projector is computed
        @test H._density_cache === nothing
    end
    layout === :binary && @test occursin("one sublattice factor at most",
        message(() -> TB.get_C_op_MPO_from_P(nambu.mpo, 4, nambu.sites, xf, yf; evaluation = :columns)))
    ssh = add_spin!(get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 3))
    @test occursin("winding_marker takes a sublattice factor at most",
                   message(() -> winding_marker(ssh; method = :mcweeny)))
    # one copy, and a sublattice factor, still give a marker
    H = hex()
    C = chern_marker(H, xf, yf; method = :mcweeny, maxdim = 32, evaluation = :columns)
    @test isfinite(real(C(6)))
    Hs = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, Ly = 2, layout)
    if TB.has_aux(Hs, :sublattice)
        add_onsite!(Hs, 0.5; sublat = 1)
        @test isfinite(real(chern_marker(Hs; method = :mcweeny, maxdim = 32, evaluation = :columns)(6)))
    end
end

end # module
