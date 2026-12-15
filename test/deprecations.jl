using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test
using TensorBinding: get_Hamiltonian, chern_marker, winding_marker, valley_chern_marker,
                     chern_marker_gpu, get_thouless_pump

# The 0.1 names, renamed in 0.2 and kept as deprecated aliases through 0.2.x, went in 0.3
# as src/deprecated.jl promised: get_C, get_W, get_valley_C and get_C_gpu (now
# chern_marker, winding_marker, valley_chern_marker, chern_marker_gpu), the keywords
# Nchebychev (Ncheb) and Λ (Lambda), and the value method=:KPM (:kpm). The old names are
# undefined, the old keywords are unknown keywords, and :KPM is an unknown method.
const TBD = TensorBinding

@testset "The 0.1 names are gone (0.3)" begin
    for name in (:get_C, :get_W, :get_valley_C, :get_C_gpu, :_renamed_kw, :_kpm_method)
        @test !isdefined(TBD, name)
    end
    H = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.2, ms = 0.0); L = 4, Lx = 2, layout = :binary)
    H.scale = 4.0
    xf, yf = i -> Float64(i % 4), i -> Float64(i ÷ 4)
    # an old keyword is an unknown keyword (a MethodError), before any work is done
    @test_throws MethodError chern_marker(H, xf, yf; Λ = 10)
    @test_throws MethodError chern_marker(H, xf, yf; Nchebychev = 40)
    @test_throws MethodError valley_chern_marker(H; Λ = 10)
    @test_throws MethodError chern_marker_gpu(H; Λ = 10)
    ssh = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.3); L = 3, layout = :binary)
    ssh.scale = 3.0
    @test_throws MethodError winding_marker(ssh; Nchebychev = 40)
    # :KPM is an unknown method
    err = try winding_marker(ssh; method = :KPM, Ncheb = 20, maxdim = 30); nothing catch e; e end
    @test err isa ErrorException && occursin("Unknown method: :KPM", err.msg)
end
