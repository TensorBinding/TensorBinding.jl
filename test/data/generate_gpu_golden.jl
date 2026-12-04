# Generator for test/data/gpu_golden.jl, the pinned ("golden") outputs of the
# GPU entry points in src/gpu/*.jl, checked by test/golden_gpu.jl.
#
# Reference: first generated from commit 1a5548b ("Run the third-round audit
# regression tests from runtests.jl") on branch Anouar, before the Tier 1 code
# reorganisation (docs/dev/REORGANISATION_TODO.md). The data pins what the GPU
# code computes at that commit, suspected bugs included. The case
# chern_chern8_kpm_lambda_c64 (get_C_gpu / get_C with method=:KPM) was
# regenerated in the merge of release-0.1.1 into Anouar, which made the KPM
# density the occupied-state projector (the marker changes sign); every other
# entry kept its values until the 2026-09 bug pass, which regenerated the cases its
# fixes moved: the Chern markers (real, bf9a6a1) and the exciton, NH-trajectory and
# RK4 cases (a64b949).
#
# The cases (inputs, calls, tolerances and the CPU counterparts) are defined in
# the GPUGoldenRunner module of test/golden_gpu.jl, which this script includes.
# For every case it
#   1. runs the GPU call and records its output (`gpu`);
#   2. runs the GPU call a second time and requires the two runs to agree within
#      the case tolerance (GPU arithmetic is not bit-reproducible);
#   3. runs the CPU counterpart, when there is one, and requires it to agree with
#      the GPU output within the case's `cpu_rtol`/`cpu_atol`; its output is
#      recorded as `cpu`, so the test compares against it without rerunning it.
# It then writes the data file with `repr`, reloads it and checks that every entry
# round-trips exactly (values and types).
#
# Regenerate ONLY when a behaviour change is intentional. Do it in the same
# commit as the change and review the diff of gpu_golden.jl case by case. A
# refactor that is meant to leave outputs alone must pass test/golden_gpu.jl
# against the existing data unchanged.
#
# Needs a functional CUDA.jl (loadable from the stacked default environment).
# How to run, from the repository root:
#
#     JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=. test/data/generate_gpu_golden.jl
#
# The output is deterministic up to GPU rounding: cases in a fixed order, no
# timestamps. Because of that rounding (and CUDA runtime updates) a full rerun moves
# every stored value a little, so a change that moves a few cases should rerun only
# those, keeping the stored entries of all others:
#
#     ... generate_gpu_golden.jl --only state_traj_real_point_all_c64,state_traj_abs_block_c64
#
# The header then records the tree of the partial rerun and the cases it reran.

using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test, Random
using CUDA

CUDA.functional() || error("generate_gpu_golden.jl needs a functional CUDA.jl.")

const GPU_GOLDEN_GENERATOR = true
include(joinpath(@__DIR__, "..", "golden_gpu.jl"))   # loads GPUGoldenRunner only
const R = GPUGoldenRunner

# TB_GOLDEN_LAYOUT=auto writes the data of the :auto site layout instead (B0 step 6),
# gpu_auto_golden.jl, every case run with the builders' default at :auto. A case that throws
# there is pinned as throwing whatever its exception type: its fixture may read the binary
# order. The :binary data (the default) is generated as before.
const GOLDEN_LAYOUT = Symbol(get(ENV, "TB_GOLDEN_LAYOUT", "binary"))
R.set_layout!(GOLDEN_LAYOUT)


const OUTFILE = joinpath(@__DIR__, GOLDEN_LAYOUT === :auto ? "gpu_auto_golden.jl" : "gpu_golden.jl")

# `--only name1,name2,…`: rerun these cases, keep the stored entries of the others.
# (`--only=name1,…` works too.) Any other argument is an error, so that a mistyped option
# cannot fall back to a full regeneration.
const ONLY = let args = copy(ARGS), only = nothing
    i = findfirst(a -> a == "--only" || startswith(a, "--only="), args)
    if i !== nothing
        bare = args[i] == "--only"
        val  = bare ? (i < length(args) ? args[i + 1] : "") : args[i][8:end]
        isempty(val) && error("--only needs a comma-separated list of case names")
        only = Set(String.(split(val, ',')))
        deleteat!(args, bare ? (i:i + 1) : (i:i))
    end
    isempty(args) || error("unknown argument(s): ", join(args, " "),
                           " (the only option is --only name1,name2,...)")
    only
end

function evaluate(c)
    t0 = time()
    gpu = R.run_gpu(c)
    t_gpu = time() - t0
    # under :auto a case declared to throw may not (its binary-order precondition is gone)
    if c.throws && GOLDEN_LAYOUT === :binary
        gpu.exception === :none && error("case $(c.name) is marked `throws` but did not throw")
    end
    again = R.run_gpu(c)
    m = R.mismatch(again, gpu; rtol = c.rtol, atol = c.atol)
    m === nothing || error("case $(c.name) is not reproducible within its tolerance: $m")
    cpu = R.run_cpu(c)
    if cpu !== nothing
        mc = R.mismatch(gpu, cpu; rtol = c.cpu_rtol, atol = c.cpu_atol, strict = false)
        mc === nothing || error("case $(c.name): GPU and CPU disagree: $mc")
    end
    println(rpad(c.name, 52), " gpu ", lpad(round(t_gpu; digits = 2), 6), " s",
            cpu === nothing ? "  (no CPU counterpart)" : "")
    return (name = c.name, gpu = gpu, cpu = cpu)
end

# The git tree hash of the working-tree src/ (through a throwaway index, as in
# generate_dynamics_golden.jl): the src/ of the commit that will hold the data. Up to
# v0.2.0 it was HEAD's src/ tree, marked "(plus uncommitted changes)" when src/ was dirty.
function src_tree()
    repo = normpath(joinpath(@__DIR__, "..", ".."))
    index = tempname()
    try
        tree = withenv("GIT_INDEX_FILE" => index) do
            run(`git -C $repo read-tree HEAD`)
            run(`git -C $repo add -A -- src`)
            readchomp(`git -C $repo write-tree --prefix=src/`)
        end
        return first(tree, 12)
    catch
        return "unknown"
    finally
        rm(index; force = true)
    end
end

function write_golden(path, entries; header = nothing)
    dev = CUDA.name(CUDA.device())
    open(path, "w") do io
        println(io, "# AUTO-GENERATED by test/data/generate_gpu_golden.jl -- do not edit by hand.")
        println(io, "#")
        println(io, "# Pinned outputs of the GPU entry points (src/gpu/*.jl), checked by")
        if header === nothing
            println(io, "# test/golden_gpu.jl. Generated from src/ tree ", src_tree())
            println(io, "# with Julia ", VERSION, ", CUDA.jl ", pkgversion(CUDA), " on ", dev, ".")
        else
            # a partial rerun (--only): the previous file's generation lines, then this rerun
            foreach(l -> println(io, l), header)
            println(io, "# Rerun with --only from src/ tree ", src_tree(), " with Julia ", VERSION, ",")
            println(io, "# CUDA.jl ", pkgversion(CUDA), " on ", dev, ": ", join(sort!(collect(ONLY)), ", "), ".")
        end
        println(io, "# Regenerate only for an intentional behaviour change; see the generator's header.")
        GOLDEN_LAYOUT === :auto && println(io, "# In the :auto site layout (TB_GOLDEN_LAYOUT=auto: every case run with the builders' default at :auto).")
        println(io, "#")
        println(io, "# Each entry is (name, gpu, cpu): `gpu` is the GPU output of the case of that")
        println(io, "# name in GPUGoldenRunner.CASES, `cpu` the output of its CPU counterpart")
        println(io, "# (`nothing` when there is none). MPS/MPO outputs are dense vectors/matrices.")
        println(io, "# A throwing case records (exception, message_prefix).")
        println(io, "#")
        println(io, "# ", length(entries), " cases, ", count(e -> e.cpu !== nothing, entries),
                " of them with a CPU counterpart.")
        println(io)
        println(io, "GPU_GOLDEN_CASES = Any[]")
        for e in entries
            println(io)
            println(io, "push!(GPU_GOLDEN_CASES, (name = ", repr(e.name), ",")
            println(io, "    gpu = ", repr(e.gpu), ",")
            println(io, "    cpu = ", repr(e.cpu), "))")
        end
        println(io)
        println(io, "GPU_GOLDEN_CASES")
    end
end

function same_exactly(a, b)
    typeof(a) == typeof(b) || return false
    return isequal(a, b)
end

t_all = time()
if ONLY === nothing
    entries = [evaluate(c) for c in R.CASES]
    write_golden(OUTFILE, entries)
else
    names = [c.name for c in R.CASES]
    unknown = setdiff(ONLY, names)
    isempty(unknown) || error("--only: no such case(s): ", join(sort!(collect(unknown)), ", "))
    # the generation lines of the file being updated (lines 4 to the one before the
    # "Regenerate only" line), so that the header keeps saying where the kept entries come from
    lines = readlines(OUTFILE)
    stop = findfirst(startswith("# Regenerate only"), lines)
    header = lines[4:stop - 1]
    stored = Dict(e.name => e for e in include(OUTFILE))
    missing_names = setdiff(setdiff(names, ONLY), keys(stored))
    isempty(missing_names) || error("--only: no stored entry for ", join(missing_names, ", "),
                                    "; rerun those cases too, or run without --only")
    entries = [c.name in ONLY ? evaluate(c) : (name = c.name, gpu = stored[c.name].gpu, cpu = stored[c.name].cpu)
               for c in R.CASES]
    write_golden(OUTFILE, entries; header = header)
end

loaded = include(OUTFILE)
length(loaded) == length(entries) || error("round trip: $(length(loaded)) entries read back, $(length(entries)) written")
for (e, l) in zip(entries, loaded)
    (e.name == l.name && same_exactly(e.gpu, l.gpu) && same_exactly(e.cpu, l.cpu)) ||
        error("round trip failed for case $(e.name)")
end
println("wrote ", length(entries), " cases to ", OUTFILE, " (", filesize(OUTFILE), " bytes) in ",
        round(time() - t_all; digits = 1), " s; round trip exact")
