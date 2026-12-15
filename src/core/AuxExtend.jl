# core/AuxExtend.jl — adding an auxiliary factor to a register in a non-binary layout
#
# In the anti-mirror layout the auxiliary sites form one contiguous block at the centre of
# the chain: the fused site, or the factors' own sites. Adding a factor (add_spin! on a
# sublattice lattice, add_superconductivity! on a spinful one) is done exactly, as adding a
# site is in the binary order: the centre block is contracted into one tensor, its fused
# leg split into the factor legs (a permutation of basis vectors), the new factor's
# operator M attached (the identity for add_spin!, τ_z or a Nambu block for the BdG
# assembly), and the factor legs fused again in canonical order (Nambu, spin, layer,
# sublattice) into a new Index; with a single factor it stays an own site. No SVD, no
# cutoff. The new Index is derived deterministically from the register, so the several
# terms of one operation (the BdG blocks) land on the same sites.
#
# Contents: _centre_block, _extend_factor (the operator W on H's register, times M on the
# new factor), _extended_register.
#
# Depends on: Register, AuxPrimitives (_derived_index, _fused_value, _chain_sites,
# _factor_tags), BitOrder (AntiMirrorLayout).

# The positions of the auxiliary sites of a register in the chain: one contiguous block.
function _centre_block(sites::AbstractVector{<:Index}, reg::AuxRegister)
    auxset = Set(_reg_sites(reg))
    ps = [i for (i, s) in enumerate(sites) if s in auxset]
    isempty(ps) || ps == collect(first(ps):last(ps)) ||
        throw(ArgumentError("the auxiliary sites are not one contiguous block"))
    return ps
end

# The register and the (new) sites of the auxiliary block after adding factor f of
# dimension q; `fuse` fuses two or more factors into one site. Deterministic: the same
# register and factor give the same Index.
function _extended_register(reg::AuxRegister, f::Symbol, q::Integer, fuse::Bool;
                            anchor::Union{Nothing, Index} = nothing)
    _reg_has(reg, f) && throw(ArgumentError("the register already has the :$f factor"))
    factors = sort(Symbol[_reg_factors(reg); f]; by = g -> findfirst(==(g), _AUX_FACTORS))
    dims = Dict(g => (g === f ? q : _reg_dim(reg, g)) for g in factors)
    # the Index the new one is derived from: the fused site, else the first own site
    parent = reg.fused
    if parent === nothing
        for g in _AUX_FACTORS
            s = _reg_own(reg, g)
            s === nothing || (parent = s; break)
        end
    end
    parent === nothing && (parent = anchor)   # an empty register: derived from a chain site
    own = (nambu = nothing, spin = nothing, layer = nothing, sublattice = nothing)
    # the new factor's own Index (its site of its own, or its slot's)
    newsite = parent === nothing ? Index(q, _factor_tags(f)) :
                                   _derived_index(parent, (:extend_own, f), q, _factor_tags(f))
    if fuse && length(factors) >= 2
        key = (:extend, Tuple(factors))
        G = parent === nothing ?
            Index(prod(dims[g] for g in factors), "Qudit,Site,AuxFused") :
            _derived_index(parent, key, prod(dims[g] for g in factors), "Qudit,Site,AuxFused")
        # every slot keeps its factor's own Index: the existing ones from the register
        slot_sites = Tuple(g === f ? newsite : _reg_own_index(reg, g) for g in factors)
        return AuxRegister(own, G, Tuple(g => dims[g] for g in factors), slot_sites), Index[G]
    end
    # separate sites: the existing own sites, the new one at its canonical place
    sites = Index[]
    for g in factors
        s = g === f ? newsite : _reg_own(reg, g)
        s === nothing && throw(ArgumentError("cannot add a separate site to a fused register"))
        own = merge(own, NamedTuple{(g,)}((s,)))
        push!(sites, s)
    end
    return AuxRegister(own, nothing, ()), sites
end

"""
    _extend_factor(W, sites, reg, f, M; fuse=true, nmid=nothing) -> (MPO, sites′, reg′)

The operator `W` on the register `(sites, reg)` times the matrix `M` on a new auxiliary
factor `f` (`M ⊗ W`), on the register extended by `f`. The auxiliary block of `W` is
contracted, unfused, given the factor and fused again in canonical order (`fuse = true`
and two or more factors), exactly. A register without auxiliary sites gets the new site
after the first `nmid` chain sites (the y block of the anti-mirror layout); with
`fuse = false` the new factor gets a site of its own, inserted in the centre block at its
canonical place.
"""
function _extend_factor(W::MPO, sites::AbstractVector{<:Index}, reg::AuxRegister, f::Symbol,
                        M::AbstractMatrix; fuse::Bool = true, nmid::Union{Nothing, Int} = nothing)
    _chain_sites(W) == sites || throw(ArgumentError("W is not on the given sites"))
    q = size(M, 1)
    size(M) == (q, q) || throw(DimensionMismatch("M must be square"))
    anchor = isempty(sites) ? nothing : sites[clamp(something(nmid, 1), 1, length(sites))]
    newreg, newsites = _extended_register(reg, f, q, fuse; anchor)
    ps = _centre_block(sites, reg)
    tensors = ITensor[W[i] for i in eachindex(W)]
    # the new factor's leg pair, on a temporary index if it is fused below
    if isempty(ps)
        nmid === nothing && throw(ArgumentError("give `nmid` for a register without auxiliary sites"))
        s = only(newsites)
        Op = _site_operator(s, M)
        out = ITensor[]
        if nmid == 0
            l = Index(1, "Link,aux"); push!(out, Op * onehot(l => 1)); tensors[1] *= onehot(l => 1)
            return MPO(ITensor[out; tensors]), Index[s; sites], newreg
        elseif nmid == length(tensors)
            l = Index(1, "Link,aux"); tensors[end] *= onehot(l => 1)
            return MPO(ITensor[tensors; Op * onehot(l => 1)]), Index[sites; s], newreg
        end
        l = commonind(tensors[nmid], tensors[nmid+1]); lnew = sim(l)
        tensors[nmid+1] = replaceind(tensors[nmid+1], l, lnew)
        T = ITensor[tensors[1:nmid]; Op * delta(l, lnew); tensors[nmid+1:end]]
        return MPO(T), Index[sites[1:nmid]; s; sites[nmid+1:end]], newreg
    end
    # contract the centre block
    C = tensors[first(ps)]
    for p in first(ps)+1:last(ps)
        C *= tensors[p]
    end
    # every factor on a leg of its own: unfuse the fused site with the exact fuser
    legs = Dict{Symbol, Index}()
    for g in _reg_own_factors(reg)
        legs[g] = _reg_own(reg, g)
    end
    if reg.fused !== nothing
        tmp = [Index(q_g, "aux_tmp,$(g)") for (g, q_g) in reg.slots]
        q_s = [last(p) for p in reg.slots]
        A = zeros(Float64, q_s..., dim(reg.fused))
        for a in CartesianIndices(Tuple(q_s))
            A[Tuple(a)..., _fused_value(Tuple(a), q_s)] = 1.0
        end
        Fu = ITensor(A, tmp..., reg.fused)
        C = C * Fu * prime(Fu)
        for ((g, _), t) in zip(reg.slots, tmp)
            legs[g] = t
        end
    end
    # the new factor
    if length(newsites) == 1 && newreg.fused !== nothing
        tnew = Index(q, "aux_tmp,new")
        C = C * _site_operator(tnew, M)
        legs[f] = tnew
        G = newreg.fused
        order = [first(p) for p in newreg.slots]
        q_n = [last(p) for p in newreg.slots]
        A = zeros(Float64, q_n..., dim(G))
        for a in CartesianIndices(Tuple(q_n))
            A[Tuple(a)..., _fused_value(Tuple(a), q_n)] = 1.0
        end
        Fn = ITensor(A, (legs[g] for g in order)..., G)
        C = C * Fn * prime(Fn)
        T = ITensor[tensors[1:first(ps)-1]; C; tensors[last(ps)+1:end]]
        S = Index[sites[1:first(ps)-1]; G; sites[last(ps)+1:end]]
        return MPO(T), S, newreg
    end
    # separate sites (an unfused layout): the new factor's own site inserted in the centre
    # block at its canonical place, carrying the bond across (as aux_embed does)
    newreg.fused === nothing && reg.fused === nothing ||
        throw(ArgumentError("cannot add a separate site to a fused register"))
    snew = _reg_own(newreg, f)
    rank(g) = findfirst(==(g), _AUX_FACTORS)
    p_ins = last(ps) + 1
    for p in ps
        g = _own_factor_of(reg, sites[p])
        if g !== nothing && rank(g) > rank(f)
            p_ins = p
            break
        end
    end
    Op = _site_operator(snew, M)
    if p_ins > length(tensors)                    # the block ends the chain
        l = Index(1, "Link,aux")
        tensors[end] = tensors[end] * onehot(l => 1)
        push!(tensors, Op * onehot(l => 1))
    else
        l = p_ins > 1 ? commonind(tensors[p_ins-1], tensors[p_ins]) : nothing
        if l === nothing
            l = Index(1, "Link,aux")
            p_ins > 1 && (tensors[p_ins-1] = tensors[p_ins-1] * onehot(l => 1))
            tensors[p_ins] = tensors[p_ins] * onehot(l => 1)
        end
        lnew = sim(l)
        tensors[p_ins] = replaceind(tensors[p_ins], l, lnew)
        insert!(tensors, p_ins, p_ins > 1 ? Op * delta(l, lnew) : Op * onehot(lnew => 1))
    end
    S = Index[sites[1:p_ins-1]; snew; sites[p_ins:end]]
    return MPO(tensors), S, newreg
end
