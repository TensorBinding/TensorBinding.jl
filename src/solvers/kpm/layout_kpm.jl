# solvers/kpm/layout_kpm.jl — the spectral methods' auxiliary projection in a non-binary
# layout (layout plan, phase A3)
#
# The KPM spectral methods (get_ldos_spatial, get_ldos_online, the stochastic DOS) resolve
# the auxiliary factors through one AuxProjection (core/AuxDOF.jl): the sectors of the probe
# states (`_probe_sectors`, MPS modes) and the sector projections of the Chebyshev operators
# (`_project_aux_sectors`, MPO mode), both written for factors on sites of their own at the
# ends of the binary chain. In another layout (the anti-mirror one, the factors fused at the
# centre) the same loops run with the register primitives:
#   - the AuxProjection records each factor's dimension through its own Index from the
#     register (`slot_sites` for a fused factor; that Index is not on the MPO, it only
#     carries the dimension), so `_probe_sectors` and the sublattice columns are unchanged;
#   - a probe with auxiliary values is `layout_state`;
#   - the sector projections are `aux_blocks` in the order of `_project_aux_sectors` (spin
#     outermost, then Nambu, layer, sublattice), and the position probes of the projected
#     operators are product states on the chain's position sites.
# The binary order keeps its v0.2 code (golden tests); these functions are reached only for
# `_in_layout(H)`.
#
# Contents: _layout_aux_projection, _layout_probe_state, _layout_project_aux_sectors,
# _layout_position_state.
#
# Depends on: Register, TBSystem, AuxDOF (AuxProjection, AuxDOFProjection, _sector_range),
# AuxPrimitives (aux_blocks, layout_state, _position_bits, _product_mps).

function _layout_aux_projection(H::TBHamiltonian, nambu_proj, proj_nambu, spin_proj, proj_s,
                                layer_proj, proj_layer, sublat_proj, proj_sl)
    reg = getfield(H, :aux)
    dofp(f, on, sel, side) =
        AuxDOFProjection(on, sel, _reg_has(reg, f) ? _reg_own_index(reg, f) : nothing, side)
    return AuxProjection(dofp(:nambu, nambu_proj, proj_nambu, :pre),
                         dofp(:spin, spin_proj, proj_s, :pre),
                         dofp(:layer, layer_proj, proj_layer, :pre),
                         dofp(:sublattice, sublat_proj, proj_sl, :post))
end

# The probe |x, σ⟩ with σ = (σ_n, σ_s, σ_l, σ_sl) of _probe_sectors, in the layout of H: the
# values of the factors H carries (the others are ignored, as in _ldos_make_psi0).
function _layout_probe_state(H::TBHamiltonian, x::Integer, σ)
    vals = (; (f => v for (f, v) in zip((:nambu, :spin, :layer, :sublattice), σ)
               if has_aux(H, f))...)
    return layout_state(H, x - 1; aux = vals)
end

# The projections of T onto the requested sectors, as _project_aux_sectors returns them:
# `(T_proj, s)` pairs, s the sublattice sector (1 when it is not projected), the spin
# outermost, then Nambu, layer and sublattice, a factor whose flag is off left alone.
function _layout_project_aux_sectors(T::MPO, H::TBHamiltonian, aux::AuxProjection;
                                     sublattice::Bool = aux.sublat.on, dev = identity)
    dofs = (nambu = aux.nambu, spin = aux.spin, layer = aux.layer, sublattice = aux.sublat)
    on(f) = has_aux(H, f) && (f === :sublattice ? sublattice : getfield(dofs, f).on)
    for f in (:nambu, :spin, :layer, :sublattice)
        getfield(dofs, f).on && (f !== :sublattice || sublattice) && !has_aux(H, f) &&
            error("$(f)_proj=true, but the Hamiltonian has no $(f) factor to project")
    end
    order = Tuple(f for f in (:spin, :nambu, :layer, :sublattice) if on(f))
    isempty(order) && return [(T, 1)]
    sectors = (; (f => getfield(dofs, f).sector for f in order
                  if getfield(dofs, f).sector !== nothing)...)
    blocks = aux_blocks(T, H, order...; order, sectors, dev)
    return [(b.block, :sublattice in order ? b.sector.sublattice : 1) for b in blocks]
end

# The basis state of cell label n (0-based) on the position sites of H in their chain order
# (the probe of an operator whose auxiliary factors were all projected out).
function _layout_position_state(H::TBHamiltonian, n::Integer)
    bits = _position_bits(H)
    sites = Index[s for s in H.sites if haskey(bits, s)]
    vecs = map(sites) do s
        e = zeros(Float64, 2)
        e[((n >> bits[s]) & 1) + 1] = 1.0
        e
    end
    return _product_mps(sites, vecs)
end
