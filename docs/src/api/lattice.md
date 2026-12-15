```@meta
CurrentModule = TensorBinding
```

# Lattice

## Exact Lattice Automata

The preset and multi-atom lattices, and the 1D chain, are built as exact carry automata:
one binary carry transducer per axis, terms summed exactly and reduced to minimal bond
dimension, so no matrix element is lost at any size.

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/automata.jl"]
```

## 2D Lattice & Shift Operators

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/masks2d.jl", "lattice/hopping2d.jl", "lattice/presets.jl", "lattice/sublattice.jl"]
```

## Geometry & Positions

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/geometry.jl"]
```

## Nearest-Neighbor Hopping

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/NNNeighbor.jl"]
```

## Bilayer Systems

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/Bilayer.jl"]
```

## Twisted Multilayers

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/Twisted.jl"]
```

## Flake Geometries

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/Flake.jl"]
```

## T/Y Junctions

```@autodocs
Modules = [TensorBinding]
Pages   = ["lattice/TJunction.jl"]
```
