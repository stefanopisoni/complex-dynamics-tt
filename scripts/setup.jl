# Precompile the pinned packages on a compute node. Rerun after they change.
using Pkg
Pkg.instantiate()
Pkg.precompile()
Pkg.status()
